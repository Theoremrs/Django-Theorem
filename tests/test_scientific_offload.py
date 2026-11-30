"""``scientific_python.run``: content upload, invoke, budget, status, cancel, RunPod task.

The artifact store is the real ``ArtifactStore`` over an in-memory S3 stand-in,
so key allocation, content-type rules and digest checks run as in production.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from threading import Barrier, Event, Lock
from urllib.parse import urlencode

import pytest
from botocore.exceptions import ClientError
from django.db import close_old_connections, connection
from django.test import Client, override_settings
from django.utils import timezone

from apps.billing.credit import calendar_period
from apps.billing.models import Plan, Subscription, Usage
from apps.billing.usage import accumulate
from apps.keys.mint import mint_api_key
from apps.orchestration import scientific
from apps.orchestration.artifacts import ArtifactConfigurationError, ArtifactStore
from apps.orchestration.models import Job, ScientificAttempt
from apps.orchestration.tasks import dispatch_admitted_offload, run_offload_python, sweep_offload_dispatch
from apps.tenancy.models import Tenant
from theorem_control.rl.runpod import RunpodPodApiError

WORKER_PATH = (
    Path(__file__).resolve().parents[1] / "runpod" / "theorem_scientific_python_worker" / "worker.py"
)
_SPEC = importlib.util.spec_from_file_location("scientific_worker_contract", WORKER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
worker = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(worker)

BUNDLE = b"\x1f\x8b gzip bytes of a theorem job directory"
BUNDLE_DIGEST = "sha256:" + hashlib.sha256(BUNDLE).hexdigest()
LOCK_DIGEST = "sha256:" + "a" * 64
PRICE = "0.0004"
RUNPOD = {
    "OFFLOAD_EXECUTION_MODE": "runpod",
    "RUNPOD_API_KEY": "test-key",
    "RUNPOD_SCIENTIFIC_ENDPOINT_ID": "scientific-endpoint",
    "RUNPOD_SCIENTIFIC_IMAGE_DIGEST": "ghcr.io/theorem/scientific@sha256:immutable",
    "RUNPOD_SCIENTIFIC_PRICE_PER_SECOND_USD": PRICE,
    "RUNPOD_POLL_INTERVAL_SECONDS": 0.1,
}


class MemoryS3:
    """Just enough of the S3 client for ArtifactStore."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.presign_seconds = 1800

    def generate_presigned_url(self, operation, *, Params, ExpiresIn, HttpMethod):
        query = urlencode({k: v for k, v in Params.items() if k != "Bucket"} | {"expires": ExpiresIn})
        return f"https://storage.example/{operation}?{query}"

    def put_object(self, *, Bucket, Key, Body, ContentType):
        self.objects[Key] = Body

    def delete_object(self, *, Bucket, Key):
        self.objects.pop(Key, None)

    def get_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        payload = self.objects[Key]
        return {"ContentLength": len(payload), "Body": io.BytesIO(payload)}


@pytest.fixture
def s3(monkeypatch):
    memory = MemoryS3()

    def store():
        return ArtifactStore(
            endpoint_url="https://storage.example",
            access_key_id="test",
            secret_access_key="test",
            region="auto",
            bucket="theorem-artifacts",
            presign_seconds=memory.presign_seconds,
            max_bytes=1024 * 1024,
            client=memory,
        )

    monkeypatch.setattr("apps.orchestration.api.ArtifactStore.from_settings", store)
    monkeypatch.setattr("apps.orchestration.tasks.ArtifactStore.from_settings", store)
    return memory


@pytest.fixture
def client(db):
    tenant = Tenant.objects.create(slug=f"scientific-{uuid.uuid4()}", display_name="Scientific")
    minted = mint_api_key(tenant, scopes=["offload:*"])
    http = Client()
    http.defaults["HTTP_AUTHORIZATION"] = f"Bearer {minted.plaintext}"
    http.tenant = tenant
    return http


@pytest.fixture
def queued(monkeypatch):
    """Record dispatches instead of running them, for invoke-only tests."""
    dispatched: list[str] = []

    class Result:
        id = "celery-task-1"

    def publish(args, **kwargs):
        dispatched.append(args[0])
        return Result()

    monkeypatch.setattr("apps.orchestration.tasks.dispatch_admitted_offload.apply_async", publish)
    return dispatched


@pytest.fixture
def provenance(monkeypatch):
    posted: list[dict] = []
    monkeypatch.setattr(
        "bridges.rust_provenance.StubProvenanceClient.post_derivation",
        lambda self, payload: posted.append(payload) or {"ok": True},
    )
    return posted


def _content_key(tenant) -> str:
    return f"tenants/{tenant.id}/content/{BUNDLE_DIGEST.removeprefix('sha256:')}"


def _invoke_body(tenant, operation_id: str | None = None, **params) -> dict:
    body_params = {
        "python": "3.13",
        "lock_digest": LOCK_DIGEST,
        "extras": ["accelerated", "cuda"],
        "requirements": ["xarray>=2025.1"],
        "resources": {"gpu": "cuda", "cpu": 4, "memory_mb": 16384, "timeout_seconds": 600},
        "budget": {"max_usd": 1.0},
        "entry": "",
        "seed": 11,
    }
    body_params.update(params)
    return {
        "operation": "scientific_python.run",
        "operation_id": operation_id or f"cj_{uuid.uuid4().hex}",
        "input": {
            "payload_digest": BUNDLE_DIGEST,
            "artifact_key": _content_key(tenant),
            "schema_json": "",
            "rows": None,
        },
        "params": body_params,
    }


def _post(client, path, body=None):
    return client.post(path, data=json.dumps(body or {}), content_type="application/json")


# --- content-upload ---------------------------------------------------------


@pytest.mark.django_db
def test_content_upload_mints_a_content_addressed_gzip_put(client, s3):
    response = _post(
        client,
        "/internal/offload/content-upload",
        {"content_type": "application/gzip", "payload_digest": BUNDLE_DIGEST, "bytes": len(BUNDLE)},
    )

    assert response.status_code == 200, response.content
    data = response.json()
    assert data["artifact_key"] == _content_key(client.tenant)
    assert data["expires_in_seconds"] == 1800
    assert data["required_headers"] == {"Content-Type": "application/gzip"}
    assert data["upload_url"].startswith("https://storage.example/put_object?")
    assert "ContentType=application%2Fgzip" in data["upload_url"]


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"content_type": "application/zip", "payload_digest": BUNDLE_DIGEST, "bytes": 10}, 400),
        ({"content_type": "application/gzip", "payload_digest": "abc", "bytes": 10}, 400),
        ({"content_type": "application/gzip", "payload_digest": BUNDLE_DIGEST, "bytes": 0}, 400),
        ({"content_type": "application/gzip", "payload_digest": BUNDLE_DIGEST, "bytes": 2 * 1024 * 1024}, 413),
    ],
)
def test_content_upload_refuses_what_it_cannot_store(client, s3, body, status):
    assert _post(client, "/internal/offload/content-upload", body).status_code == status


@pytest.mark.django_db
def test_content_upload_requires_the_invoke_scope(s3):
    tenant = Tenant.objects.create(slug=f"read-only-{uuid.uuid4()}", display_name="Read")
    minted = mint_api_key(tenant, scopes=["offload:read"])
    response = Client().post(
        "/internal/offload/content-upload",
        data=json.dumps({"content_type": "application/gzip", "payload_digest": BUNDLE_DIGEST, "bytes": 10}),
        content_type="application/json",
        headers={"Authorization": f"Bearer {minted.plaintext}"},
    )
    assert response.status_code == 403


# --- invoke -----------------------------------------------------------------


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
def test_invoke_queues_an_uploaded_bundle_and_records_its_estimate(client, s3, queued):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    body = _invoke_body(client.tenant)

    response = _post(client, "/internal/offload/invoke", body)

    assert response.status_code == 200, response.content
    data = response.json()
    assert data["operation_id"] == body["operation_id"]
    assert data["status"] == "queued"
    assert data["reused"] is False
    job = Job.objects.get(id=data["job_id"])
    assert job.estimated_cost_usd == Decimal(PRICE) * 600
    assert job.kwargs_json["params"]["lock_digest"] == LOCK_DIGEST
    assert job.kwargs_json["scientific_serverless_rate"] == PRICE
    assert queued == [str(job.id)]


@pytest.mark.django_db
@override_settings(**RUNPOD)
def test_invoke_refuses_a_bundle_that_was_never_uploaded(client, s3, queued):
    response = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant))

    assert response.status_code == 400
    assert "has not been uploaded" in response.json()["detail"]
    assert queued == []


@pytest.mark.django_db
@override_settings(**RUNPOD)
def test_invoke_refuses_a_bundle_whose_bytes_differ(client, s3, queued):
    s3.objects[_content_key(client.tenant)] = b"other bytes"

    response = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant))

    assert response.status_code == 400
    assert "digest does not match" in response.json()["detail"]


@pytest.mark.django_db
@override_settings(**RUNPOD)
def test_invoke_refuses_another_tenants_bundle(client, s3, queued):
    other = Tenant.objects.create(slug=f"other-{uuid.uuid4()}", display_name="Other")
    s3.objects[_content_key(other)] = BUNDLE
    body = _invoke_body(client.tenant)
    body["input"]["artifact_key"] = _content_key(other)

    response = _post(client, "/internal/offload/invoke", body)

    assert response.status_code == 400
    assert "tenant prefix" in response.json()["detail"]


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("override", "detail"),
    [
        ({"lock_digest": "uv.lock"}, "lock_digest"),
        ({"resources": {"gpu": "cuda"}}, "resources.timeout_seconds"),
        ({"resources": {"gpu": "rocm", "timeout_seconds": 60}}, "resources.gpu"),
        ({"budget": {"max_usd": -1}}, "budget.max_usd"),
        ({"python": "three"}, "params.python"),
    ],
)
def test_invoke_validates_scientific_params(client, queued, override, detail):
    response = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant, **override))

    assert response.status_code == 400
    assert detail in response.json()["detail"]
    assert queued == []


@pytest.mark.django_db
@override_settings(**RUNPOD)
def test_invoke_refuses_an_estimate_over_the_job_budget(client, s3, queued):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    # 600 s x $0.0004 = $0.24 > $0.10
    response = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant, budget={"max_usd": 0.10}))

    assert response.status_code == 402
    assert "budget.max_usd" in response.json()["detail"]
    assert not Job.objects.filter(tenant=client.tenant).exists()


@pytest.mark.django_db
@override_settings(**RUNPOD)
def test_invoke_refuses_an_estimate_over_the_remaining_period_credit(client, s3, queued):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    plan = Plan.objects.create(code=f"credit-{uuid.uuid4().hex[:8]}", limits={"monthly_credit_usd": 5})
    Subscription.objects.create(tenant=client.tenant, plan=plan, status=Subscription.Status.ACTIVE)
    start, end = calendar_period(timezone.now().date())
    accumulate(client.tenant.id, "credit_usd_micros", 4_900_000, start, end)

    response = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant, budget={"max_usd": None}))

    assert response.status_code == 402
    assert "remaining period credit $0.100000" in response.json()["detail"]


@pytest.mark.django_db
@override_settings(**RUNPOD)
def test_running_estimates_count_against_the_period_credit(client, s3, queued):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    plan = Plan.objects.create(code=f"credit-{uuid.uuid4().hex[:8]}", limits={"monthly_credit_usd": 0.4})
    Subscription.objects.create(tenant=client.tenant, plan=plan, status=Subscription.Status.ACTIVE)

    first = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant))
    second = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant))

    # $0.24 reserved by the first leaves $0.16 for a second $0.24 estimate.
    assert first.status_code == 200, first.content
    assert second.status_code == 402


@pytest.mark.django_db
@override_settings(**(RUNPOD | {"RUNPOD_SCIENTIFIC_MAX_JOB_USD": "0.20"}))
def test_invoke_refuses_a_job_over_the_runpod_job_limit(client, s3, queued):
    s3.objects[_content_key(client.tenant)] = BUNDLE

    # 600 s x $0.0004 = $0.24 > $0.20, though the job's own budget allows $1.
    response = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant))

    assert response.status_code == 402
    assert "$0.20 limit for one RunPod job" in response.json()["detail"]
    assert not Job.objects.filter(tenant=client.tenant).exists()


@pytest.mark.django_db
@override_settings(**(RUNPOD | {"RUNPOD_SCIENTIFIC_MONTHLY_USD": "1.00"}))
def test_every_tenants_month_counts_against_the_runpod_monthly_limit(client, s3, queued):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    other = Tenant.objects.create(slug=f"other-{uuid.uuid4().hex[:8]}", display_name="Other")
    for status, cost, estimate in (
        (Job.Status.SUCCEEDED, Decimal("0.50"), Decimal("0.60")),
        (Job.Status.RUNNING, None, Decimal("0.30")),
        (Job.Status.FAILED, None, Decimal("5.00")),
    ):
        Job.objects.create(
            tenant=other,
            operation="scientific_python.run",
            operation_id=f"cj_{uuid.uuid4().hex}",
            status=status,
            cost_usd=cost,
            estimated_cost_usd=estimate,
        )

    # $0.50 spent and $0.30 reserved leave $0.20 for a $0.24 estimate; the
    # failed job was never metered and holds nothing.
    response = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant))

    assert response.status_code == 402
    assert "$0.200000 left of this month's $1.00 RunPod limit" in response.json()["detail"]


@pytest.mark.django_db(transaction=True)
@override_settings(**(RUNPOD | {"RUNPOD_SCIENTIFIC_MONTHLY_USD": "0.24"}))
def test_two_postgres_tenants_cannot_both_reserve_the_last_gpu_allowance(
    client, s3, queued, monkeypatch
):
    if connection.vendor != "postgresql":
        pytest.skip("PostgreSQL is required for the platform-admission race")

    other = Tenant.objects.create(slug=f"other-{uuid.uuid4().hex}")
    other_key = mint_api_key(other, scopes=["offload:invoke"])
    other_client = Client(HTTP_AUTHORIZATION=f"Bearer {other_key.plaintext}")
    for tenant in (client.tenant, other):
        s3.objects[_content_key(tenant)] = BUNDLE

    first_read = Event()
    second_read = Event()
    release_first = Event()
    gate = Lock()
    original = scientific.month_spend_usd

    def delayed_spend_read(*args, **kwargs):
        amount = original(*args, **kwargs)
        with gate:
            is_first = not first_read.is_set()
            if is_first:
                first_read.set()
            else:
                second_read.set()
        if is_first:
            assert release_first.wait(timeout=8)
        return amount

    monkeypatch.setattr(scientific, "month_spend_usd", delayed_spend_read)

    def invoke(http, tenant):
        close_old_connections()
        try:
            return _post(http, "/internal/offload/invoke", _invoke_body(tenant)).status_code
        finally:
            connection.close()

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(invoke, client, client.tenant)
        assert first_read.wait(timeout=5)
        try:
            second = workers.submit(invoke, other_client, other)
            second_read.wait(timeout=1)
        finally:
            release_first.set()
        assert sorted([first.result(timeout=10), second.result(timeout=10)]) == [200, 402]

    assert Job.objects.filter(operation=scientific.OPERATION).count() == 1


@pytest.mark.django_db
@override_settings(**(RUNPOD | {"RUNPOD_SCIENTIFIC_PRICE_PER_SECOND_USD": ""}))
def test_invoke_refuses_paid_execution_without_a_price(client, s3, queued):
    s3.objects[_content_key(client.tenant)] = BUNDLE

    response = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant))

    assert response.status_code == 503
    assert "RUNPOD_SCIENTIFIC_PRICE_PER_SECOND_USD" in response.json()["detail"]


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
def test_invoke_is_idempotent_on_the_theorem_job_id(client, s3, queued):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    body = _invoke_body(client.tenant, operation_id="cj_0123456789abcdef")

    first = _post(client, "/internal/offload/invoke", body)
    # Retrying an admitted command resolves its saved Job even if the bundle
    # goes away. A modified budget changes the invocation.
    del s3.objects[_content_key(client.tenant)]
    second = _post(client, "/internal/offload/invoke", body)
    body["params"]["budget"] = {"max_usd": 0.0}
    changed = _post(client, "/internal/offload/invoke", body)

    assert first.status_code == 200 and second.status_code == 200
    assert second.json() == {**first.json(), "reused": True}
    assert changed.status_code == 409
    assert Job.objects.filter(operation_id="cj_0123456789abcdef").count() == 1
    assert len(queued) == 1


@pytest.mark.django_db(transaction=True)
@override_settings(CELERY_TASK_ALWAYS_EAGER=True, CELERY_TASK_EAGER_PROPAGATES=True)
def test_stub_mode_completes_like_the_other_operations(client, provenance):
    """Locally, the job completes through the deterministic stub, with no storage."""
    response = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant))

    assert response.status_code == 200, response.content
    status = client.get(f"/internal/offload/{response.json()['job_id']}").json()
    assert status["status"] == "succeeded"
    assert status["output"]["payload_digest"]
    assert status["cost_usd"] is None
    assert provenance[0]["activity"]["name"] == "scientific_python.run"


# --- status and cancel -------------------------------------------------------


@pytest.mark.django_db
def test_status_returns_a_download_url_and_cost(client, s3):
    key = f"tenants/{client.tenant.id}/outputs/{'b' * 64}.tar.gz"
    job = Job.objects.create(
        tenant=client.tenant,
        operation="scientific_python.run",
        operation_id=f"cj_{uuid.uuid4().hex}",
        status=Job.Status.SUCCEEDED,
        output_artifact_key=key,
        output_payload_digest="sha256:" + "c" * 64,
        estimated_cost_usd=Decimal("0.24"),
        cost_usd=Decimal("0.004812"),
        logs="[RunPod] completed rp-1\n",
    )

    response = client.get(f"/internal/offload/{job.id}")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "succeeded"
    assert data["cost_usd"] == pytest.approx(0.004812)
    assert data["error_code"] == ""
    assert data["logs"] == "[RunPod] completed rp-1\n"
    assert data["output"]["artifact_key"] == key
    assert data["output"]["payload_digest"] == "sha256:" + "c" * 64
    assert data["output"]["download_url"].startswith("https://storage.example/get_object?")
    assert data["output"]["rows"] is None


@pytest.mark.django_db
@override_settings(CELERY_TASK_ALWAYS_EAGER=True, **RUNPOD)
def test_cancel_cancels_the_runpod_job(client, monkeypatch):
    cancelled: list[tuple[str, str]] = []

    class RecordingRunpodClient:
        def __init__(self, **kwargs):
            self.endpoint_id = kwargs["endpoint_id"]

        def cancel(self, job_id):
            cancelled.append((self.endpoint_id, job_id))
            return {"status": "CANCELLED"}

    monkeypatch.setattr("apps.orchestration.tasks.RunpodServerlessClient", RecordingRunpodClient)
    monkeypatch.setattr("celery.app.control.Control.revoke", lambda *args, **kwargs: None)
    job = Job.objects.create(
        tenant=client.tenant,
        operation="scientific_python.run",
        operation_id=f"cj_{uuid.uuid4().hex}",
        status=Job.Status.RUNNING,
        kwargs_json={"runpod": {"endpoint_id": "scientific-endpoint", "job_id": "rp-remote-7"}},
    )

    response = _post(client, f"/internal/offload/{job.id}/cancel")

    assert response.status_code == 200
    assert response.json() == {"job_id": str(job.id), "status": "canceled", "canceled": True}
    assert cancelled == [("scientific-endpoint", "rp-remote-7")]
    job.refresh_from_db()
    assert job.status == Job.Status.CANCELED


# --- the RunPod task ---------------------------------------------------------


def _running_job(tenant, **params) -> Job:
    body = _invoke_body(tenant, **params)
    return Job.objects.create(
        tenant=tenant,
        operation="scientific_python.run",
        operation_id=body["operation_id"],
        input_payload_digest=BUNDLE_DIGEST,
        estimated_cost_usd=Decimal(PRICE) * 600,
        kwargs_json={"params": body["params"], "input_artifact_key": _content_key(tenant)},
        status=Job.Status.RUNNING,
    )


class FakeRunpod:
    """Plays RunPod and the worker: ``finish`` decides how the remote job ends."""

    SUCCESS = "COMPLETED"
    instances: list["FakeRunpod"] = []

    def __init__(self, **kwargs):
        self.endpoint_id = kwargs["endpoint_id"]
        self.submitted = None
        self.policy = None
        self.cancelled: list[str] = []
        FakeRunpod.instances.append(self)

    def submit(self, payload, *, policy=None):
        self.submitted, self.policy = payload, policy
        return type("Submitted", (), {"job_id": "rp-remote-1", "status": "IN_QUEUE"})()

    def wait(self, job_id, **kwargs):
        kwargs["on_update"]({"status": "IN_PROGRESS"})
        return self.finish(kwargs)

    def status(self, job_id):
        return {"status": "CANCELLED", "executionTime": 2_500}

    def cancel(self, job_id):
        self.cancelled.append(job_id)
        return {"status": "CANCELLED"}


@pytest.fixture
def runpod(monkeypatch):
    FakeRunpod.instances = []
    monkeypatch.setattr("apps.orchestration.tasks.RunpodServerlessClient", FakeRunpod)
    return FakeRunpod


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
@pytest.mark.parametrize("interrupt_at", ["preparation", "attempt_transaction"])
def test_admitted_serverless_recovers_interruption_before_durable_attempt(
    client, s3, queued, runpod, monkeypatch, interrupt_at,
):
    from apps.orchestration import scientific_attempts

    class WorkerStopped(Exception):
        pass

    s3.objects[_content_key(client.tenant)] = BUNDLE
    body = _invoke_body(client.tenant)
    admitted = _post(client, "/internal/offload/invoke", body)
    assert admitted.status_code == 200, admitted.content
    job_id = admitted.json()["job_id"]

    def interrupt(*args, **kwargs):
        raise WorkerStopped

    with monkeypatch.context() as fail:
        if interrupt_at == "preparation":
            fail.setattr(scientific, "runpod_input", interrupt)
        else:
            def interrupt_claim(*args, **kwargs):
                assert ScientificAttempt.objects.filter(job_id=job_id).exists()
                raise WorkerStopped

            fail.setattr(scientific_attempts, "claim_offload", interrupt_claim)
        with pytest.raises(WorkerStopped):
            dispatch_admitted_offload.run(job_id)

    job = Job.objects.get(pk=job_id)
    assert job.status == Job.Status.QUEUED
    assert job.started_at is None
    assert not ScientificAttempt.objects.filter(job=job).exists()
    assert not Usage.objects.filter(tenant=client.tenant).exists()
    assert scientific.reserved_usd(client.tenant.id) == job.estimated_cost_usd
    replay = _post(client, "/internal/offload/invoke", body).json()
    assert replay["job_id"] == job_id and replay["reused"]

    Job.objects.filter(pk=job.pk).update(dispatch_after=timezone.now() - timedelta(seconds=1))
    assert sweep_offload_dispatch() == 1
    assert queued == [job_id, job_id]

    original_submit = runpod.submit

    def submit(self, payload, **kwargs):
        attempt = ScientificAttempt.objects.get(job=job)
        job.refresh_from_db()
        assert job.status == Job.Status.RUNNING and job.started_at is not None
        assert payload["attempt_id"] == str(attempt.id)
        assert dispatch_admitted_offload.run(job_id) == {"status": "running"}
        return original_submit(self, payload, **kwargs)

    runpod.finish = lambda *_: {"status": "FAILED", "executionTime": 2500, "error": "fixture"}
    monkeypatch.setattr(runpod, "submit", submit)
    assert dispatch_admitted_offload.run(job_id)["status"] == "failed"
    assert dispatch_admitted_offload.run(job_id)["status"] == "failed"
    assert len([instance for instance in runpod.instances if instance.submitted]) == 1
    assert ScientificAttempt.objects.filter(job=job).count() == 1
    assert Usage.objects.get(tenant=client.tenant).counters["credit_usd_micros"] == 1000
    assert scientific.reserved_usd(client.tenant.id) == 0


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
def test_admitted_serverless_preparation_refusal_releases_unclaimed_reservation(
    client, s3, queued, runpod, monkeypatch,
):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    admitted = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant))
    assert admitted.status_code == 200, admitted.content
    job_id = admitted.json()["job_id"]

    def refuse(*args, **kwargs):
        raise ArtifactConfigurationError("fixture worker cannot prepare the request")

    monkeypatch.setattr(scientific, "runpod_input", refuse)
    result = dispatch_admitted_offload.run(job_id)
    job = Job.objects.get(pk=job_id)
    assert result == {"status": "failed", "error": "fixture worker cannot prepare the request"}
    assert job.status == Job.Status.FAILED and job.started_at is None
    assert not ScientificAttempt.objects.filter(job=job).exists()
    assert not Usage.objects.filter(tenant=client.tenant).exists()
    assert scientific.reserved_usd(client.tenant.id) == 0


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
@pytest.mark.parametrize("competing_outcome", ["launch", "cancel"])
def test_admitted_serverless_losing_preparation_cannot_change_winning_state(
    client, s3, queued, runpod, monkeypatch, competing_outcome,
):
    if connection.vendor != "postgresql":
        pytest.skip("concurrent preflight qualification requires PostgreSQL")
    s3.objects[_content_key(client.tenant)] = BUNDLE
    admitted = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant))
    assert admitted.status_code == 200, admitted.content
    job_id = admitted.json()["job_id"]
    original_prepare = scientific.runpod_input
    preparing, release = Event(), Event()

    def prepare(*args, **kwargs):
        if not preparing.is_set():
            preparing.set()
            assert release.wait(timeout=5)
            raise ArtifactConfigurationError("fixture worker cannot prepare the request")
        return original_prepare(*args, **kwargs)

    def delivery():
        close_old_connections()
        try:
            return dispatch_admitted_offload.run(job_id)
        finally:
            close_old_connections()

    monkeypatch.setattr(scientific, "runpod_input", prepare)
    runpod.finish = lambda *_: {"status": "FAILED", "executionTime": 2500, "error": "provider control"}
    with ThreadPoolExecutor() as pool:
        stale_worker = pool.submit(delivery)
        try:
            assert preparing.wait(timeout=5)
            assert Job.objects.get(pk=job_id).status == Job.Status.QUEUED
            if competing_outcome == "launch":
                assert delivery()["status"] == "failed"
            else:
                monkeypatch.setattr("apps.orchestration.tasks.cancel_job_task.delay", lambda *_: None)
                canceled = _post(client, f"/internal/offload/{job_id}/cancel")
                assert canceled.status_code == 200 and canceled.json()["canceled"]
        finally:
            release.set()
        expected = "failed" if competing_outcome == "launch" else "canceled"
        assert stale_worker.result(timeout=5) == {"status": expected}
    job = Job.objects.get(pk=job_id)
    assert job.status == expected
    assert job.error == ("provider control" if competing_outcome == "launch" else "")
    assert ScientificAttempt.objects.filter(job=job).count() == (competing_outcome == "launch")


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
def test_admitted_serverless_two_prepared_deliveries_create_one_attempt(client, s3, queued, runpod, monkeypatch):
    from apps.orchestration import serverless_attempts

    if connection.vendor != "postgresql":
        pytest.skip("concurrent provider claim qualification requires PostgreSQL")
    s3.objects[_content_key(client.tenant)] = BUNDLE
    body = _invoke_body(client.tenant)
    admitted = _post(client, "/internal/offload/invoke", body)
    assert admitted.status_code == 200, admitted.content
    job_id = admitted.json()["job_id"]
    prepared = Barrier(2, timeout=5)
    original_claim = serverless_attempts.claim_launch

    def claim(*args, **kwargs):
        prepared.wait()
        return original_claim(*args, **kwargs)

    def delivery():
        close_old_connections()
        try:
            return dispatch_admitted_offload.run(job_id)["status"]
        finally:
            close_old_connections()

    monkeypatch.setattr(serverless_attempts, "claim_launch", claim)
    runpod.finish = lambda *_: {"status": "FAILED", "executionTime": 2500, "error": "provider control"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        deliveries = [pool.submit(delivery) for _ in range(2)]
        statuses = {item.result(timeout=10) for item in deliveries}
    assert "failed" in statuses and statuses <= {"running", "failed"}
    attempt = ScientificAttempt.objects.get(job_id=job_id)
    requests = [instance.submitted for instance in runpod.instances if instance.submitted]
    assert len(requests) == 1 and requests[0]["attempt_id"] == str(attempt.id)
    assert attempt.disposition == ScientificAttempt.Disposition.METERED
    assert Usage.objects.get(tenant=client.tenant).counters["credit_usd_micros"] == 1000
    replay = _post(client, "/internal/offload/invoke", body).json()
    assert replay["job_id"] == job_id and replay["reused"]


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
def test_existing_serverless_running_row_without_attempt_keeps_its_reservation(client, s3, queued, runpod):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    admitted = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant))
    assert admitted.status_code == 200, admitted.content
    job = Job.objects.get(pk=admitted.json()["job_id"])
    Job.objects.filter(pk=job.pk).update(
        status=Job.Status.RUNNING, started_at=timezone.now() - timedelta(hours=1),
        dispatch_after=timezone.now() - timedelta(hours=1),
    )
    assert sweep_offload_dispatch() == 0
    assert dispatch_admitted_offload.run(str(job.id)) == {"status": "running"}
    assert runpod.instances == []
    assert not ScientificAttempt.objects.filter(job=job).exists()
    assert not Usage.objects.filter(tenant=client.tenant).exists()
    assert scientific.reserved_usd(client.tenant.id) == job.estimated_cost_usd


@pytest.mark.django_db
@override_settings(**RUNPOD)
def test_runpod_task_runs_the_bundle_and_verifies_the_result(client, s3, runpod, provenance):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    result_tarball = b"\x1f\x8b result tarball"
    worker_json = {"gpu_name": "NVIDIA L4", "executor": "runpod-serverless", "runpod_job_id": "rp-remote-1"}

    def finish(fake, _kwargs):
        # The worker accepts exactly what Django sent, then uploads the result.
        assert worker.validate_request(fake.submitted) is None
        s3.objects[fake.submitted["output"]["artifact_key"]] = result_tarball
        return {
            "status": "COMPLETED",
            "executionTime": 12_000,
            "output": {
                "output": {
                    "artifact_key": fake.submitted["output"]["artifact_key"],
                    "payload_digest": "sha256:" + hashlib.sha256(result_tarball).hexdigest(),
                    "bytes": len(result_tarball),
                },
                "worker": worker_json,
                "logs": "[stdout] fitted",
            },
        }

    runpod.finish = finish
    job = _running_job(client.tenant)

    outcome = run_offload_python(str(job.id))

    job.refresh_from_db()
    fake = runpod.instances[0]
    assert outcome["status"] == "succeeded", job.error
    assert fake.endpoint_id == "scientific-endpoint"
    assert fake.policy == {"executionTimeout": 720_000, "ttl": 1_620_000}
    assert fake.submitted["contract"] == "theorem.scientific_python.v1"
    assert fake.submitted["input"]["read_url"].startswith("https://storage.example/get_object?")
    assert "ContentType=application%2Fgzip" in fake.submitted["output"]["write_url"]
    assert fake.submitted["price_per_second_usd"] == PRICE
    assert job.status == Job.Status.SUCCEEDED
    assert job.output_artifact_key.endswith(".tar.gz")
    assert job.output_payload_digest == "sha256:" + hashlib.sha256(result_tarball).hexdigest()
    assert job.cost_usd == Decimal("4.800000") * Decimal("0.001")  # 12 s x $0.0004
    assert job.kwargs_json["worker"] == worker_json
    assert "[stdout] fitted" in job.logs
    usage = Usage.objects.get(tenant=client.tenant)
    assert usage.counters["credit_usd_micros"] == 4_800
    assert provenance[0]["activity"]["code_ref"] == "ghcr.io/theorem/scientific@sha256:immutable"

    status = client.get(f"/internal/offload/{job.id}").json()
    assert status["cost_usd"] == pytest.approx(0.0048)
    assert status["output"]["download_url"]


@pytest.mark.django_db
@override_settings(**RUNPOD)
def test_runpod_task_records_the_workers_failure_code(client, s3, runpod, provenance):
    s3.objects[_content_key(client.tenant)] = BUNDLE

    def finish(fake, _kwargs):
        return {
            "status": "FAILED",
            "executionTime": 500,
            "error": "environment_mismatch: params.lock_digest sha256:aaa does not match this image's uv.lock",
            "output": {"code": "environment_mismatch", "logs": "[worker] checked lock"},
        }

    runpod.finish = finish
    job = _running_job(client.tenant)

    assert run_offload_python(str(job.id))["status"] == "failed"

    job.refresh_from_db()
    assert job.status == Job.Status.FAILED
    assert job.error_code == "environment_mismatch"
    assert job.error.startswith("environment_mismatch: ")
    assert "[worker] checked lock" in job.logs
    assert job.cost_usd == Decimal("0.000200")
    status = client.get(f"/internal/offload/{job.id}").json()
    assert status["error_code"] == "environment_mismatch"
    assert status["output"] is None


@pytest.mark.django_db
@override_settings(**RUNPOD)
def test_runpod_task_refuses_a_result_whose_digest_differs(client, s3, runpod, provenance):
    s3.objects[_content_key(client.tenant)] = BUNDLE

    def finish(fake, _kwargs):
        s3.objects[fake.submitted["output"]["artifact_key"]] = b"tampered"
        return {
            "status": "COMPLETED",
            "executionTime": 1_000,
            "output": {"output": {"payload_digest": "sha256:" + "d" * 64, "bytes": 8}},
        }

    runpod.finish = finish
    job = _running_job(client.tenant)

    assert run_offload_python(str(job.id))["status"] == "failed"
    job.refresh_from_db()
    assert "digest does not match" in job.error
    assert provenance == []


@pytest.mark.django_db
@override_settings(**RUNPOD)
def test_runpod_task_cancels_the_remote_job_when_cancelled_while_polling(
    client, s3, runpod, provenance, monkeypatch,
):
    s3.objects[_content_key(client.tenant)] = BUNDLE

    def wait(self, job_id, **kwargs):
        Job.objects.filter(id=job.id).update(status=Job.Status.CANCELED)
        kwargs["on_update"]({"status": "IN_PROGRESS"})
        raise AssertionError("polling must stop once the job is cancelled")

    monkeypatch.setattr(runpod, "wait", wait)
    job = _running_job(client.tenant)

    assert run_offload_python(str(job.id)) == {"status": "canceled"}

    job.refresh_from_db()
    assert job.status == Job.Status.CANCELED
    assert runpod.instances[0].cancelled == ["rp-remote-1"]
    assert job.cost_usd == Decimal("0.001000")  # 2.5 s of execution before the cancel


POD = RUNPOD | {"RUNPOD_SCIENTIFIC_POD_PRICE_PER_HOUR_USD": "0.72"}
POD_RESOURCES = {"gpu": "cuda", "timeout_seconds": 600, "placement": "pod"}


@pytest.mark.django_db
@pytest.mark.parametrize("placement", ["pod", "serverless"])
@override_settings(**(RUNPOD | {
    "RUNPOD_SCIENTIFIC_POD_PRICE_PER_HOUR_USD": "0.72",
    "ARTIFACT_PRESIGN_SECONDS": 3600,
}))
def test_invoke_refuses_a_job_that_outlasts_its_store_presigns(client, s3, queued, placement):
    s3.presign_seconds = 900
    s3.objects[_content_key(client.tenant)] = BUNDLE
    body = _invoke_body(client.tenant, resources={**POD_RESOURCES, "placement": placement})

    response = _post(client, "/internal/offload/invoke", body)

    assert response.status_code == 400
    assert "900-second" in response.json()["detail"]
    assert not Job.objects.filter(tenant=client.tenant).exists()
    assert queued == []


class FakePods:
    """Plays RunPod's Pod API and the worker inside the Pod."""

    TERMINAL_STATUSES = frozenset({"EXITED", "ERROR", "TERMINATED"})
    instances: list["FakePods"] = []
    report = None  # (fake, request) -> worker result dict, or None to exit unreported

    def __init__(self, **kwargs):
        self.created = None
        self.terminated: list[str] = []
        self.polls = 0
        FakePods.instances.append(self)

    def create(self, payload):
        self.created = payload
        return type("Created", (), {"pod_id": "pod-1", "status": "PROVISIONING"})()

    def get(self, pod_id):
        self.polls += 1
        request = json.loads(self.created["env"]["THEOREM_SCIENTIFIC_REQUEST"])
        result = FakePods.report(self, request)
        if result is None:
            return {"id": pod_id, "status": "EXITED", "cost": 0.69}
        FakePods.s3.objects[_result_key(request)] = json.dumps(result).encode()
        return {"id": pod_id, "status": "RUNNING", "cost": 0.69}

    def terminate(self, pod_id):
        self.terminated.append(pod_id)


def _result_key(request) -> str:
    return request["output"]["artifact_key"].removesuffix(".tar.gz") + ".result.json"


@pytest.fixture
def pods(monkeypatch, s3):
    FakePods.instances = []
    FakePods.s3 = s3
    monkeypatch.setattr("apps.orchestration.tasks.RunpodPodClient", FakePods)
    return FakePods


@pytest.mark.django_db
@pytest.mark.parametrize("placement", ["pod", "serverless"])
@override_settings(**(RUNPOD | {"RUNPOD_SCIENTIFIC_POD_PRICE_PER_HOUR_USD": "0.72"}))
def test_worker_refuses_if_transfer_lifetime_shrank_before_dispatch(
    client, s3, pods, runpod, placement,
):
    s3.presign_seconds = 900
    pods.report = lambda fake, request: None
    job = _running_job(client.tenant, resources={**POD_RESOURCES, "placement": placement})

    result = run_offload_python(str(job.id))

    assert result["status"] == "failed"
    job.refresh_from_db()
    assert job.error_code == "transfer_lifetime_exceeded"
    assert pods.instances == []
    assert runpod.instances == []


@pytest.mark.django_db
@override_settings(**POD)
def test_a_pod_estimate_covers_its_boot_and_transfers(client, s3, queued):
    s3.objects[_content_key(client.tenant)] = BUNDLE

    response = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant, resources=POD_RESOURCES))

    assert response.status_code == 200, response.content
    job = Job.objects.get(id=response.json()["job_id"])
    # (600 s + 600 s boot + 120 s transfers) x $0.72 an hour
    assert job.estimated_cost_usd == Decimal("0.264000")


@pytest.mark.django_db
@override_settings(**(RUNPOD | {"RUNPOD_SCIENTIFIC_ENDPOINT_ID": ""}))
def test_a_pod_needs_its_hourly_price(client, s3, queued):
    s3.objects[_content_key(client.tenant)] = BUNDLE

    response = _post(client, "/internal/offload/invoke", _invoke_body(client.tenant))

    assert response.status_code == 503
    assert "RUNPOD_SCIENTIFIC_POD_PRICE_PER_HOUR_USD" in response.json()["detail"]


@pytest.mark.django_db
@override_settings(**POD)
def test_a_pod_runs_the_bundle_then_is_terminated_and_metered(client, s3, pods, provenance):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    result_tarball = b"\x1f\x8b pod result tarball"

    def report(fake, request):
        assert worker.validate_request(request) is None
        assert request["price_per_second_usd"] == str(Decimal("0.72") / 3600)
        s3.objects[request["output"]["artifact_key"]] = result_tarball
        return {
            "output": {
                "artifact_key": request["output"]["artifact_key"],
                "payload_digest": "sha256:" + hashlib.sha256(result_tarball).hexdigest(),
                "bytes": len(result_tarball),
            },
            "worker": {"executor": "runpod-pod", "runpod_job_id": "pod-1"},
            "logs": "[stdout] simulated",
        }

    pods.report = report
    job = _running_job(client.tenant, resources=POD_RESOURCES)

    outcome = run_offload_python(str(job.id))

    job.refresh_from_db()
    fake = pods.instances[0]
    assert outcome["status"] == "succeeded", job.error
    assert fake.created["image"] == "ghcr.io/theorem/scientific@sha256:immutable"
    assert fake.created["cmd"][-1] == "--pod"
    assert fake.created["gpu"] == {"id": "NVIDIA GeForce RTX 4090", "count": 1, "minCudaVersion": "13.0"}
    assert "registry" not in fake.created
    assert fake.terminated == ["pod-1"]
    assert job.status == Job.Status.SUCCEEDED
    assert job.output_payload_digest == "sha256:" + hashlib.sha256(result_tarball).hexdigest()
    assert job.kwargs_json["runpod"] == {"placement": "pod", "pod_id": "pod-1"}
    assert job.kwargs_json["worker"]["executor"] == "runpod-pod"
    assert job.cost_usd is not None and Decimal(0) <= job.cost_usd < Decimal("0.01")
    assert not any(key.endswith(".result.json") for key in s3.objects)
    assert provenance[0]["activity"]["code_ref"] == "ghcr.io/theorem/scientific@sha256:immutable"


@pytest.mark.django_db
@override_settings(**POD)
def test_a_pod_that_exits_without_reporting_fails_and_is_terminated(client, s3, pods):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    pods.report = lambda fake, request: None
    job = _running_job(client.tenant, resources=POD_RESOURCES)

    assert run_offload_python(str(job.id))["status"] == "failed"

    job.refresh_from_db()
    assert "ended as EXITED before its worker reported" in job.error
    assert pods.instances[0].terminated == ["pod-1"]
    assert job.cost_usd is not None


@pytest.mark.django_db
@override_settings(**POD)
def test_lost_pod_create_is_observed_without_another_launch(client, s3, pods, monkeypatch):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    creates = []
    observed = False
    terminations = []

    def create(fake, payload):
        creates.append(payload["name"])
        raise RunpodPodApiError("create response lost")

    def find(fake, name):
        assert name == creates[0]
        return {"id": "recovered-pod", "name": name, "cost": 0.69} if observed else None

    monkeypatch.setattr(pods, "create", create)
    monkeypatch.setattr(pods, "find_owned_pod", find, raising=False)
    monkeypatch.setattr(pods, "terminate", lambda fake, pod_id: terminations.append(pod_id))
    job = _running_job(client.tenant, resources=POD_RESOURCES)
    Job.objects.filter(pk=job.pk).update(estimated_cost_usd=Decimal("0.264000"))

    run_offload_python(str(job.id))
    run_offload_python(str(job.id))

    assert len(creates) == 1
    from apps.orchestration.models import ScientificAttempt
    from apps.orchestration.tasks import sweep_scientific_pods

    attempt = ScientificAttempt.objects.get(job=job)
    assert attempt.provider_name == creates[0]
    assert scientific.reserved_usd(client.tenant.id) == Decimal("0.264000")
    ScientificAttempt.objects.filter(job=job).update(reconcile_after=timezone.now() - timedelta(seconds=1))
    sweep_scientific_pods()
    assert terminations == []
    assert scientific.reserved_usd(client.tenant.id) == Decimal("0.264000")

    observed = True
    ScientificAttempt.objects.filter(job=job).update(reconcile_after=timezone.now() - timedelta(seconds=1))
    sweep_scientific_pods()

    assert terminations == ["recovered-pod"]
    assert len(creates) == 1
    job.refresh_from_db()
    assert job.cost_usd is None
    assert scientific.reserved_usd(client.tenant.id) == Decimal("0.264000")
    status = client.get(f"/internal/offload/{job.id}").json()
    assert status["provider_cleanup_pending"] is False
    assert status["provider_cost_pending"] is True


@pytest.mark.django_db
@override_settings(**POD)
def test_termination_failures_hold_liability_until_cleanup_succeeds(client, s3, pods, monkeypatch):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    pods.report = lambda fake, request: None
    terminations = []
    refuse = True

    def terminate(fake, pod_id):
        terminations.append(pod_id)
        if refuse:
            raise RunpodPodApiError("temporary provider failure")

    monkeypatch.setattr(pods, "terminate", terminate)
    job = _running_job(client.tenant, resources=POD_RESOURCES)
    Job.objects.filter(pk=job.pk).update(estimated_cost_usd=Decimal("0.264000"))

    assert run_offload_python(str(job.id))["status"] == "failed"
    job.refresh_from_db()
    assert job.cost_usd is None
    assert scientific.reserved_usd(client.tenant.id) == Decimal("0.264000")
    assert client.get(f"/internal/offload/{job.id}").json()["provider_cleanup_pending"] is True

    from apps.orchestration.models import ScientificAttempt
    from apps.orchestration.tasks import sweep_scientific_pods

    refuse = False
    ScientificAttempt.objects.filter(job=job).update(reconcile_after=timezone.now() - timedelta(seconds=1))
    sweep_scientific_pods()
    job.refresh_from_db()
    assert job.cost_usd is None
    assert not Usage.objects.filter(tenant=client.tenant).exists()
    attempts = len(terminations)
    sweep_scientific_pods()
    job.refresh_from_db()
    assert len(terminations) == attempts
    assert not Usage.objects.filter(tenant=client.tenant).exists()
    status = client.get(f"/internal/offload/{job.id}").json()
    assert status["provider_cleanup_pending"] is False
    assert status["provider_cost_pending"] is True


@pytest.mark.django_db
@override_settings(**POD)
def test_sweep_retires_a_pod_from_a_crashed_worker(client, pods, monkeypatch):
    from apps.orchestration.models import ScientificAttempt
    from apps.orchestration.tasks import sweep_scientific_pods

    job = _running_job(client.tenant, resources=POD_RESOURCES)
    started = timezone.now() - timedelta(hours=1)
    ScientificAttempt.objects.create(
        job=job,
        provider_id="abandoned-pod",
        quoted_hourly_usd=Decimal("0.72"),
        started_at=started,
        reconcile_after=started,
    )

    assert sweep_scientific_pods() == 1

    job.refresh_from_db()
    assert pods.instances[0].created is None
    assert pods.instances[0].terminated == ["abandoned-pod"]
    assert job.status == Job.Status.FAILED
    assert job.error_code == "worker_outcome_unknown"
    assert job.cost_usd is None


@pytest.mark.django_db
def test_replayed_job_charge_keeps_one_usage_entry(client):
    job = _running_job(client.tenant, resources=POD_RESOURCES)

    scientific.charge(job, Decimal("0.012000"))
    scientific.charge(Job.objects.get(pk=job.pk), Decimal("0.012000"))

    job.refresh_from_db()
    assert job.cost_usd == Decimal("0.012000")
    assert Usage.objects.get(tenant=client.tenant).counters[scientific.CREDIT_METER] == 12_000


@pytest.mark.django_db
@override_settings(**POD)
def test_a_pod_workers_failure_keeps_its_code(client, s3, pods):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    pods.report = lambda fake, request: {
        "error": "timeout: the computation ran past resources.timeout_seconds=600",
        "code": "timeout",
        "logs": "[stdout] step 9",
    }
    job = _running_job(client.tenant, resources=POD_RESOURCES)

    assert run_offload_python(str(job.id))["status"] == "failed"

    job.refresh_from_db()
    assert job.error_code == "timeout"
    assert "[stdout] step 9" in job.logs
    assert pods.instances[0].terminated == ["pod-1"]


def test_pod_cost_uses_the_pods_own_rate_else_the_configured_one():
    with override_settings(RUNPOD_SCIENTIFIC_POD_PRICE_PER_HOUR_USD="0.36"):
        assert scientific.pod_cost({"cost": 0.72}, 3600) == Decimal("0.720000")
        assert scientific.pod_cost({}, 1800) == Decimal("0.180000")


def test_the_worker_on_a_pod_reports_once_then_waits(monkeypatch):
    request = {"contract": "theorem.scientific_python.v1", "result_url": "https://storage.example/put"}
    monkeypatch.setenv(worker.POD_REQUEST_ENV, json.dumps(request))
    monkeypatch.setenv("RUNPOD_POD_ID", "pod-7")
    handled: list[dict] = []
    monkeypatch.setattr(worker, "handler", lambda job: handled.append(job) or {"output": {"bytes": 1}})
    sent: list = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(worker, "urlopen", lambda put, timeout: sent.append(put) or Response())

    class Waiting(Exception):
        pass

    def pause():
        raise Waiting

    monkeypatch.setattr(worker.signal, "pause", pause)

    with pytest.raises(Waiting):
        worker.run_pod()

    assert handled == [{"id": "pod-7", "executor": "runpod-pod", "input": {"contract": "theorem.scientific_python.v1"}}]
    assert sent[0].full_url == "https://storage.example/put"
    assert json.loads(sent[0].data) == {"output": {"bytes": 1}}
    assert worker.POD_REQUEST_ENV not in __import__("os").environ


@pytest.mark.django_db
@override_settings(**(POD | {"RUNPOD_SCIENTIFIC_POD_REGISTRY_AUTH_ID": "reg-fly"}))
def test_a_pod_pulls_a_private_image_with_the_registry_credential(client, s3, pods):
    s3.objects[_content_key(client.tenant)] = BUNDLE
    pods.report = lambda fake, request: None
    job = _running_job(client.tenant, resources=POD_RESOURCES)

    run_offload_python(str(job.id))

    assert pods.instances[0].created["registry"] == "reg-fly"


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
def test_serverless_lost_ack_holds_credit_and_never_reposts(client, s3, runpod, monkeypatch):
    from apps.orchestration.runpod import RunpodApiError

    requests = []

    def submit(self, payload, **kwargs):
        requests.append(self.endpoint_id)
        raise RunpodApiError("response lost after POST")

    monkeypatch.setattr(runpod, "submit", submit)
    job = _running_job(client.tenant)

    assert run_offload_python(str(job.id)) ["status"] == "failed"
    assert run_offload_python(str(job.id)) ["status"] == "failed"
    assert requests == ["scientific-endpoint"]
    job.refresh_from_db()
    assert job.cost_usd is None
    assert job.error_code == "serverless_submit_outcome_unknown"
    assert scientific.reserved_usd(client.tenant.id) == job.estimated_cost_usd
    assert scientific.month_spend_usd() == job.estimated_cost_usd
    assert not Usage.objects.filter(tenant=client.tenant).exists()
    status = client.get(f"/internal/offload/{job.id}").json()
    assert status["provider_cost_pending"] is True
    assert status["provider_disposition"] == "submission_unknown"


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
def test_serverless_auth_decline_releases_credit_without_debit(client, s3, runpod, monkeypatch):
    from apps.orchestration.runpod import RunpodApiError

    def submit(self, payload, **kwargs):
        error = RunpodApiError("RunPod refused authentication")
        error.status_code = 401
        raise error

    monkeypatch.setattr(runpod, "submit", submit)
    job = _running_job(client.tenant)

    assert run_offload_python(str(job.id)) ["status"] == "failed"
    job.refresh_from_db()
    assert job.error_code == "serverless_submit_declined"
    assert job.cost_usd is None
    assert scientific.reserved_usd(client.tenant.id) == 0
    assert not Usage.objects.filter(tenant=client.tenant).exists()
    status = client.get(f"/internal/offload/{job.id}").json()
    assert status["provider_cost_pending"] is False
    assert status["provider_disposition"] == "provider_declined"


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
def test_serverless_concurrent_worker_sees_committed_attempt_before_post(client, s3, runpod, monkeypatch):
    from apps.orchestration.models import ScientificAttempt
    from apps.orchestration.runpod import RunpodApiError

    if connection.vendor != "postgresql":
        pytest.skip("concurrent paid launch qualification requires PostgreSQL")
    job = _running_job(client.tenant)
    posting, release = Event(), Event()
    requests = []

    def submit(self, payload, **kwargs):
        requests.append((self.endpoint_id, payload["attempt_id"]))
        posting.set()
        assert release.wait(timeout=5)
        raise RunpodApiError("upstream error", status_code=503)

    def deliver():
        close_old_connections()
        try:
            return run_offload_python(str(job.id))
        finally:
            close_old_connections()

    monkeypatch.setattr(runpod, "submit", submit)
    with ThreadPoolExecutor() as pool:
        started = pool.submit(deliver)
        try:
            assert posting.wait(timeout=5)
            attempt = ScientificAttempt.objects.get(job=job)
            assert attempt.provider_id == ""
            assert attempt.quoted_per_second_usd == PRICE
            assert deliver() == {"status": "running"}
        finally:
            release.set()
        assert started.result(timeout=5)["status"] == "failed"
    assert requests == [("scientific-endpoint", str(attempt.id))]
    assert scientific.month_spend_usd() == job.estimated_cost_usd


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
def test_serverless_restarts_from_known_id_and_original_rate(client, s3, runpod, monkeypatch):
    from apps.orchestration.models import ScientificAttempt
    from apps.orchestration.runpod import RunpodApiError
    from apps.orchestration.tasks import sweep_scientific_serverless

    job = _running_job(client.tenant)

    def interrupted(self, job_id, **kwargs):
        raise RuntimeError("worker stopped after recording provider ID")

    monkeypatch.setattr(runpod, "wait", interrupted)
    with pytest.raises(RuntimeError, match="worker stopped"):
        run_offload_python(str(job.id))

    attempt = ScientificAttempt.objects.get(job=job)
    assert attempt.provider_id == "rp-remote-1"
    assert attempt.endpoint_id == "scientific-endpoint"
    assert scientific.reserved_usd(client.tenant.id) == job.estimated_cost_usd
    assert run_offload_python(str(job.id)) == {"status": "running"}
    assert len([instance for instance in runpod.instances if instance.submitted]) == 1

    polls = []
    statuses = iter([
        RunpodApiError("provider receipt expired or not found", status_code=404),
        {"status": "IN_PROGRESS", "executionTime": 1_000},
        {"status": "FAILED"},
        {"status": "FAILED", "executionTime": 2_500},
    ])

    def get_status(self, job_id):
        polls.append((self.endpoint_id, job_id))
        status = next(statuses)
        if isinstance(status, RunpodApiError):
            raise status
        return status

    def due():
        ScientificAttempt.objects.filter(pk=attempt.id).update(
            reconcile_after=timezone.now() - timedelta(seconds=1),
            provider_deadline=timezone.now() - timedelta(seconds=1),
        )

    monkeypatch.setattr(runpod, "status", get_status)
    with override_settings(RUNPOD_SCIENTIFIC_ENDPOINT_ID="replacement", RUNPOD_SCIENTIFIC_PRICE_PER_SECOND_USD="1"):
        for _ in range(3):
            due()
            assert sweep_scientific_serverless() == 0
            assert scientific.reserved_usd(client.tenant.id) == job.estimated_cost_usd
            assert not Usage.objects.filter(tenant=client.tenant).exists()
        due()
        assert sweep_scientific_serverless() == 1
        assert sweep_scientific_serverless() == 0

    assert polls == [("scientific-endpoint", "rp-remote-1")] * 4
    job.refresh_from_db()
    attempt.refresh_from_db()
    assert job.status == Job.Status.FAILED
    assert job.error_code == "worker_outcome_unknown"
    assert job.cost_usd == Decimal("0.001000")
    assert Usage.objects.get(tenant=client.tenant).counters["credit_usd_micros"] == 1_000
    assert attempt.disposition == ScientificAttempt.Disposition.METERED
    assert scientific.month_spend_usd() == job.cost_usd


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
@pytest.mark.parametrize("resolution", ["no_allocation", "metered"])
def test_serverless_unknown_id_operator_receipt_is_bound_and_replayable(
    client, s3, runpod, monkeypatch, tmp_path, resolution,
):
    from django.core.management import call_command
    from django.core.management.base import CommandError

    from apps.orchestration.models import ScientificAttempt
    from apps.orchestration.runpod import RunpodApiError
    from apps.orchestration.tasks import sweep_scientific_serverless

    job = _running_job(client.tenant)

    def lost_ack(self, payload, **kwargs):
        raise RunpodApiError("connection reset after submit")

    monkeypatch.setattr(runpod, "submit", lost_ack)
    assert run_offload_python(str(job.id))["status"] == "failed"
    attempt = ScientificAttempt.objects.get(job=job)
    assert sweep_scientific_serverless() == 0
    assert len(runpod.instances) == 1
    receipt = {
        "attempt_id": str(attempt.id),
        "endpoint_id": attempt.endpoint_id,
        "resolution": resolution,
        "source": "operator-retained provider reconciliation receipt 1",
    }
    if resolution == "metered":
        receipt |= {"provider_id": "rp-discovered-id", "cost_usd": "0.031250"}
    record = tmp_path / "resolution.json"
    record.write_text(json.dumps(receipt))

    def resolve(path=record):
        call_command("resolve_scientific_serverless_attempt", str(attempt.id), str(path), stdout=io.StringIO())

    with pytest.raises(CommandError, match="still within its provider window"):
        resolve()
    ScientificAttempt.objects.filter(pk=attempt.id).update(provider_deadline=timezone.now() - timedelta(seconds=1))
    different = tmp_path / "different.json"
    different.write_text(json.dumps(receipt | {"attempt_id": str(uuid.uuid4())}))
    with pytest.raises(CommandError, match="identify this attempt"):
        resolve(different)

    if connection.vendor == "postgresql":
        def replay():
            close_old_connections()
            try:
                resolve()
            finally:
                close_old_connections()

        with ThreadPoolExecutor(max_workers=2) as pool:
            for response in [pool.submit(replay), pool.submit(replay)]:
                response.result(timeout=5)
    else:
        resolve()
        resolve()
    different.write_text(json.dumps(receipt | {"source": "a different immutable receipt"}))
    with pytest.raises(CommandError, match="different settlement"):
        resolve(different)

    job.refresh_from_db()
    attempt.refresh_from_db()
    assert attempt.evidence_sha256 == hashlib.sha256(record.read_bytes()).hexdigest()
    assert attempt.closed_at is not None
    assert scientific.reserved_usd(client.tenant.id) == 0
    assert scientific.month_spend_usd() == (job.cost_usd or 0)
    if resolution == "metered":
        assert attempt.disposition == ScientificAttempt.Disposition.OPERATOR_METERED
        assert attempt.provider_id == "rp-discovered-id"
        assert job.cost_usd == Decimal("0.031250")
        assert Usage.objects.get(tenant=client.tenant).counters["credit_usd_micros"] == 31_250
    else:
        assert attempt.disposition == ScientificAttempt.Disposition.NO_ALLOCATION
        assert job.cost_usd is None
        assert not Usage.objects.filter(tenant=client.tenant).exists()


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
def test_serverless_crash_before_ack_expires_job_but_retains_stake(client, s3, runpod, monkeypatch):
    from apps.orchestration.models import ScientificAttempt
    from apps.orchestration.tasks import sweep_scientific_serverless

    job = _running_job(client.tenant)

    def interrupted(self, payload, **kwargs):
        raise RuntimeError("worker stopped without knowing the submit outcome")

    monkeypatch.setattr(runpod, "submit", interrupted)
    with pytest.raises(RuntimeError, match="worker stopped"):
        run_offload_python(str(job.id))
    assert run_offload_python(str(job.id)) == {"status": "running"}
    ScientificAttempt.objects.filter(job=job).update(provider_deadline=timezone.now() - timedelta(seconds=1))
    assert sweep_scientific_serverless() == 0
    job.refresh_from_db()
    assert job.status == Job.Status.FAILED
    assert job.error_code == "serverless_submit_outcome_unknown"
    assert len(runpod.instances) == 1
    assert scientific.reserved_usd(client.tenant.id) == job.estimated_cost_usd


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
def test_serverless_never_launches_with_an_admitted_zero_rate(client, s3, runpod):
    job = _running_job(client.tenant)
    job.kwargs_json["scientific_serverless_rate"] = "0"
    job.save(update_fields=["kwargs_json"])

    assert run_offload_python(str(job.id))["status"] == "failed"
    assert not any(instance.submitted for instance in runpod.instances)
    assert scientific.reserved_usd(client.tenant.id) == 0


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD)
def test_serverless_provider_id_cannot_settle_two_attempts(client, s3, runpod, monkeypatch, tmp_path):
    from django.core.management import call_command
    from django.core.management.base import CommandError

    from apps.orchestration.models import ScientificAttempt

    monkeypatch.setattr(runpod, "finish", lambda self, _: {
        "status": "FAILED", "executionTime": 2_500, "error": "worker failed",
    }, raising=False)
    first, second = _running_job(client.tenant), _running_job(client.tenant)
    assert run_offload_python(str(first.id))["status"] == "failed"
    assert run_offload_python(str(second.id))["status"] == "failed"
    stored = ScientificAttempt.objects.get(job=first)
    outstanding = ScientificAttempt.objects.get(job=second)
    second.refresh_from_db()
    assert stored.provider_id == "rp-remote-1"
    assert outstanding.provider_id == ""
    assert second.error_code == "serverless_submit_outcome_unknown"
    assert scientific.reserved_usd(client.tenant.id) == second.estimated_cost_usd
    assert Usage.objects.get(tenant=client.tenant).counters["credit_usd_micros"] == 1_000

    ScientificAttempt.objects.filter(pk=outstanding.id).update(provider_deadline=timezone.now() - timedelta(seconds=1))
    receipt = tmp_path / "duplicate-provider-receipt.json"
    receipt.write_text(json.dumps({
        "attempt_id": str(outstanding.id), "endpoint_id": outstanding.endpoint_id,
        "resolution": "metered", "source": "provider receipt", "provider_id": stored.provider_id,
        "cost_usd": "0.001000",
    }))
    with pytest.raises(CommandError, match="already bound to another attempt"):
        call_command("resolve_scientific_serverless_attempt", str(outstanding.id), str(receipt))
    assert Usage.objects.get(tenant=client.tenant).counters["credit_usd_micros"] == 1_000


@pytest.mark.django_db
@pytest.mark.parametrize("placement", ["pod", "serverless"])
@override_settings(**(RUNPOD | {"RUNPOD_SCIENTIFIC_POD_PRICE_PER_HOUR_USD": "0.72", "ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS": True}))
def test_completed_worker_report_survives_interruption_in_provider_settlement(
    client, s3, runpod, pods, monkeypatch, placement
):
    class WorkerStopped(Exception):
        pass

    def stop(*args, **kwargs):
        raise WorkerStopped

    payload = b"returned scientific output"
    descriptor = {"payload_digest": "sha256:" + hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
    s3.objects[_content_key(client.tenant)] = BUNDLE
    if placement == "pod":
        job = _running_job(client.tenant, resources=POD_RESOURCES)
        pods.report = lambda fake, request: {"output": descriptor}
        monkeypatch.setattr(pods, "terminate", stop)
        provider = pods
    else:
        job = _running_job(client.tenant)
        runpod.finish = lambda fake, options: {
            "status": "COMPLETED", "output": {"output": descriptor}, "executionTime": 2500,
        }
        monkeypatch.setattr("apps.orchestration.tasks.serverless_attempts.observe", stop)
        provider = runpod

    with pytest.raises(WorkerStopped):
        run_offload_python(str(job.id))
    job.refresh_from_db()
    assert job.status == Job.Status.RUNNING
    assert job.output_publication_after is not None
    report = job.output_publication
    assert report["result"]["output"]["output"] == descriptor
    assert report["remote_id"] == ("pod-1" if placement == "pod" else "rp-remote-1")
    assert not job.output_artifact_version_id
    assert run_offload_python(str(job.id))["status"] == Job.Status.RUNNING
    assert len(provider.instances) == 1
