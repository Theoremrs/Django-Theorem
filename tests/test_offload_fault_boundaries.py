"""RC-14 offload fault-boundary tests (in-process + real PostgreSQL + multi-process).

Oracle and substitution scope:
- In-process tests exercise real Django ORM, transactions, locks, and ArtifactStore
  against SQLite or real PostgreSQL, with explicit stand-in RunPod clients and
  in-memory/loopback versioned S3 fixtures.
- Multi-process tests (when PostgreSQL + local ``valkey-server`` are available and
  ``THEOREM_TEST_OFFLOAD_LOCAL_PROCESS=1`` is set) run real separate OS processes for
  Django HTTP server, Valkey broker, Celery workers (killed with ``SIGKILL`` at exact
  fault boundaries), and Celery Beat, against an explicit ``LoopbackVersionedS3Fixture``
  and ``LoopbackRunpodFixture`` (never paid RunPod certification; CI exercises real
  MinIO + Docker via ``scripts/ci/test-offload-minio.sh --process``).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import timedelta
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Event, Lock, Thread
from time import monotonic, sleep
from urllib.parse import parse_qs, urlsplit, urlunsplit
from uuid import uuid4

import httpx
import psycopg
import pytest
import redis
from botocore.exceptions import ClientError
from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import close_old_connections, connection
from django.test import Client, override_settings
from django.utils import timezone

from apps.billing.models import Usage
from apps.keys.mint import mint_api_key
from apps.orchestration import scientific, serverless_attempts, tasks
from apps.orchestration.artifacts import (
    GZIP_CONTENT_TYPE,
    ArtifactStore,
    sha256_digest,
)
from apps.orchestration.models import Job, ScientificAttempt
from apps.orchestration.runpod import RunpodApiError
from apps.orchestration.tasks import (
    dispatch_admitted_offload,
    re_run_job,
    run_offload_python,
    sweep_offload_dispatch,
    sweep_offload_publications,
    sweep_scientific_serverless,
)
from apps.tenancy.models import Tenant


BUNDLE = gzip.compress(b"rc14 scientific computation bundle")
BUNDLE_DIGEST = sha256_digest(BUNDLE)
LOCK_DIGEST = "sha256:" + "b" * 64
PRICE = "0.0004"
RUNPOD_IMMUTABLE = {
    "OFFLOAD_EXECUTION_MODE": "runpod",
    "RUNPOD_API_KEY": "test-key",
    "RUNPOD_SCIENTIFIC_ENDPOINT_ID": "scientific-endpoint",
    "RUNPOD_SCIENTIFIC_IMAGE_DIGEST": "ghcr.io/theorem/scientific@sha256:rc14fixture",
    "RUNPOD_SCIENTIFIC_PRICE_PER_SECOND_USD": PRICE,
    "RUNPOD_POLL_INTERVAL_SECONDS": 0.1,
    "ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS": True,
}


class VersionedMemoryS3:
    """In-memory versioned S3 stand-in supporting IfNoneMatch='*' and retained versions."""

    def __init__(self) -> None:
        self.versions: dict[str, list[tuple[str, bytes, str]]] = {}
        self.presign_seconds = 1800
        self.next_version = 1
        self.put_hook = None
        self.get_hook = None

    def generate_presigned_url(self, operation, *, Params, ExpiresIn, HttpMethod):
        parts = [f"{k}={v}" for k, v in sorted(Params.items()) if k != "Bucket"]
        return f"https://storage.example/{operation}?{'&'.join(parts)}&expires={ExpiresIn}"

    def put_object(self, *, Bucket, Key, Body, ContentType, IfNoneMatch=None):
        if IfNoneMatch == "*" and self.versions.get(Key):
            raise ClientError(
                {
                    "Error": {"Code": "PreconditionFailed"},
                    "ResponseMetadata": {"HTTPStatusCode": 412},
                },
                "PutObject",
            )
        version_id = f"v{self.next_version}"
        self.next_version += 1
        self.versions.setdefault(Key, []).append((version_id, bytes(Body), ContentType))
        if self.put_hook is not None:
            self.put_hook(Key=Key, VersionId=version_id, Body=bytes(Body), ContentType=ContentType)
        return {"VersionId": version_id, "ETag": f'"{hashlib.md5(Body).hexdigest()}"'}

    def delete_object(self, *, Bucket, Key):
        self.versions.pop(Key, None)

    def get_object(self, *, Bucket, Key, VersionId=None):
        if self.get_hook is not None:
            self.get_hook(Key=Key, VersionId=VersionId)
        history = self.versions.get(Key)
        if not history:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                "GetObject",
            )
        if VersionId:
            for vid, body, content_type in history:
                if vid == VersionId:
                    return {
                        "ContentLength": len(body),
                        "ContentType": content_type,
                        "VersionId": vid,
                        "Body": io.BytesIO(body),
                    }
            raise ClientError(
                {"Error": {"Code": "NoSuchVersion"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                "GetObject",
            )
        vid, body, content_type = history[-1]
        return {
            "ContentLength": len(body),
            "ContentType": content_type,
            "VersionId": vid,
            "Body": io.BytesIO(body),
        }


class RecordingFakeRunpod:
    """Controllable stand-in for RunpodServerlessClient across fault boundaries."""

    SUCCESS = "COMPLETED"
    FAILURE_STATUSES = frozenset({"ERROR", "FAILED", "CANCELLED", "TIMED_OUT"})
    instances: list["RecordingFakeRunpod"] = []
    submits: list[tuple[str, dict]] = []
    status_polls: list[tuple[str, str]] = []
    on_submit = None
    on_wait = None
    on_status = None

    def __init__(self, **kwargs):
        self.endpoint_id = kwargs["endpoint_id"]
        self.cancelled: list[str] = []
        RecordingFakeRunpod.instances.append(self)

    def submit(self, payload, *, policy=None):
        RecordingFakeRunpod.submits.append((self.endpoint_id, payload))
        if RecordingFakeRunpod.on_submit is not None:
            return RecordingFakeRunpod.on_submit(self, payload, policy=policy)
        return type("Submitted", (), {"job_id": "rp-rc14-1", "status": "IN_QUEUE"})()

    def wait(self, job_id, **kwargs):
        if RecordingFakeRunpod.on_wait is not None:
            return RecordingFakeRunpod.on_wait(self, job_id, **kwargs)
        return self.status(job_id)

    def status(self, job_id):
        RecordingFakeRunpod.status_polls.append((self.endpoint_id, job_id))
        if RecordingFakeRunpod.on_status is not None:
            return RecordingFakeRunpod.on_status(self, job_id)
        return {"id": job_id, "status": "IN_PROGRESS"}

    def cancel(self, job_id):
        self.cancelled.append(job_id)
        return {"id": job_id, "status": "CANCELLED"}


@pytest.fixture
def versioned_s3(monkeypatch):
    memory = VersionedMemoryS3()

    def store():
        return ArtifactStore(
            endpoint_url="https://storage.example",
            access_key_id="owner",
            secret_access_key="owner-secret",
            region="us-east-1",
            bucket="rc14-artifacts",
            presign_seconds=memory.presign_seconds,
            max_bytes=1024 * 1024,
            client=memory,
            download_client=memory,
        )

    monkeypatch.setattr("apps.orchestration.api.ArtifactStore.from_settings", store)
    monkeypatch.setattr("apps.orchestration.tasks.ArtifactStore.from_settings", store)
    return memory


@pytest.fixture
def fake_runpod(monkeypatch):
    RecordingFakeRunpod.instances = []
    RecordingFakeRunpod.submits = []
    RecordingFakeRunpod.status_polls = []
    RecordingFakeRunpod.on_submit = None
    RecordingFakeRunpod.on_wait = None
    RecordingFakeRunpod.on_status = None
    monkeypatch.setattr("apps.orchestration.tasks.RunpodServerlessClient", RecordingFakeRunpod)
    return RecordingFakeRunpod


@pytest.fixture
def api_client(db):
    tenant = Tenant.objects.create(slug=f"rc14-{uuid4().hex[:10]}", display_name="RC14")
    minted = mint_api_key(tenant, scopes=["offload:*"])
    http = Client()
    http.defaults["HTTP_AUTHORIZATION"] = f"Bearer {minted.plaintext}"
    http.tenant = tenant
    return http


@pytest.fixture
def provenance(monkeypatch):
    posted: list[dict] = []
    monkeypatch.setattr(
        "bridges.rust_provenance.StubProvenanceClient.post_derivation",
        lambda self, payload: posted.append(payload) or {"ok": True},
    )
    return posted


def _bundle_key(tenant: Tenant) -> str:
    return f"tenants/{tenant.id}/content/{BUNDLE_DIGEST.removeprefix('sha256:')}"


def _invoke_payload(tenant: Tenant, operation_id: str | None = None, **param_overrides) -> dict:
    params = {
        "python": "3.13",
        "lock_digest": LOCK_DIGEST,
        "resources": {"placement": "serverless", "timeout_seconds": 30},
        "budget": {"max_usd": 1.0},
    }
    params.update(param_overrides)
    return {
        "operation": scientific.OPERATION,
        "operation_id": operation_id or f"rc14_{uuid4().hex}",
        "input": {
            "payload_digest": BUNDLE_DIGEST,
            "artifact_key": _bundle_key(tenant),
            "schema_json": "",
            "rows": None,
        },
        "params": params,
    }


def _post_json(client: Client, path: str, body: dict):
    return client.post(path, data=json.dumps(body), content_type="application/json")


def _admit_without_running(client: Client, versioned_s3: VersionedMemoryS3, monkeypatch, **overrides):
    dispatched: list[tuple[str, str]] = []

    def capture(args, **kwargs):
        dispatched.append((args[0], kwargs.get("task_id", "")))
        return type("Result", (), {"id": kwargs.get("task_id", "task-1")})()

    monkeypatch.setattr(dispatch_admitted_offload, "apply_async", capture)
    versioned_s3.put_object(
        Bucket="rc14-artifacts",
        Key=_bundle_key(client.tenant),
        Body=BUNDLE,
        ContentType=GZIP_CONTENT_TYPE,
    )
    body = _invoke_payload(client.tenant, **overrides)
    response = _post_json(client, "/internal/offload/invoke", body)
    assert response.status_code == 200, response.content
    return response.json()["job_id"], body, dispatched


# --- Boundary 1: Uncertain submit acknowledgment -----------------------------


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
@pytest.mark.parametrize(
    "failure_kind",
    ["transport_loss", "http_503", "missing_provider_id", "crash_before_record_id"],
)
def test_uncertain_submit_ack_preserves_unknown_liability_and_blocks_reallocation(
    api_client, versioned_s3, fake_runpod, monkeypatch, failure_kind,
):
    job_id, body, dispatched = _admit_without_running(api_client, versioned_s3, monkeypatch)

    class WorkerKilledAfterPost(RuntimeError):
        pass

    def submit(self, payload, *, policy=None):
        if failure_kind == "transport_loss":
            raise RunpodApiError("connection reset after POST")
        if failure_kind == "http_503":
            raise RunpodApiError("upstream 503", status_code=503)
        if failure_kind == "missing_provider_id":
            return type("Submitted", (), {"job_id": "", "status": "IN_QUEUE"})()
        raise WorkerKilledAfterPost("SIGKILL before provider ID recorded")

    fake_runpod.on_submit = submit

    if failure_kind == "crash_before_record_id":
        with pytest.raises(WorkerKilledAfterPost):
            dispatch_admitted_offload.run(job_id)
    else:
        outcome = dispatch_admitted_offload.run(job_id)
        assert outcome["status"] == "failed"

    job = Job.objects.get(pk=job_id)
    attempt = ScientificAttempt.objects.get(job=job)
    assert attempt.provider_id == ""
    assert attempt.closed_at is None
    assert scientific.reserved_usd(api_client.tenant.id) == job.estimated_cost_usd
    assert scientific.month_spend_usd() == job.estimated_cost_usd
    assert not Usage.objects.filter(tenant=api_client.tenant).exists()

    # Every recovery/replay surface must refuse to submit a second allocation.
    assert dispatch_admitted_offload.run(job_id)["status"] == job.status
    assert run_offload_python(job_id)["status"] == job.status
    assert re_run_job.run(job_id)["status"] == job.status
    Job.objects.filter(pk=job.pk).update(dispatch_after=timezone.now() - timedelta(seconds=1))
    assert sweep_offload_dispatch() == 0
    assert sweep_scientific_serverless() == 0
    replay = _post_json(api_client, "/internal/offload/invoke", body)
    assert replay.status_code == 200
    assert replay.json()["job_id"] == job_id and replay.json()["reused"] is True
    assert len(fake_runpod.submits) == 1

    # Once provider_deadline elapses, a crashed worker's unknown submit becomes failed
    # while STILL retaining the full reservation until operator settlement.
    if failure_kind == "crash_before_record_id":
        status_before = api_client.get(f"/internal/offload/{job_id}").json()
        assert status_before["provider_disposition"] == "submission_unacknowledged"
        ScientificAttempt.objects.filter(pk=attempt.pk).update(
            provider_deadline=timezone.now() - timedelta(seconds=1)
        )
        assert sweep_scientific_serverless() == 0
        job.refresh_from_db()

    assert job.status == Job.Status.FAILED
    assert job.error_code == "serverless_submit_outcome_unknown"
    status_after = api_client.get(f"/internal/offload/{job_id}").json()
    assert status_after["provider_disposition"] == "submission_unknown"
    assert status_after["provider_cost_pending"] is True
    assert scientific.reserved_usd(api_client.tenant.id) == job.estimated_cost_usd
    assert len(fake_runpod.submits) == 1
    assert len(dispatched) == 1


# --- Boundary 2: Provider ID persistence -> recover exact ID, publish, 1 debit


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
def test_crash_after_provider_id_persisted_recovers_output_and_charges_once_at_original_rate(
    api_client, versioned_s3, fake_runpod, provenance, monkeypatch,
):
    job_id, body, _dispatched = _admit_without_running(api_client, versioned_s3, monkeypatch)
    result_bytes = gzip.compress(b"rc14 persisted provider id result")
    result_digest = sha256_digest(result_bytes)
    staged_key_holder: list[str] = []

    class WorkerKilledAfterProviderId(RuntimeError):
        pass

    def submit(self, payload, *, policy=None):
        staged_key_holder.append(payload["output"]["artifact_key"])
        return type("Submitted", (), {"job_id": "rp-persisted-42", "status": "IN_QUEUE"})()

    # Kill immediately after record_provider_id commits (even before job.kwargs_json["runpod"] saves).
    original_record = tasks.scientific_attempts.record_provider_id

    def record_then_crash(attempt, provider_id):
        original_record(attempt, provider_id)
        raise WorkerKilledAfterProviderId("SIGKILL right after provider_id commit")

    fake_runpod.on_submit = submit
    with monkeypatch.context() as crash:
        crash.setattr(tasks.scientific_attempts, "record_provider_id", record_then_crash)
        with pytest.raises(WorkerKilledAfterProviderId):
            dispatch_admitted_offload.run(job_id)

    job = Job.objects.get(pk=job_id)
    attempt = ScientificAttempt.objects.get(job=job)
    assert job.status == Job.Status.RUNNING
    assert attempt.provider_id == "rp-persisted-42"
    assert attempt.endpoint_id == "scientific-endpoint"
    assert attempt.closed_at is None
    assert "runpod" not in job.kwargs_json
    assert scientific.reserved_usd(api_client.tenant.id) == job.estimated_cost_usd

    # Duplicate deliveries must never resubmit.
    assert dispatch_admitted_offload.run(job_id) == {"status": "running"}
    assert run_offload_python(job_id) == {"status": "running"}
    assert len(fake_runpod.submits) == 1

    # Remote worker finishes and uploads output bytes to the deterministic staging key.
    versioned_s3.put_object(
        Bucket="rc14-artifacts",
        Key=staged_key_holder[0],
        Body=result_bytes,
        ContentType=GZIP_CONTENT_TYPE,
    )
    fake_runpod.on_status = lambda self, remote_id: {
        "id": remote_id,
        "status": "COMPLETED",
        "executionTime": 2_500,
        "output": {
            "output": {"payload_digest": result_digest, "bytes": len(result_bytes)},
            "worker": {"executor": "runpod-serverless", "runpod_job_id": remote_id},
            "logs": "[worker] ok",
        },
    }

    # Even if endpoint and rate settings change before recovery, sweep MUST observe the
    # persisted endpoint/provider_id and settle under the original quoted rate (0.0004/s).
    ScientificAttempt.objects.filter(pk=attempt.pk).update(
        reconcile_after=timezone.now() - timedelta(seconds=1)
    )
    with override_settings(
        RUNPOD_SCIENTIFIC_ENDPOINT_ID="new-endpoint",
        RUNPOD_SCIENTIFIC_PRICE_PER_SECOND_USD="9.99",
    ):
        assert sweep_scientific_serverless() == 1
        assert sweep_scientific_serverless() == 0

    job.refresh_from_db()
    attempt.refresh_from_db()
    assert fake_runpod.status_polls == [("scientific-endpoint", "rp-persisted-42")]
    assert len(fake_runpod.submits) == 1
    assert job.status == Job.Status.SUCCEEDED
    assert job.output_payload_digest == result_digest
    assert job.output_artifact_version_id != ""
    assert job.output_artifact_key.startswith(f"tenants/{api_client.tenant.id}/sealed/offload/{job.id}/")
    assert job.output_publication is None and job.output_publication_after is None
    assert job.cost_usd == Decimal("0.001000")
    assert attempt.disposition == ScientificAttempt.Disposition.METERED
    assert attempt.closed_at is not None
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000
    assert scientific.reserved_usd(api_client.tenant.id) == 0
    assert len(provenance) == 1

    status = api_client.get(f"/internal/offload/{job_id}").json()
    assert status["status"] == "succeeded"
    assert status["cost_usd"] == pytest.approx(0.001)
    assert status["provider_disposition"] == "metered"
    assert status["provider_cost_pending"] is False
    assert status["output"]["payload_digest"] == result_digest
    assert f"VersionId={job.output_artifact_version_id}" in status["output"]["download_url"]


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
def test_crash_after_provider_id_persisted_recovers_remote_failure_before_deadline(
    api_client, versioned_s3, fake_runpod, monkeypatch,
):
    job_id, _body, _dispatched = _admit_without_running(api_client, versioned_s3, monkeypatch)

    class WorkerKilled(RuntimeError):
        pass

    fake_runpod.on_wait = lambda *args, **kwargs: (_ for _ in ()).throw(WorkerKilled("killed"))
    with pytest.raises(WorkerKilled):
        dispatch_admitted_offload.run(job_id)

    attempt = ScientificAttempt.objects.get(job_id=job_id)
    assert attempt.provider_id == "rp-rc14-1"
    # Deadline is still in the future; remote provider reports FAILED with executionTime.
    assert attempt.provider_deadline > timezone.now()
    fake_runpod.on_status = lambda self, remote_id: {
        "id": remote_id,
        "status": "FAILED",
        "executionTime": 2_500,
        "error": "oom: GPU memory exhausted",
        "output": {"code": "oom", "logs": "[worker] CUDA OOM"},
    }
    ScientificAttempt.objects.filter(pk=attempt.pk).update(
        reconcile_after=timezone.now() - timedelta(seconds=1)
    )
    assert sweep_scientific_serverless() == 1
    assert sweep_scientific_serverless() == 0

    job = Job.objects.get(pk=job_id)
    attempt.refresh_from_db()
    assert job.status == Job.Status.FAILED
    assert job.error_code == "oom"
    assert job.cost_usd == Decimal("0.001000")
    assert attempt.disposition == ScientificAttempt.Disposition.METERED
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000
    assert scientific.reserved_usd(api_client.tenant.id) == 0
    assert len(fake_runpod.submits) == 1


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
def test_crash_after_provider_id_persisted_publishes_output_and_holds_cost_until_execution_time(
    api_client, versioned_s3, fake_runpod, provenance, monkeypatch,
):
    """Completed output without executionTime publishes once and holds reservation until metered."""
    job_id, _body, _dispatched = _admit_without_running(api_client, versioned_s3, monkeypatch)
    result_bytes = gzip.compress(b"output before executionTime arrives")
    result_digest = sha256_digest(result_bytes)
    staged_key: list[str] = []

    class WorkerKilled(RuntimeError):
        pass

    def submit(self, payload, *, policy=None):
        staged_key.append(payload["output"]["artifact_key"])
        return type("Submitted", (), {"job_id": "rp-delayed-meter-1", "status": "IN_QUEUE"})()

    fake_runpod.on_submit = submit
    fake_runpod.on_wait = lambda *args, **kwargs: (_ for _ in ()).throw(WorkerKilled("killed"))
    with pytest.raises(WorkerKilled):
        dispatch_admitted_offload.run(job_id)

    versioned_s3.put_object(
        Bucket="rc14-artifacts", Key=staged_key[0], Body=result_bytes, ContentType=GZIP_CONTENT_TYPE,
    )
    replies = iter([
        {
            "id": "rp-delayed-meter-1",
            "status": "COMPLETED",
            "output": {"output": {"payload_digest": result_digest, "bytes": len(result_bytes)}},
        },
        {
            "id": "rp-delayed-meter-1",
            "status": "COMPLETED",
            "executionTime": 2_500,
            "output": {"output": {"payload_digest": result_digest, "bytes": len(result_bytes)}},
        },
    ])
    fake_runpod.on_status = lambda self, remote_id: next(replies)
    attempt = ScientificAttempt.objects.get(job_id=job_id)

    # Poll 1: output is published immediately, while cost remains pending & reserved.
    ScientificAttempt.objects.filter(pk=attempt.pk).update(
        reconcile_after=timezone.now() - timedelta(seconds=1)
    )
    assert sweep_scientific_serverless() == 0
    job = Job.objects.get(pk=job_id)
    assert job.status == Job.Status.SUCCEEDED
    assert job.output_artifact_version_id != ""
    assert job.cost_usd is None
    assert scientific.reserved_usd(api_client.tenant.id) == job.estimated_cost_usd
    assert api_client.get(f"/internal/offload/{job_id}").json()["provider_cost_pending"] is True
    assert len(provenance) == 1

    # Poll 2: executionTime arrives -> settled once, provenance NOT reposted.
    ScientificAttempt.objects.filter(pk=attempt.pk).update(
        reconcile_after=timezone.now() - timedelta(seconds=1)
    )
    assert sweep_scientific_serverless() == 1
    assert sweep_scientific_serverless() == 0
    job.refresh_from_db()
    assert job.cost_usd == Decimal("0.001000")
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000
    assert scientific.reserved_usd(api_client.tenant.id) == 0
    assert len(provenance) == 1


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
def test_crash_after_record_only_recovers_even_when_image_digest_changes(
    api_client, versioned_s3, fake_runpod, provenance, monkeypatch,
):
    """Recovery uses the originally recorded output_publication even after worker image rotation."""
    job_id, _body, _dispatched = _admit_without_running(api_client, versioned_s3, monkeypatch)
    result_bytes = gzip.compress(b"original image output")
    result_digest = sha256_digest(result_bytes)

    def submit(self, payload, *, policy=None):
        versioned_s3.put_object(
            Bucket="rc14-artifacts",
            Key=payload["output"]["artifact_key"],
            Body=result_bytes,
            ContentType=GZIP_CONTENT_TYPE,
        )
        return type("Submitted", (), {"job_id": "rp-rot-1", "status": "IN_QUEUE"})()

    completed = {
        "id": "rp-rot-1",
        "status": "COMPLETED",
        "executionTime": 2_500,
        "output": {"output": {"payload_digest": result_digest, "bytes": len(result_bytes)}},
    }
    fake_runpod.on_submit = submit
    fake_runpod.on_status = lambda self, remote_id: completed

    class WorkerKilled(RuntimeError):
        pass

    with monkeypatch.context() as crash:
        crash.setattr(
            serverless_attempts,
            "observe",
            lambda *args, **kwargs: (_ for _ in ()).throw(WorkerKilled("killed before observe")),
        )
        with pytest.raises(WorkerKilled):
            dispatch_admitted_offload.run(job_id)

    attempt = ScientificAttempt.objects.get(job_id=job_id)
    ScientificAttempt.objects.filter(pk=attempt.pk).update(
        reconcile_after=timezone.now() - timedelta(seconds=1)
    )
    with override_settings(RUNPOD_SCIENTIFIC_IMAGE_DIGEST="ghcr.io/theorem/scientific@sha256:rotated"):
        assert sweep_scientific_serverless() == 1
        assert sweep_scientific_serverless() == 0

    job = Job.objects.get(pk=job_id)
    assert job.status == Job.Status.SUCCEEDED
    assert job.output_payload_digest == result_digest
    assert job.cost_usd == Decimal("0.001000")
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000
    assert provenance[0]["activity"]["code_ref"] == RUNPOD_IMMUTABLE["RUNPOD_SCIENTIFIC_IMAGE_DIGEST"]


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
def test_downstream_provenance_failure_after_settlement_preserves_usage_without_redebit(
    api_client, versioned_s3, fake_runpod, monkeypatch,
):
    """If downstream acceptance/provenance raises after DB commit, usage remains settled once."""
    job_id, body, _dispatched = _admit_without_running(api_client, versioned_s3, monkeypatch)
    result_bytes = gzip.compress(b"downstream failure output")
    result_digest = sha256_digest(result_bytes)

    def submit(self, payload, *, policy=None):
        versioned_s3.put_object(
            Bucket="rc14-artifacts",
            Key=payload["output"]["artifact_key"],
            Body=result_bytes,
            ContentType=GZIP_CONTENT_TYPE,
        )
        return type("Submitted", (), {"job_id": "rp-downstream-1", "status": "IN_QUEUE"})()

    fake_runpod.on_submit = submit
    fake_runpod.on_status = lambda self, remote_id: {
        "id": remote_id,
        "status": "COMPLETED",
        "executionTime": 2_500,
        "output": {"output": {"payload_digest": result_digest, "bytes": len(result_bytes)}},
    }

    class DownstreamRejected(RuntimeError):
        pass

    monkeypatch.setattr(
        tasks,
        "_post_provenance",
        lambda *args, **kwargs: (_ for _ in ()).throw(DownstreamRejected("work acceptance down")),
    )
    with pytest.raises(DownstreamRejected):
        dispatch_admitted_offload.run(job_id)

    job = Job.objects.get(pk=job_id)
    assert job.status == Job.Status.SUCCEEDED
    assert job.cost_usd == Decimal("0.001000")
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000
    assert scientific.reserved_usd(api_client.tenant.id) == 0

    # Replay settles zero additional debits and returns the settled job.
    assert dispatch_admitted_offload.run(job_id) == {"status": "succeeded"}
    replay = _post_json(api_client, "/internal/offload/invoke", body)
    assert replay.status_code == 200 and replay.json()["reused"] is True
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000


# --- Boundary 3: Immutable output created before accepted publication --------


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
def test_crash_after_immutable_output_created_publishes_original_version_without_rerun_or_redebit(
    api_client, versioned_s3, fake_runpod, provenance, monkeypatch,
):
    job_id, _body, _dispatched = _admit_without_running(api_client, versioned_s3, monkeypatch)
    original_bytes = gzip.compress(b"exact original immutable result")
    tampered_bytes = gzip.compress(b"tampered staging bytes after crash")
    original_digest = sha256_digest(original_bytes)
    sealed_versions: list[tuple[str, str]] = []
    staging_key_holder: list[str] = []

    class WorkerKilledAfterSealedPut(RuntimeError):
        pass

    def submit(self, payload, *, policy=None):
        staging_key_holder.append(payload["output"]["artifact_key"])
        versioned_s3.put_object(
            Bucket="rc14-artifacts",
            Key=payload["output"]["artifact_key"],
            Body=original_bytes,
            ContentType=GZIP_CONTENT_TYPE,
        )
        return type("Submitted", (), {"job_id": "rp-sealed-1", "status": "IN_QUEUE"})()

    fake_runpod.on_submit = submit
    fake_runpod.on_status = lambda self, remote_id: {
        "id": remote_id,
        "status": "COMPLETED",
        "executionTime": 2_500,
        "output": {"output": {"payload_digest": original_digest, "bytes": len(original_bytes)}},
    }

    def crash_right_after_sealed_object_created(*, Key, VersionId, Body, ContentType):
        if "/sealed/offload/" in Key:
            sealed_versions.append((Key, VersionId))
            raise WorkerKilledAfterSealedPut("SIGKILL after immutable object PUT before DB commit")

    versioned_s3.put_hook = crash_right_after_sealed_object_created
    with pytest.raises(WorkerKilledAfterSealedPut):
        dispatch_admitted_offload.run(job_id)

    versioned_s3.put_hook = None
    assert len(sealed_versions) == 1
    sealed_key, original_version = sealed_versions[0]

    # DB still has job RUNNING with no accepted publication, while settlement already committed once.
    job = Job.objects.get(pk=job_id)
    assert job.status == Job.Status.RUNNING
    assert job.output_artifact_version_id == ""
    assert job.output_publication is not None
    assert job.cost_usd == Decimal("0.001000")
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000
    assert provenance == []

    # Mutate staging object after crash to prove recovery uses the already-created immutable object!
    versioned_s3.put_object(
        Bucket="rc14-artifacts",
        Key=staging_key_holder[0],
        Body=tampered_bytes,
        ContentType=GZIP_CONTENT_TYPE,
    )

    Job.objects.filter(pk=job.pk).update(output_publication_after=timezone.now() - timedelta(seconds=1))
    assert sweep_offload_publications() == 1
    assert sweep_offload_publications() == 0
    assert sweep_scientific_serverless() == 0

    job.refresh_from_db()
    assert job.status == Job.Status.SUCCEEDED
    assert job.output_artifact_key == sealed_key
    assert job.output_artifact_version_id == original_version
    assert job.output_payload_digest == original_digest
    assert job.output_publication is None and job.output_publication_after is None
    assert len(versioned_s3.versions[sealed_key]) == 1
    assert len(fake_runpod.submits) == 1
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000
    assert len(provenance) == 1


# --- Boundary 4: Accounting settlement before caller receipt -----------------


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
def test_accounting_settlement_before_receipt_replays_with_zero_extra_debits(
    api_client, versioned_s3, fake_runpod, provenance, monkeypatch,
):
    job_id, body, _dispatched = _admit_without_running(api_client, versioned_s3, monkeypatch)
    result_bytes = gzip.compress(b"settled before receipt")
    result_digest = sha256_digest(result_bytes)
    staging_key_holder: list[str] = []

    def submit(self, payload, *, policy=None):
        staging_key_holder.append(payload["output"]["artifact_key"])
        versioned_s3.put_object(
            Bucket="rc14-artifacts",
            Key=payload["output"]["artifact_key"],
            Body=result_bytes,
            ContentType=GZIP_CONTENT_TYPE,
        )
        return type("Submitted", (), {"job_id": "rp-settled-1", "status": "IN_QUEUE"})()

    completed_state = {
        "id": "rp-settled-1",
        "status": "COMPLETED",
        "executionTime": 2_500,
        "output": {"output": {"payload_digest": result_digest, "bytes": len(result_bytes)}},
    }
    fake_runpod.on_submit = submit
    fake_runpod.on_status = lambda self, remote_id: completed_state

    class WorkerKilledAfterSettlement(RuntimeError):
        pass

    original_observe = serverless_attempts.observe

    def settle_then_crash(attempt, state):
        settled = original_observe(attempt, state)
        assert settled is True
        raise WorkerKilledAfterSettlement("SIGKILL after debit commit before receipt/publication")

    with monkeypatch.context() as crash:
        crash.setattr(serverless_attempts, "observe", settle_then_crash)
        with pytest.raises(WorkerKilledAfterSettlement):
            dispatch_admitted_offload.run(job_id)

    # Debit committed once; publication is pending recovery.
    job = Job.objects.get(pk=job_id)
    attempt = ScientificAttempt.objects.get(job=job)
    assert attempt.closed_at is not None
    assert attempt.disposition == ScientificAttempt.Disposition.METERED
    assert job.cost_usd == Decimal("0.001000")
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000

    # Recovery finishes publication without any extra debit.
    Job.objects.filter(pk=job.pk).update(output_publication_after=timezone.now() - timedelta(seconds=1))
    assert sweep_offload_publications() == 1
    job.refresh_from_db()
    assert job.status == Job.Status.SUCCEEDED
    original_version = job.output_artifact_version_id

    # Duplicate receipt / settlement / task / invoke replays settle zero additional debits.
    assert serverless_attempts.observe(attempt, completed_state) is False
    scientific.charge(job, Decimal("0.001000"))
    assert dispatch_admitted_offload.run(job_id) == {"status": "succeeded"}
    assert run_offload_python(job_id) == {"status": "succeeded"}
    assert sweep_scientific_serverless() == 0
    assert sweep_offload_publications() == 0
    replay = _post_json(api_client, "/internal/offload/invoke", body)
    assert replay.status_code == 200
    assert replay.json() == {
        "job_id": job_id,
        "operation_id": body["operation_id"],
        "status": "succeeded",
        "reused": True,
    }
    read_receipt = api_client.get(f"/internal/offload/{job_id}").json()
    assert read_receipt["status"] == "succeeded"
    assert read_receipt["cost_usd"] == pytest.approx(0.001)
    assert read_receipt["provider_disposition"] == "metered"
    assert f"VersionId={original_version}" in read_receipt["output"]["download_url"]
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000
    assert len(fake_runpod.submits) == 1
    assert len(provenance) == 1


@pytest.mark.django_db(transaction=True)
@override_settings(**(RUNPOD_IMMUTABLE | {"ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS": False}))
def test_non_versioned_complete_replay_preserves_succeeded_job_and_posts_provenance_once(
    api_client, versioned_s3, provenance,
):
    """Replaying _complete_runpod on an already-succeeded non-versioned job must be idempotent."""
    result_bytes = gzip.compress(b"non-versioned result")
    result_digest = sha256_digest(result_bytes)
    store = ArtifactStore.from_settings()
    job = Job.objects.create(
        tenant=api_client.tenant,
        operation=scientific.OPERATION,
        operation_id=f"rc14-nv-{uuid4().hex}",
        status=Job.Status.RUNNING,
    )
    staging = store.output_key(job.tenant_id, job.operation_id, extension=scientific.OUTPUT_EXTENSION)
    versioned_s3.put_object(
        Bucket="rc14-artifacts", Key=staging, Body=result_bytes, ContentType=GZIP_CONTENT_TYPE,
    )
    ok_result = {
        "status": "COMPLETED",
        "output": {"output": {"payload_digest": result_digest, "bytes": len(result_bytes)}},
    }
    first = tasks._complete_runpod(
        job, store, staging, ok_result, is_scientific=True, remote_id="rp-nv-1",
        engine="runpod-serverless", image_digest="img@sha256:1",
    )
    assert first["status"] == "succeeded"
    # Replay same completion -> idempotent, no second provenance write.
    second = tasks._complete_runpod(
        job, store, staging, ok_result, is_scientific=True, remote_id="rp-nv-1",
        engine="runpod-serverless", image_digest="img@sha256:1",
    )
    assert second == first
    assert len(provenance) == 1
    # Replay failure against already-succeeded job -> conflict, never flips SUCCEEDED to FAILED.
    bad = tasks._complete_runpod(
        job, store, staging, {"status": "FAILED", "error": "late failure"},
        is_scientific=True, remote_id="rp-nv-1", engine="runpod-serverless", image_digest="img@sha256:1",
    )
    assert bad["status"] == "conflict"
    job.refresh_from_db()
    assert job.status == Job.Status.SUCCEEDED


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
def test_operator_receipt_replay_after_settlement_settles_zero_additional_debits(
    api_client, versioned_s3, fake_runpod, monkeypatch, tmp_path,
):
    job_id, _body, _dispatched = _admit_without_running(api_client, versioned_s3, monkeypatch)
    fake_runpod.on_submit = lambda *args, **kwargs: (_ for _ in ()).throw(
        RunpodApiError("lost ack")
    )
    assert dispatch_admitted_offload.run(job_id)["status"] == "failed"
    attempt = ScientificAttempt.objects.get(job_id=job_id)
    ScientificAttempt.objects.filter(pk=attempt.pk).update(
        provider_deadline=timezone.now() - timedelta(seconds=1)
    )
    receipt_path = tmp_path / "metered-receipt.json"
    receipt = {
        "attempt_id": str(attempt.id),
        "endpoint_id": attempt.endpoint_id,
        "provider_id": "rp-operator-9",
        "resolution": "metered",
        "cost_usd": "0.015000",
        "source": "runpod-billing-export-1",
    }
    receipt_path.write_text(json.dumps(receipt))

    # First delivery commits; duplicate replay simulates caller crash before seeing CLI exit.
    call_command("resolve_scientific_serverless_attempt", str(attempt.id), str(receipt_path), stdout=io.StringIO())
    call_command("resolve_scientific_serverless_attempt", str(attempt.id), str(receipt_path), stdout=io.StringIO())

    job = Job.objects.get(pk=job_id)
    attempt.refresh_from_db()
    assert job.cost_usd == Decimal("0.015000")
    assert attempt.disposition == ScientificAttempt.Disposition.OPERATOR_METERED
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 15_000
    assert scientific.reserved_usd(api_client.tenant.id) == 0

    # Conflicting receipt is refused without changing settled usage.
    conflict_path = tmp_path / "conflict-receipt.json"
    conflict_path.write_text(json.dumps(receipt | {"cost_usd": "0.020000"}))
    with pytest.raises(CommandError, match="different settlement"):
        call_command("resolve_scientific_serverless_attempt", str(attempt.id), str(conflict_path), stdout=io.StringIO())
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 15_000


# --- Boundary 5: Failed publication / acceptance after cost incurred ---------


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
@pytest.mark.parametrize(
    "failure_mode",
    ["digest_mismatch", "missing_staged_output", "sealed_put_403", "handler_error"],
)
def test_failed_publication_after_cost_incurred_preserves_single_settled_debit(
    api_client, versioned_s3, fake_runpod, provenance, monkeypatch, failure_mode,
):
    job_id, _body, _dispatched = _admit_without_running(api_client, versioned_s3, monkeypatch)
    good_bytes = gzip.compress(b"valid output")
    good_digest = sha256_digest(good_bytes)

    def submit(self, payload, *, policy=None):
        staging_key = payload["output"]["artifact_key"]
        if failure_mode == "digest_mismatch":
            versioned_s3.put_object(
                Bucket="rc14-artifacts", Key=staging_key, Body=gzip.compress(b"corrupt"),
                ContentType=GZIP_CONTENT_TYPE,
            )
        elif failure_mode == "sealed_put_403":
            versioned_s3.put_object(
                Bucket="rc14-artifacts", Key=staging_key, Body=good_bytes,
                ContentType=GZIP_CONTENT_TYPE,
            )

            def forbid_sealed(*, Key, VersionId, Body, ContentType):
                if "/sealed/offload/" in Key:
                    versioned_s3.versions.pop(Key, None)
                    raise ClientError(
                        {"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}},
                        "PutObject",
                    )

            versioned_s3.put_hook = forbid_sealed
        return type("Submitted", (), {"job_id": "rp-cost-fail-1", "status": "IN_QUEUE"})()

    def status_reply(self, remote_id):
        if failure_mode == "handler_error":
            return {
                "id": remote_id,
                "status": "COMPLETED",
                "executionTime": 2_500,
                "output": {"error": "environment_mismatch: wrong lock", "code": "environment_mismatch"},
            }
        return {
            "id": remote_id,
            "status": "COMPLETED",
            "executionTime": 2_500,
            "output": {"output": {"payload_digest": good_digest, "bytes": len(good_bytes)}},
        }

    fake_runpod.on_submit = submit
    fake_runpod.on_status = status_reply

    # Change live tariff after admission to confirm original quoted rate (0.0004/s) governs.
    with override_settings(RUNPOD_SCIENTIFIC_PRICE_PER_SECOND_USD="5.00"):
        outcome = dispatch_admitted_offload.run(job_id)

    assert outcome["status"] == "failed"
    job = Job.objects.get(pk=job_id)
    attempt = ScientificAttempt.objects.get(job=job)
    assert job.status == Job.Status.FAILED
    assert job.output_artifact_key == ""
    assert job.output_artifact_version_id == ""
    assert job.output_publication is None and job.output_publication_after is None
    assert job.cost_usd == Decimal("0.001000")
    assert attempt.disposition == ScientificAttempt.Disposition.METERED
    assert attempt.closed_at is not None
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000
    assert scientific.reserved_usd(api_client.tenant.id) == 0
    assert scientific.month_spend_usd() == Decimal("0.001000")
    assert provenance == []

    # Follow-up sweeps never erase or double-charge incurred usage.
    assert sweep_scientific_serverless() == 0
    assert sweep_offload_publications() == 0
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
def test_failed_publication_with_pending_meter_retains_liability_until_settled(
    api_client, versioned_s3, fake_runpod, monkeypatch,
):
    job_id, _body, _dispatched = _admit_without_running(api_client, versioned_s3, monkeypatch)
    good_bytes = gzip.compress(b"missing from s3")
    good_digest = sha256_digest(good_bytes)

    # First status lacks executionTime; staged output is missing -> publication fails.
    polls = iter([
        {
            "id": "rp-pending-cost-1",
            "status": "COMPLETED",
            "output": {"output": {"payload_digest": good_digest, "bytes": len(good_bytes)}},
        },
        {
            "id": "rp-pending-cost-1",
            "status": "COMPLETED",
            "output": {"output": {"payload_digest": good_digest, "bytes": len(good_bytes)}},
        },
        {
            "id": "rp-pending-cost-1",
            "status": "COMPLETED",
            "executionTime": 2_500,
            "output": {"output": {"payload_digest": good_digest, "bytes": len(good_bytes)}},
        },
    ])
    fake_runpod.on_submit = lambda *args, **kwargs: type(
        "Submitted", (), {"job_id": "rp-pending-cost-1", "status": "IN_QUEUE"}
    )()
    fake_runpod.on_status = lambda self, remote_id: next(polls)

    assert dispatch_admitted_offload.run(job_id)["status"] == "failed"
    job = Job.objects.get(pk=job_id)
    attempt = ScientificAttempt.objects.get(job=job)
    assert job.status == Job.Status.FAILED
    assert job.cost_usd is None
    assert attempt.closed_at is None
    assert scientific.reserved_usd(api_client.tenant.id) == job.estimated_cost_usd

    # Later sweep receives executionTime -> settles once under original rate without flipping FAILED.
    ScientificAttempt.objects.filter(pk=attempt.pk).update(
        reconcile_after=timezone.now() - timedelta(seconds=1)
    )
    with override_settings(RUNPOD_SCIENTIFIC_PRICE_PER_SECOND_USD="9.99"):
        assert sweep_scientific_serverless() == 1
        assert sweep_scientific_serverless() == 0

    job.refresh_from_db()
    attempt.refresh_from_db()
    assert job.status == Job.Status.FAILED
    assert job.cost_usd == Decimal("0.001000")
    assert attempt.disposition == ScientificAttempt.Disposition.METERED
    assert Usage.objects.get(tenant=api_client.tenant).counters[scientific.CREDIT_METER] == 1_000
    assert scientific.reserved_usd(api_client.tenant.id) == 0


# --- Boundary 6: Beat/scanner recovery unambiguity ---------------------------


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
def test_sweep_offload_dispatch_never_republishes_active_or_terminal_jobs(
    api_client, versioned_s3, monkeypatch,
):
    job_id, _body, dispatched = _admit_without_running(api_client, versioned_s3, monkeypatch)
    initial_task_id = Job.objects.get(pk=job_id).celery_task_id
    assert len(dispatched) == 1

    # Even if dispatch_after is overdue, active/terminal jobs are never republished.
    for status in (Job.Status.RUNNING, Job.Status.SUCCEEDED, Job.Status.FAILED, Job.Status.CANCELED):
        Job.objects.filter(pk=job_id).update(
            status=status, dispatch_after=timezone.now() - timedelta(minutes=5)
        )
        assert sweep_offload_dispatch() == 0
        assert len(dispatched) == 1
        assert Job.objects.get(pk=job_id).celery_task_id == initial_task_id

    # A genuinely queued overdue job is recovered exactly once with a new task_id.
    Job.objects.filter(pk=job_id).update(
        status=Job.Status.QUEUED, dispatch_after=timezone.now() - timedelta(seconds=1)
    )
    assert sweep_offload_dispatch() == 1
    assert sweep_offload_dispatch() == 0
    recovered_task_id = Job.objects.get(pk=job_id).celery_task_id
    assert recovered_task_id != initial_task_id
    assert dispatched == [(job_id, initial_task_id), (job_id, recovered_task_id)]


# --- Boundary 7: Same key + same digest recovers; changed digest refuses -----


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
def test_idempotency_key_recovers_canonical_digest_and_refuses_every_mutation(
    api_client, versioned_s3, monkeypatch,
):
    job_id, body, dispatched = _admit_without_running(
        api_client, versioned_s3, monkeypatch, operation_id="rc14-idem-key-1"
    )
    # Reordered JSON keys produce identical canonical request digest -> recovers exact same job.
    reordered = {
        "params": {
            "budget": {"max_usd": 1.0},
            "resources": {"timeout_seconds": 30, "placement": "serverless"},
            "lock_digest": LOCK_DIGEST,
            "python": "3.13",
        },
        "input": {
            "rows": None,
            "schema_json": "",
            "artifact_key": body["input"]["artifact_key"],
            "payload_digest": BUNDLE_DIGEST,
        },
        "operation_id": "rc14-idem-key-1",
        "operation": scientific.OPERATION,
    }
    recovered = _post_json(api_client, "/internal/offload/invoke", reordered)
    assert recovered.status_code == 200
    assert recovered.json()["job_id"] == job_id and recovered.json()["reused"] is True

    mutations = [
        {**body, "params": {**body["params"], "budget": {"max_usd": 2.0}}},
        {**body, "params": {**body["params"], "resources": {"placement": "serverless", "timeout_seconds": 60}}},
        {**body, "input": {**body["input"], "payload_digest": "sha256:" + "f" * 64}},
        {**body, "operation": "data_science.gnn.embed"},
        {**body, "input_entity_ids": ["entity-1"]},
    ]
    for mutated in mutations:
        refused = _post_json(api_client, "/internal/offload/invoke", mutated)
        assert refused.status_code == 409, mutated
    assert Job.objects.filter(tenant=api_client.tenant, operation_id="rc14-idem-key-1").count() == 1
    assert len(dispatched) == 1


@pytest.mark.django_db(transaction=True)
@override_settings(**RUNPOD_IMMUTABLE)
def test_postgres_concurrent_same_key_same_and_changed_digest(api_client, versioned_s3, monkeypatch):
    if connection.vendor != "postgresql":
        pytest.skip("PostgreSQL is required for concurrent admission races")

    monkeypatch.setattr(
        dispatch_admitted_offload,
        "apply_async",
        lambda args, **kwargs: type("Result", (), {"id": kwargs.get("task_id", "")})(),
    )
    versioned_s3.put_object(
        Bucket="rc14-artifacts", Key=_bundle_key(api_client.tenant), Body=BUNDLE,
        ContentType=GZIP_CONTENT_TYPE,
    )
    minted = mint_api_key(api_client.tenant, scopes=["offload:*"])

    def call(payload, barrier):
        close_old_connections()
        try:
            http = Client(HTTP_AUTHORIZATION=f"Bearer {minted.plaintext}")
            barrier.wait()
            resp = _post_json(http, "/internal/offload/invoke", payload)
            return resp.status_code, resp.json()
        finally:
            connection.close()

    # 1) Same key + same digest concurrently -> both 200, one reused=False, one reused=True, 1 Job.
    same_op = f"rc14-race-same-{uuid4().hex}"
    same_body = _invoke_payload(api_client.tenant, operation_id=same_op)
    b1 = Barrier(2, timeout=5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(call, same_body, b1)
        f2 = pool.submit(call, same_body, b1)
        r1, r2 = f1.result(timeout=10), f2.result(timeout=10)
    assert r1[0] == 200 and r2[0] == 200
    assert r1[1]["job_id"] == r2[1]["job_id"]
    assert sorted([r1[1]["reused"], r2[1]["reused"]]) == [False, True]
    assert Job.objects.filter(tenant=api_client.tenant, operation_id=same_op).count() == 1

    # 2) Same key + changed digest concurrently -> one 200, one 409, 1 Job.
    diff_op = f"rc14-race-diff-{uuid4().hex}"
    body_a = _invoke_payload(api_client.tenant, operation_id=diff_op, budget={"max_usd": 1.0})
    body_b = _invoke_payload(api_client.tenant, operation_id=diff_op, budget={"max_usd": 2.0})
    b3 = Barrier(2, timeout=5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(call, body_a, b3)
        fb = pool.submit(call, body_b, b3)
        ra, rb = fa.result(timeout=10), fb.result(timeout=10)
    assert sorted([ra[0], rb[0]]) == [200, 409]
    assert Job.objects.filter(tenant=api_client.tenant, operation_id=diff_op).count() == 1


# --- Real Multi-Process Fault-Boundary Suite (PG + Valkey + Workers + Beat) --


def _until(description, check, *, seconds=30):
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        try:
            value = check()
            if value:
                return value
        except (httpx.TransportError, redis.ConnectionError):
            pass
        sleep(0.15)
    pytest.fail(f"timed out waiting for {description}", pytrace=False)


def _loopback_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _stop_proc(process, sig=signal.SIGTERM):
    if process.poll() is None:
        process.send_signal(sig)
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


class LoopbackVersionedS3Fixture:
    """Explicit loopback S3 stand-in with real HTTP, versioning, IfNoneMatch, and hooks.

    Not a substitute for MinIO CI qualification; used for local multi-process SIGKILL
    rehearsal when MinIO/Docker is unavailable.
    """

    def __init__(self, *, owner_key: str, reader_key: str) -> None:
        self.owner_key = owner_key
        self.reader_key = reader_key
        self.lock = Lock()
        self.versions: dict[tuple[str, str], list[tuple[str, bytes, str]]] = {}
        self.counter = 0
        self.on_put_sealed = None  # optional callback(key, version_id)
        self.server: ThreadingHTTPServer | None = None
        self.endpoint: str = ""

    def _caller_key(self, handler: BaseHTTPRequestHandler, query: dict[str, list[str]]) -> str:
        cred = (query.get("X-Amz-Credential") or [""])[0]
        if cred:
            return cred.split("/", 1)[0]
        auth = handler.headers.get("Authorization", "")
        if "Credential=" in auth:
            return auth.split("Credential=", 1)[1].split("/", 1)[0]
        return ""

    def start(self) -> str:
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                return

            def _send(self, code: int, body: bytes = b"", headers: dict[str, str] | None = None):
                self.send_response(code)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _split(self):
                parsed = urlsplit(self.path)
                parts = parsed.path.lstrip("/").split("/", 1)
                bucket = parts[0]
                key = parts[1] if len(parts) > 1 else ""
                return bucket, key, parse_qs(parsed.query)

            def do_PUT(self):
                bucket, key, query = self._split()
                caller = fixture._caller_key(self, query)
                if caller != fixture.owner_key:
                    self._send(403, b"<Error><Code>AccessDenied</Code></Error>")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length else b""
                content_type = self.headers.get("Content-Type", "application/octet-stream")
                if_none_match = self.headers.get("If-None-Match")
                with fixture.lock:
                    existing = fixture.versions.get((bucket, key))
                    if if_none_match == "*" and existing:
                        self._send(412, b"<Error><Code>PreconditionFailed</Code></Error>")
                        return
                    fixture.counter += 1
                    vid = f"v{fixture.counter}"
                    fixture.versions.setdefault((bucket, key), []).append((vid, body, content_type))
                if "/sealed/offload/" in key and fixture.on_put_sealed is not None:
                    fixture.on_put_sealed(key, vid)
                self._send(
                    200,
                    b"",
                    {"ETag": f'"{hashlib.md5(body).hexdigest()}"', "x-amz-version-id": vid},
                )

            def do_GET(self):
                bucket, key, query = self._split()
                caller = fixture._caller_key(self, query)
                version_id = (query.get("versionId") or [""])[0]
                if caller == fixture.reader_key:
                    if not version_id or "/sealed/offload/" not in key:
                        self._send(403, b"<Error><Code>AccessDenied</Code></Error>")
                        return
                elif caller != fixture.owner_key:
                    self._send(403, b"<Error><Code>AccessDenied</Code></Error>")
                    return
                with fixture.lock:
                    history = list(fixture.versions.get((bucket, key), []))
                if not history:
                    self._send(404, b"<Error><Code>NoSuchKey</Code></Error>")
                    return
                chosen = None
                if version_id:
                    for item in history:
                        if item[0] == version_id:
                            chosen = item
                            break
                else:
                    chosen = history[-1]
                if chosen is None:
                    self._send(404, b"<Error><Code>NoSuchVersion</Code></Error>")
                    return
                vid, body, content_type = chosen
                self._send(
                    200,
                    body,
                    {"Content-Type": content_type, "x-amz-version-id": vid},
                )

            def do_DELETE(self):
                bucket, key, query = self._split()
                if fixture._caller_key(self, query) != fixture.owner_key:
                    self._send(403, b"<Error><Code>AccessDenied</Code></Error>")
                    return
                with fixture.lock:
                    fixture.versions.pop((bucket, key), None)
                self._send(204, b"")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=self.server.serve_forever, daemon=True).start()
        self.endpoint = f"http://127.0.0.1:{self.server.server_port}"
        return self.endpoint

    def close(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


def _pg_dsn_for_subprocesses() -> str:
    source = urlsplit(os.environ["DATABASE_URL"])
    name = connection.settings_dict["NAME"]
    assert connection.vendor == "postgresql"
    assert source.hostname in {"127.0.0.1", "::1"}
    return urlunsplit(source._replace(path=f"/{name}"))


@pytest.mark.django_db(transaction=True)
def test_local_multiprocess_sigkill_fault_boundaries_and_unambiguous_beat_recovery(
    tmp_path, caplog,
):
    """Exercise real Postgres + Valkey + Django HTTP + SIGKILLed Celery workers + Beat.

    Covers:
    - Boundary 6 & 7: Pre-attempt SIGKILL + Valkey restart -> postponed replay admission ->
      unambiguous Beat sweep_offload_dispatch recovery (proved via return count + new task_id
      + worker log) + replay same-key same-digest (reused=True) + same-key changed-digest (409).
    - Boundary 2: SIGKILL after provider_id persisted -> recovery worker + Beat observe exact
      persisted provider_id, publish immutable output, settle one debit, never resubmit.
    - Boundary 3: SIGKILL after immutable sealed object PUT before DB publication commit ->
      staging object mutated -> recovery Beat sweep_offload_publications publishes exact
      original immutable version without rerunning provider or double-charging.
    - Boundary 1: Uncertain POST ack (TCP shutdown) -> unknown state & liability preserved,
      never resubmitted on duplicate delivery.
    """
    if os.environ.get("THEOREM_TEST_OFFLOAD_LOCAL_PROCESS") != "1":
        pytest.skip("set THEOREM_TEST_OFFLOAD_LOCAL_PROCESS=1 with PostgreSQL + valkey-server")
    if connection.vendor != "postgresql":
        pytest.skip("PostgreSQL is required for multi-process recovery")
    valkey_bin = shutil.which("valkey-server")
    if not valkey_bin:
        pytest.skip("valkey-server binary is required for local multi-process recovery")

    repo = Path(__file__).resolve().parents[1]
    assert not (repo / ".env").exists(), "run without a local .env file"
    dsn = _pg_dsn_for_subprocesses()
    caplog.set_level(logging.WARNING, logger="httpx")

    tenant = Tenant.objects.create(slug=f"rc14-proc-{uuid4().hex[:8]}", display_name="RC14 Process")
    auth = {"Authorization": f"Bearer {mint_api_key(tenant, scopes=['offload:*']).plaintext}"}
    provider_token = secrets.token_hex(24)
    owner_key = "rc14-owner"
    reader_key = "rc14-reader"
    bucket = f"rc14-bucket-{uuid4().hex[:8]}"

    op_beat = f"rc14-beat-{uuid4().hex}"
    op_persisted = f"rc14-persisted-{uuid4().hex}"
    op_sealed = f"rc14-sealed-{uuid4().hex}"
    op_unknown = f"rc14-unknown-{uuid4().hex}"

    result_bytes = {
        op_beat: gzip.compress(b"beat recovered output"),
        op_persisted: gzip.compress(b"persisted provider id output"),
        op_sealed: gzip.compress(b"immutable sealed before commit output"),
    }
    provider_ids = {
        op_beat: "rp-proc-beat",
        op_persisted: "rp-proc-persisted",
        op_sealed: "rp-proc-sealed",
    }
    provider_id_to_op = {v: k for k, v in provider_ids.items()}

    lock = Lock()
    received_posts: list[str] = []
    status_polls: list[str] = []
    staged_keys: dict[str, str] = {}

    persisted_worker_polling = Event()
    release_persisted_poll = Event()
    persisted_first_poll_blocked = False

    sealed_object_created = Event()
    release_sealed_put = Event()
    sealed_versions_seen: list[tuple[str, str]] = []

    with ExitStack() as resources:
        http = resources.enter_context(httpx.Client(trust_env=False, timeout=5))

        s3 = LoopbackVersionedS3Fixture(owner_key=owner_key, reader_key=reader_key)
        s3_endpoint = s3.start()
        resources.callback(s3.close)

        def on_put_sealed(key: str, version_id: str) -> None:
            if sha256_digest(result_bytes[op_sealed]).removeprefix("sha256:") in key:
                sealed_versions_seen.append((key, version_id))
                sealed_object_created.set()
                release_sealed_put.wait(timeout=15)

        s3.on_put_sealed = on_put_sealed

        class LoopbackRunpodFixture(BaseHTTPRequestHandler):
            def log_message(self, *_):
                return

            def reply(self, data: dict):
                raw = json.dumps(data).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                assert self.path == "/local-scientific/run"
                assert self.headers["Authorization"] == f"Bearer {provider_token}"
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
                op_id = payload["operation_id"]
                with lock:
                    received_posts.append(op_id)
                    staged_keys[op_id] = payload["output"]["artifact_key"]
                if op_id == op_unknown:
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                output = payload["output"]
                put_resp = http.put(
                    output["write_url"],
                    content=result_bytes[op_id],
                    headers={"Content-Type": output["content_type"]},
                )
                assert put_resp.status_code == 200
                self.reply({"id": provider_ids[op_id], "status": "IN_QUEUE"})

            def do_GET(self):
                nonlocal persisted_first_poll_blocked
                assert self.path.startswith("/local-scientific/status/")
                remote_id = self.path.removeprefix("/local-scientific/status/")
                op_id = provider_id_to_op[remote_id]
                with lock:
                    status_polls.append(remote_id)
                    should_block = op_id == op_persisted and not persisted_first_poll_blocked
                    if should_block:
                        persisted_first_poll_blocked = True
                if should_block:
                    persisted_worker_polling.set()
                    release_persisted_poll.wait(timeout=15)
                payload_bytes = result_bytes[op_id]
                self.reply({
                    "id": remote_id,
                    "status": "COMPLETED",
                    "executionTime": 2_500,
                    "output": {
                        "output": {
                            "payload_digest": sha256_digest(payload_bytes),
                            "bytes": len(payload_bytes),
                        }
                    },
                })

        provider = resources.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), LoopbackRunpodFixture))
        Thread(target=provider.serve_forever, daemon=True).start()
        resources.callback(provider.shutdown)
        provider_url = f"http://127.0.0.1:{provider.server_port}"

        broker_port = _loopback_port()
        broker_secret = secrets.token_hex(24)

        def start_valkey(label: str):
            with (tmp_path / f"{label}.log").open("wb") as log:
                proc = subprocess.Popen(
                    [
                        valkey_bin, "--bind", "127.0.0.1", "--port", str(broker_port),
                        "--save", "", "--appendonly", "no", "--requirepass", broker_secret,
                    ],
                    stdout=log, stderr=subprocess.STDOUT,
                )
            resources.callback(_stop_proc, proc)
            return proc

        valkey_proc = start_valkey("valkey-1")
        broker_url = f"redis://:{broker_secret}@127.0.0.1:{broker_port}/0"
        broker = resources.enter_context(redis.Redis.from_url(broker_url))
        _until("Valkey startup", broker.ping)

        web_address = f"127.0.0.1:{_loopback_port()}"
        api = f"http://{web_address}/internal/offload"
        process_env = {
            "PATH": os.environ["PATH"], "LC_ALL": "C.UTF-8", "PYTHONUNBUFFERED": "1",
            "DJANGO_SETTINGS_MODULE": "theorem_control.settings", "SECRET_KEY": secrets.token_hex(24),
            "DEBUG": "true", "ALLOWED_HOSTS": "127.0.0.1", "DATABASE_URL": dsn,
            "VALKEY_URL": broker_url, "FRONT_VALKEY_URL": "", "CELERY_TASK_ALWAYS_EAGER": "false",
            "AWS_EC2_METADATA_DISABLED": "true", "OFFLOAD_EXECUTION_MODE": "runpod",
            "RUNPOD_API_BASE": provider_url, "RUNPOD_PODS_API_BASE": provider_url,
            "RUNPOD_API_KEY": provider_token, "RUNPOD_SCIENTIFIC_ENDPOINT_ID": "local-scientific",
            "RUNPOD_SCIENTIFIC_IMAGE_DIGEST": "local-rc14-image", "RUNPOD_REQUEST_TIMEOUT_SECONDS": "3",
            "RUNPOD_SCIENTIFIC_PRICE_PER_SECOND_USD": PRICE, "RUNPOD_POLL_INTERVAL_SECONDS": "0.1",
            "THEOREM_API_BASE": "", "THEOREM_MACHINE_KEY": "", "ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS": "true",
            "ARTIFACT_PRESIGN_SECONDS": "1800",
            "ARTIFACT_S3_ENDPOINT_URL": s3_endpoint, "ARTIFACT_S3_BUCKET": bucket,
            "ARTIFACT_S3_REGION": "us-east-1",
            "ARTIFACT_S3_ACCESS_KEY_ID": owner_key, "ARTIFACT_S3_SECRET_ACCESS_KEY": "owner-secret",
            "ARTIFACT_DOWNLOAD_S3_ACCESS_KEY_ID": reader_key,
            "ARTIFACT_DOWNLOAD_S3_SECRET_ACCESS_KEY": "reader-secret",
        }

        def spawn(label: str, *command: str):
            with (tmp_path / f"{label}.log").open("wb") as log:
                proc = subprocess.Popen(
                    [sys.executable, *command], cwd=repo, env=process_env,
                    stdout=log, stderr=subprocess.STDOUT,
                )
            resources.callback(_stop_proc, proc)
            return proc

        def spawn_worker(label: str):
            proc = spawn(
                label, "-m", "celery", "-A", "theorem_control", "worker",
                "-l", "INFO", "--pool=solo", "-Q", "celery", "-n", f"{label}-{tenant.id}@localhost",
            )
            _until(
                f"Celery worker {label}",
                lambda: " ready." in (tmp_path / f"{label}.log").read_text(),
                seconds=30,
            )
            return proc

        def get_job(job_id: str) -> dict:
            resp = http.get(f"{api}/{job_id}", headers=auth)
            assert resp.status_code == 200, resp.text
            return resp.json()

        def admit(body: dict):
            return http.post(f"{api}/invoke", headers=auth, json=body)

        def debit_micros() -> int:
            close_old_connections()
            usage = Usage.objects.filter(tenant=tenant).first()
            return usage.counters["credit_usd_micros"] if usage else 0

        spawn("web", "manage.py", "runserver", web_address, "--noreload")
        _until("Django HTTP readiness", lambda: http.get(f"{api}/{uuid4()}", headers=auth).status_code == 404)

        upload_resp = http.post(
            f"{api}/content-upload",
            headers=auth,
            json={"content_type": GZIP_CONTENT_TYPE, "payload_digest": BUNDLE_DIGEST, "bytes": len(BUNDLE)},
        )
        assert upload_resp.status_code == 200, upload_resp.text
        upload = upload_resp.json()
        assert http.put(upload["upload_url"], content=BUNDLE, headers=upload["required_headers"]).status_code == 200

        base_request = {
            "operation": scientific.OPERATION,
            "operation_id": op_beat,
            "input": {"artifact_key": upload["artifact_key"], "payload_digest": BUNDLE_DIGEST},
            "params": {
                "python": "3.13",
                "lock_digest": LOCK_DIGEST,
                "resources": {"placement": "serverless", "timeout_seconds": 30},
                "budget": {"max_usd": 1.0},
            },
        }

        # --- 1) Pre-attempt SIGKILL + Valkey restart + UNAMBIGUOUS Beat recovery + Boundary 7
        admitted = admit(base_request)
        assert admitted.status_code == 200
        beat_job_id = admitted.json()["job_id"]
        with psycopg.connect(dsn) as blocker, psycopg.connect(dsn, autocommit=True) as monitor:
            blocker.execute("LOCK TABLE control_scientific_pod_attempt IN ACCESS EXCLUSIVE MODE")
            w1 = spawn_worker("worker-pre-attempt")
            _until(
                "worker-pre-attempt blocked before attempt insert",
                lambda: monitor.execute(
                    "SELECT pid FROM pg_stat_activity WHERE datname = current_database()"
                    " AND wait_event_type = 'Lock' AND query LIKE '%control_scientific_pod_attempt%'"
                ).fetchone(),
            )
            _stop_proc(w1, signal.SIGKILL)
            assert w1.returncode == -signal.SIGKILL

        initial_task_id = Job.objects.get(pk=beat_job_id).celery_task_id
        assert not ScientificAttempt.objects.filter(job_id=beat_job_id).exists()
        assert received_posts == [] and debit_micros() == 0

        # Restart Valkey (loses queued message); DO NOT call replay admit() before Beat!
        old_run_id = broker.info("server")["run_id"]
        _stop_proc(valkey_proc)
        valkey_proc = start_valkey("valkey-2")
        _until("Valkey restart", broker.ping)
        assert broker.info("server")["run_id"] != old_run_id

        # Advance dispatch_after so Beat's very first tick recovers immediately (no 60s wait).
        Job.objects.filter(pk=beat_job_id).update(dispatch_after=timezone.now() - timedelta(seconds=1))
        recovery_worker = spawn_worker("recovery-worker")
        beat_proc = spawn(
            "beat", "-m", "celery", "-A", "theorem_control", "beat", "-l", "INFO",
            "--schedule", str(tmp_path / "beat-schedule"), "--pidfile", str(tmp_path / "beat.pid"),
        )
        _until("Beat recovery of beat_job_id", lambda: get_job(beat_job_id)["status"] == "succeeded", seconds=60)

        recovered_job = Job.objects.get(pk=beat_job_id)
        worker_log = (tmp_path / "recovery-worker.log").read_text()
        assert recovered_job.celery_task_id != initial_task_id
        assert f"sweep_offload_dispatch recovered job={beat_job_id}" in worker_log
        assert "Task apps.orchestration.tasks.sweep_offload_dispatch[" in worker_log
        assert "] succeeded in " in worker_log and ": 1\n" in worker_log
        assert f"Task apps.orchestration.tasks.dispatch_admitted_offload[{recovered_job.celery_task_id}] succeeded" in worker_log
        assert http.get(get_job(beat_job_id)["output"]["download_url"]).content == result_bytes[op_beat]
        assert debit_micros() == 1_000

        # Postponed replay: same key + same digest -> 200 reused=True; changed digest -> 409.
        replay_ok = admit(base_request)
        assert replay_ok.status_code == 200
        assert replay_ok.json() == {
            "job_id": beat_job_id,
            "operation_id": op_beat,
            "status": "succeeded",
            "reused": True,
        }
        changed_req = {**base_request, "params": {**base_request["params"], "budget": {"max_usd": 2.0}}}
        assert admit(changed_req).status_code == 409
        assert received_posts == [op_beat]

        # --- 2) Boundary 2: SIGKILL after provider_id persisted -> Beat recovers exact provider_id
        # Pause Beat/recovery-worker cleanly while we isolate the crash worker.
        _stop_proc(recovery_worker)
        crash_worker_2 = spawn_worker("worker-persisted-id")
        persisted_resp = admit({**base_request, "operation_id": op_persisted})
        assert persisted_resp.status_code == 200
        persisted_job_id = persisted_resp.json()["job_id"]
        assert persisted_worker_polling.wait(timeout=20)
        # Verify provider_id is durably persisted on independent connection before SIGKILL!
        with psycopg.connect(dsn) as check_db:
            row = check_db.execute(
                "SELECT j.status, a.provider_id, a.closed_at FROM control_job j "
                "JOIN control_scientific_pod_attempt a ON a.job_id = j.id WHERE j.id = %s",
                (persisted_job_id,),
            ).fetchone()
        assert row == ("running", provider_ids[op_persisted], None)
        _stop_proc(crash_worker_2, signal.SIGKILL)
        assert crash_worker_2.returncode == -signal.SIGKILL
        release_persisted_poll.set()

        # Make reconcile_after due and restart recovery-worker so Beat runs sweep_scientific_serverless.
        ScientificAttempt.objects.filter(job_id=persisted_job_id).update(
            reconcile_after=timezone.now() - timedelta(seconds=1)
        )
        recovery_worker_2 = spawn_worker("recovery-worker-2")
        _until(
            "Beat recovery after provider_id persisted",
            lambda: get_job(persisted_job_id)["status"] == "succeeded",
            seconds=60,
        )
        persisted_state = get_job(persisted_job_id)
        assert persisted_state["provider_disposition"] == "metered"
        assert persisted_state["cost_usd"] == pytest.approx(0.001)
        assert http.get(persisted_state["output"]["download_url"]).content == result_bytes[op_persisted]
        assert received_posts.count(op_persisted) == 1
        assert debit_micros() == 2_000

        # --- 3) Boundary 3: SIGKILL after immutable sealed object PUT before DB commit
        _stop_proc(recovery_worker_2)
        crash_worker_3 = spawn_worker("worker-sealed-put")
        sealed_resp = admit({**base_request, "operation_id": op_sealed})
        assert sealed_resp.status_code == 200
        sealed_job_id = sealed_resp.json()["job_id"]
        assert sealed_object_created.wait(timeout=20)
        assert len(sealed_versions_seen) == 1
        sealed_key, expected_version = sealed_versions_seen[0]
        # Verify Job is still RUNNING with no accepted version_id while sealed object exists.
        with psycopg.connect(dsn) as check_db:
            row = check_db.execute(
                "SELECT status, output_artifact_version_id, cost_usd FROM control_job WHERE id = %s",
                (sealed_job_id,),
            ).fetchone()
        assert row == ("running", "", Decimal("0.001000"))
        _stop_proc(crash_worker_3, signal.SIGKILL)
        assert crash_worker_3.returncode == -signal.SIGKILL
        release_sealed_put.set()

        # Corrupt the staging object so only the already-created immutable sealed object has original bytes.
        with s3.lock:
            s3.versions[(bucket, staged_keys[op_sealed])].append(
                ("v-corrupt", gzip.compress(b"corrupted staging"), GZIP_CONTENT_TYPE)
            )
        Job.objects.filter(pk=sealed_job_id).update(
            output_publication_after=timezone.now() - timedelta(seconds=1)
        )
        recovery_worker_3 = spawn_worker("recovery-worker-3")
        _until(
            "Beat publication recovery of exact original immutable version",
            lambda: get_job(sealed_job_id)["status"] == "succeeded",
            seconds=60,
        )
        sealed_job = Job.objects.get(pk=sealed_job_id)
        assert sealed_job.output_artifact_key == sealed_key
        assert sealed_job.output_artifact_version_id == expected_version
        assert http.get(get_job(sealed_job_id)["output"]["download_url"]).content == result_bytes[op_sealed]
        assert received_posts.count(op_sealed) == 1
        assert debit_micros() == 3_000

        # --- 4) Boundary 1: Uncertain POST ack (TCP drop) -> unknown state & liability preserved
        unknown_resp = admit({**base_request, "operation_id": op_unknown})
        assert unknown_resp.status_code == 200
        unknown_job_id = unknown_resp.json()["job_id"]
        _until(
            "unknown submit classification",
            lambda: get_job(unknown_job_id)["error_code"] == "serverless_submit_outcome_unknown",
            seconds=30,
        )
        unknown_state = get_job(unknown_job_id)
        assert unknown_state["provider_disposition"] == "submission_unknown"
        assert unknown_state["provider_cost_pending"] is True
        assert scientific.reserved_usd(tenant.id) == Decimal("0.012000")
        assert received_posts.count(op_unknown) == 1
        assert debit_micros() == 3_000

        _stop_proc(beat_proc)
        _stop_proc(recovery_worker_3)
        close_old_connections()
