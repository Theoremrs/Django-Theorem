"""GPU-01 Django owner-boundary tests (Job, ScientificAttempt, Budget, cancel_job_task).

Exercises the real Django ORM models (Tenant, Job, ScientificAttempt,
ScientificBudgetGate, UsageRecord), scientific.py budget/Pod contracts,
tasks.cancel_job_task, and gpu_owner.py with mocked RunPod HTTP transports.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import MagicMock

import httpx
import pytest
from django.test import override_settings
from django.utils import timezone as dj_timezone

from apps.billing.credit import credit_allowance
from apps.billing.models import Plan, Subscription
from apps.orchestration import scientific
from apps.orchestration.artifacts import ArtifactValidationError
from apps.orchestration.gpu_jobs import (
    AdmissionDeniedError,
    ApprovalGrant,
    BoundedGpuJobAdapter,
    BoundedGpuJobSpec,
    CostEnvelope,
    GpuApiCapability,
    GpuRequirement,
    InputSourceRevision,
    JobDeadline,
    JobIdentity,
    PermissionEnvelope,
    PinnedImageDigest,
    ServerlessScalingEnvelope,
    WorkloadLane,
    verify_receipt_hash,
)
from apps.orchestration.gpu_owner import (
    BOUNDED_GPU_OPERATION,
    BoundedJobConflictError,
    admit_bounded_gpu_job,
    cancel_bounded_gpu_job,
    read_bounded_gpu_job,
    reconcile_bounded_gpu_job,
    run_bounded_gpu_job,
)
from apps.orchestration.models import Job, ScientificAttempt
from apps.orchestration.runpod import RunpodServerlessClient
from apps.orchestration.tasks import cancel_job_task
from apps.tenancy.models import Tenant
from theorem_control.rl.runpod import RunpodPodClient

NOW = datetime(2026, 12, 10, 8, 0, 0, tzinfo=timezone.utc)
VALID_SHA = "sha256:" + "a" * 64
VALID_IMAGE = "ghcr.io/theorem/gpu-worker@sha256:" + "b" * 64


def _tenant_with_credit(slug: str, credit_usd: float = 20.0) -> Tenant:
    tenant = Tenant.objects.create(slug=slug)
    plan = Plan.objects.create(
        code=f"plan-{slug}",
        display_name=f"Plan {slug}",
        limits={"credit_usd": credit_usd},
    )
    Subscription.objects.create(tenant=tenant, plan=plan, status=Subscription.Status.ACTIVE)
    return tenant


def _make_approval(max_cost_usd: Decimal = Decimal("4.00")) -> ApprovalGrant:
    return ApprovalGrant(
        approval_id="apr-owner-test",
        approved_by="travis",
        approved_at=NOW - timedelta(minutes=1),
        expires_at=NOW + timedelta(hours=2),
        max_cost_usd=max_cost_usd,
        allowed_lanes=frozenset({WorkloadLane.CUDA_BATCH_SERVERLESS, WorkloadLane.INTERACTIVE_GPU_POD}),
    )


def _pod_spec_for(
    tenant: Tenant,
    *,
    op_id: str = "op-gpu-pod-1",
    permission: PermissionEnvelope | None = None,
    max_usd: Decimal = Decimal("2.00"),
    quoted_hourly: Decimal = Decimal("0.72"),
    timeout_seconds: int = 300,
) -> BoundedGpuJobSpec:
    return BoundedGpuJobSpec(
        identity=JobIdentity(
            job_id=f"pending-{op_id}",
            operation_id=op_id,
            attempt_id=f"att-{op_id}",
            tenant_id=str(tenant.id),
            provider_name=f"theorem-gpu-{op_id}",
        ),
        input_source=InputSourceRevision(
            kind="artifact_bundle",
            uri=f"tenants/{tenant.id}/content/input.tar.gz",
            revision=VALID_SHA,
        ),
        image=PinnedImageDigest(reference=VALID_IMAGE),
        gpu=GpuRequirement(
            lane=WorkloadLane.INTERACTIVE_GPU_POD,
            required_apis=(GpuApiCapability.VULKAN, GpuApiCapability.WEBGPU),
            gpu_type_id="NVIDIA GeForce RTX 4090",
            min_cuda_version="12.4",
        ),
        deadline=JobDeadline.from_now(
            now=NOW,
            execution_timeout_seconds=timeout_seconds,
            startup_grace_seconds=600,
            transfer_grace_seconds=120,
        ),
        cost=CostEnvelope.for_pod(
            max_usd=max_usd,
            quoted_hourly_usd=quoted_hourly,
            total_window_seconds=timeout_seconds + 600 + 120,
        ),
        permission=permission
        if permission is not None
        else PermissionEnvelope(allow_paid_execution=True, approval=_make_approval()),
    )


def _serverless_spec_for(
    tenant: Tenant,
    *,
    op_id: str = "op-gpu-sls-1",
    max_usd: Decimal = Decimal("1.50"),
) -> BoundedGpuJobSpec:
    return BoundedGpuJobSpec(
        identity=JobIdentity(
            job_id=f"pending-{op_id}",
            operation_id=op_id,
            attempt_id=f"att-{op_id}",
            tenant_id=str(tenant.id),
            provider_name=f"theorem-gpu-{op_id}",
        ),
        input_source=InputSourceRevision(
            kind="artifact_bundle",
            uri=f"tenants/{tenant.id}/content/input.tar.gz",
            revision=VALID_SHA,
        ),
        image=PinnedImageDigest(reference=VALID_IMAGE),
        gpu=GpuRequirement(
            lane=WorkloadLane.CUDA_BATCH_SERVERLESS,
            required_apis=(GpuApiCapability.CUDA_RUNTIME,),
            gpu_pools=("ADA_24",),
            min_cuda_version="12.4",
            serverless_scaling=ServerlessScalingEnvelope(min_workers=0, max_workers_initial=1),
        ),
        deadline=JobDeadline.from_now(
            now=NOW,
            execution_timeout_seconds=120,
            startup_grace_seconds=300,
            transfer_grace_seconds=120,
        ),
        cost=CostEnvelope.for_serverless(
            max_usd=max_usd,
            quoted_per_second_usd=Decimal("0.001"),
            execution_timeout_seconds=120,
        ),
        permission=PermissionEnvelope(allow_paid_execution=True, approval=_make_approval()),
        endpoint_id="ep-cuda-batch",
    )


# ---------------------------------------------------------------------------
# Owner boundary: default deny, idempotency, spend caps, lifecycle, read-only
# ---------------------------------------------------------------------------


@pytest.mark.django_db
def test_owner_admit_default_deny_creates_no_job_or_attempt():
    tenant = _tenant_with_credit("gpu-deny")
    spec = _pod_spec_for(tenant, permission=PermissionEnvelope())

    with pytest.raises(AdmissionDeniedError) as exc_info:
        admit_bounded_gpu_job(tenant.id, spec, now=NOW)

    assert exc_info.value.code == "approval_required"
    assert Job.objects.filter(tenant=tenant).count() == 0
    assert ScientificAttempt.objects.count() == 0


@pytest.mark.django_db
@override_settings(RUNPOD_SCIENTIFIC_MAX_JOB_USD="5", RUNPOD_SCIENTIFIC_MONTHLY_USD="50")
def test_owner_admit_is_idempotent_rejects_conflict_and_enforces_shared_spend_cap():
    tenant = _tenant_with_credit("gpu-idem", credit_usd=10.0)
    spec = _pod_spec_for(tenant, op_id="op-idem-1")

    job1, reused1 = admit_bounded_gpu_job(tenant.id, spec, now=NOW)
    job2, reused2 = admit_bounded_gpu_job(tenant.id, spec, now=NOW)
    assert reused1 is False
    assert reused2 is True
    assert job1.id == job2.id
    assert job1.operation == BOUNDED_GPU_OPERATION
    assert scientific.reserved_usd(tenant.id) == spec.cost.estimated_max_usd

    # Same operation_id with different timeout/spec conflicts cleanly.
    different = _pod_spec_for(tenant, op_id="op-idem-1", timeout_seconds=600)
    with pytest.raises(BoundedJobConflictError):
        admit_bounded_gpu_job(tenant.id, different, now=NOW)

    # Monthly cap enforcement accounts for already-reserved bounded GPU jobs.
    with override_settings(RUNPOD_SCIENTIFIC_MONTHLY_USD="0.25"):
        over_month = _pod_spec_for(tenant, op_id="op-over-month")
        with pytest.raises(scientific.BudgetExceeded):
            admit_bounded_gpu_job(tenant.id, over_month, now=NOW)


@pytest.mark.django_db
@override_settings(RUNPOD_SCIENTIFIC_MAX_JOB_USD="5", RUNPOD_SCIENTIFIC_MONTHLY_USD="50")
def test_owner_run_pod_persists_attempt_settles_credit_once_and_read_view_makes_zero_provider_calls(monkeypatch):
    tenant = _tenant_with_credit("gpu-pod-run", credit_usd=10.0)
    spec = _pod_spec_for(tenant, op_id="op-pod-life")
    job, _ = admit_bounded_gpu_job(tenant.id, spec, now=NOW)

    creates = 0
    deleted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal creates
        if request.method == "POST" and request.url.path == "/v2/pods":
            creates += 1
            return httpx.Response(201, json={"id": "pod-owner-1", "status": "RUNNING"})
        if request.method == "GET" and request.url.path == "/v2/pods/pod-owner-1":
            return httpx.Response(200, json={"id": "pod-owner-1", "status": "EXITED", "cost": 0.72})
        if request.method == "DELETE" and request.url.path == "/v2/pods/pod-owner-1":
            deleted.append("pod-owner-1")
            return httpx.Response(204)
        return httpx.Response(404)

    ticks = iter([0.0, 36.0, 36.0])
    adapter = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", client=httpx.Client(transport=httpx.MockTransport(handler))),
        clock=lambda: next(ticks),
        utc_now=lambda: NOW,
        sleep_fn=lambda _s: None,
    )
    receipt = run_bounded_gpu_job(
        job.id,
        spec=spec,
        adapter=adapter,
        pod_outcome_loader=lambda _pid, _st: {
            "outputs": [
                {
                    "name": "scene",
                    "artifact_key": f"tenants/{tenant.id}/outputs/scene.png",
                    "payload_digest": VALID_SHA,
                    "byte_length": 1024,
                    "media_type": "image/png",
                }
            ],
            "qualification": {
                "nvidia_smi_gpu_name": "NVIDIA GeForce RTX 4090",
                "nvidia_driver_version": "570.12",
                "cuda_driver_version": "12.8",
                "cuda_runtime_ok": True,
                "cuda_runtime_version": "12.8",
                "vulkan_icd_paths": ["/usr/share/vulkan/icd.d/nvidia_icd.json"],
                "vulkan_device_name": "NVIDIA GeForce RTX 4090",
                "vulkan_is_hardware": True,
                "webgpu_adapter_name": "NVIDIA GeForce RTX 4090",
                "webgpu_backend": "vulkan",
                "webgpu_is_hardware": True,
                "driver_capabilities_env": ["graphics", "compute", "utility"],
            },
        },
    )

    # Replay after completion must NOT launch a second Pod.
    replay_receipt = run_bounded_gpu_job(job.id, spec=spec, adapter=adapter)
    assert creates == 1
    assert deleted == ["pod-owner-1"]
    assert replay_receipt.receipt_hash == receipt.receipt_hash
    assert verify_receipt_hash(receipt) is True

    job.refresh_from_db()
    attempt = ScientificAttempt.objects.get(job=job)
    assert job.status == Job.Status.SUCCEEDED
    assert job.cost_usd == Decimal("0.007200")
    assert attempt.provider_id == "pod-owner-1"
    assert attempt.closed_at is not None
    assert attempt.terminated_at is not None
    assert attempt.disposition == ScientificAttempt.Disposition.METERED
    allowance = credit_allowance(tenant.id, dj_timezone.now().date())
    assert allowance.used_usd == Decimal("0.007200")

    # Viewing result MUST NOT construct or invoke any provider client.
    monkeypatch.setattr(
        "theorem_control.rl.runpod.RunpodPodClient.__init__",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("view must never touch RunpodPodClient")),
    )
    monkeypatch.setattr(
        "apps.orchestration.runpod.RunpodServerlessClient.__init__",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("view must never touch RunpodServerlessClient")),
    )
    viewed = read_bounded_gpu_job(tenant.id, job.id)
    assert viewed["state"] == "succeeded"
    assert viewed["release"]["state"] == "released_confirmed"
    assert viewed["receipt_hash_valid"] is True
    assert viewed["outputs"][0]["artifact_key"] == f"tenants/{tenant.id}/outputs/scene.png"


@pytest.mark.django_db
@override_settings(RUNPOD_SCIENTIFIC_MAX_JOB_USD="5", RUNPOD_SCIENTIFIC_MONTHLY_USD="50")
def test_owner_lost_create_403_missing_pods_read_holds_attempt_open_then_reconcile_releases():
    tenant = _tenant_with_credit("gpu-403-rec", credit_usd=10.0)
    spec = _pod_spec_for(tenant, op_id="op-403-rec")
    job, _ = admit_bounded_gpu_job(tenant.id, spec, now=NOW)

    # First run: lost create, then GET /v2/pods returns 403 missing pods:read.
    def lost_then_403(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            raise httpx.ReadTimeout("dropped", request=request)
        if request.method == "GET" and request.url.path == "/v2/pods":
            return httpx.Response(403, json={"title": "Forbidden", "status": 403, "detail": "missing pods:read"})
        return httpx.Response(404)

    adapter_403 = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", client=httpx.Client(transport=httpx.MockTransport(lost_then_403))),
        utc_now=lambda: NOW,
    )
    receipt = run_bounded_gpu_job(job.id, spec=spec, adapter=adapter_403)
    assert receipt.state == "unknown_outcome"
    assert receipt.error_code == "reconciliation_unauthorized"
    assert receipt.missing_scope == "pods:read"
    assert receipt.release.is_released is False

    # Liability MUST remain open on ScientificAttempt and in reserved_usd!
    attempt = ScientificAttempt.objects.get(job=job)
    assert attempt.closed_at is None
    assert attempt.terminated_at is None
    assert scientific.reserved_usd(tenant.id) == spec.cost.estimated_max_usd

    # Later, with a pods:read+pods:write credential, reconcile finds and terminates the orphaned Pod.
    def recover_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v2/pods":
            return httpx.Response(
                200,
                json={
                    "pods": [{"id": "pod-found-99", "name": attempt.provider_name, "cost": 0.72}],
                    "pagination": {"hasNextPage": False, "nextCursor": None},
                },
            )
        if request.method == "DELETE" and request.url.path == "/v2/pods/pod-found-99":
            return httpx.Response(204)
        return httpx.Response(404)

    adapter_ok = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", client=httpx.Client(transport=httpx.MockTransport(recover_handler))),
        utc_now=lambda: NOW + timedelta(minutes=2),
    )
    reconciled = reconcile_bounded_gpu_job(job.id, spec=spec, adapter=adapter_ok)
    assert reconciled.provider_id == "pod-found-99"
    assert reconciled.release.state == "released_confirmed"
    attempt.refresh_from_db()
    assert attempt.provider_id == "pod-found-99"
    assert attempt.terminated_at is not None


@pytest.mark.django_db
@override_settings(RUNPOD_SCIENTIFIC_MAX_JOB_USD="5", RUNPOD_SCIENTIFIC_MONTHLY_USD="50")
def test_owner_pre_dispatch_cancel_makes_zero_http_and_releases_reservation():
    tenant = _tenant_with_credit("gpu-cancel-pre", credit_usd=10.0)
    spec = _serverless_spec_for(tenant, op_id="op-cancel-pre")
    job, _ = admit_bounded_gpu_job(tenant.id, spec, now=NOW)
    assert scientific.reserved_usd(tenant.id) == spec.cost.estimated_max_usd

    adapter = BoundedGpuJobAdapter(
        serverless_client=RunpodServerlessClient(
            api_key="k",
            endpoint_id="ep-cuda-batch",
            client=httpx.Client(
                transport=httpx.MockTransport(
                    lambda _r: (_ for _ in ()).throw(AssertionError("pre-dispatch cancel must not call RunPod"))
                )
            ),
        ),
        utc_now=lambda: NOW,
    )
    receipt = cancel_bounded_gpu_job(tenant.id, job.id, spec=spec, adapter=adapter)
    assert receipt.state == "canceled"
    assert receipt.release.state == "not_allocated"
    job.refresh_from_db()
    assert job.status == Job.Status.CANCELED
    assert scientific.reserved_usd(tenant.id) == Decimal("0")


# ---------------------------------------------------------------------------
# Existing owners seam: scientific.py + tasks.cancel_job_task Pod termination
# ---------------------------------------------------------------------------


def test_scientific_parse_params_explicitly_refuses_apple_metal_on_runpod():
    for metal_gpu in ("mps", "metal", "apple_metal"):
        with pytest.raises(ArtifactValidationError, match="Apple Metal.*Mac"):
            scientific.parse_params(
                {
                    "python": "3.13",
                    "lock_digest": VALID_SHA,
                    "resources": {"gpu": metal_gpu, "timeout_seconds": 60},
                }
            )


@pytest.mark.django_db
@override_settings(
    OFFLOAD_EXECUTION_MODE="runpod",
    RUNPOD_SCIENTIFIC_IMAGE_DIGEST=VALID_IMAGE,
    RUNPOD_SCIENTIFIC_POD_PRICE_PER_HOUR_USD="0.72",
    RUNPOD_SCIENTIFIC_POD_GPU_TYPE="NVIDIA GeForce RTX 4090",
    RUNPOD_SCIENTIFIC_POD_CLOUD_TYPE="SECURE",
    RUNPOD_SCIENTIFIC_POD_DISK_GB=40,
)
def test_scientific_pod_request_includes_v2_stop_at_and_never_restart_policy():
    tenant = _tenant_with_credit("sci-pod-req")
    job = Job.objects.create(
        tenant=tenant,
        operation=scientific.OPERATION,
        operation_id="op-sci-v2-1",
        input_payload_digest=VALID_SHA,
        kwargs_json={
            "input_artifact_key": f"tenants/{tenant.id}/content/input.tar.gz",
            "params": {"resources": {"timeout_seconds": 300, "placement": "pod"}},
        },
    )
    store = MagicMock()
    store.max_bytes = 64 * 1024 * 1024
    store.validate_key.side_effect = lambda _t, k: k
    store.presign_get.return_value = "https://storage.example/in"
    store.presign_put_content.return_value = "https://storage.example/out"

    payload = scientific.pod_request(
        job,
        store=store,
        output_artifact_key=f"tenants/{tenant.id}/outputs/op-sci-v2-1.tar.gz",
        result_artifact_key=f"tenants/{tenant.id}/outputs/op-sci-v2-1.result.json",
        name="theorem-sci-v2-1",
    )
    assert payload["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
    assert isinstance(payload["stopAt"], str) and payload["stopAt"].endswith("Z")
    parsed_stop = datetime.fromisoformat(payload["stopAt"].replace("Z", "+00:00"))
    assert parsed_stop > dj_timezone.now()


@pytest.mark.django_db
@override_settings(OFFLOAD_EXECUTION_MODE="runpod", RUNPOD_API_KEY="test-key")
def test_cancel_job_task_terminates_active_scientific_pod_attempt(monkeypatch):
    tenant = _tenant_with_credit("sci-pod-cancel")
    job = Job.objects.create(
        tenant=tenant,
        operation=scientific.OPERATION,
        operation_id="op-sci-cancel-pod",
        status=Job.Status.RUNNING,
        input_payload_digest=VALID_SHA,
        kwargs_json={"runpod": {"placement": "pod", "pod_id": "pod-active-7"}},
    )
    attempt = ScientificAttempt.objects.create(
        job=job,
        placement=ScientificAttempt.Placement.POD,
        provider_id="pod-active-7",
        quoted_hourly_usd=Decimal("0.72"),
        started_at=dj_timezone.now() - timedelta(seconds=30),
        reconcile_after=dj_timezone.now() + timedelta(hours=1),
    )

    terminated: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE" and request.url.path == "/v2/pods/pod-active-7":
            terminated.append("pod-active-7")
            return httpx.Response(204)
        return httpx.Response(404)

    monkeypatch.setattr(
        "apps.orchestration.tasks._pod_client",
        lambda: RunpodPodClient(api_key="test-key", client=httpx.Client(transport=httpx.MockTransport(handler))),
    )

    result = cancel_job_task(str(job.id))
    assert result["status"] == "canceled"
    assert terminated == ["pod-active-7"]
    attempt.refresh_from_db()
    assert attempt.terminated_at is not None
    job.refresh_from_db()
    assert job.status == Job.Status.CANCELED


@pytest.mark.django_db
@override_settings(RUNPOD_SCIENTIFIC_MAX_JOB_USD="5", RUNPOD_SCIENTIFIC_MONTHLY_USD="50")
def test_owner_cancel_active_serverless_attempt_calls_provider_cancel_and_never_clobbers_succeeded():
    tenant = _tenant_with_credit("gpu-cancel-sls", credit_usd=10.0)
    spec = _serverless_spec_for(tenant, op_id="op-cancel-sls-live")
    job, _ = admit_bounded_gpu_job(tenant.id, spec, now=NOW)
    Job.objects.filter(pk=job.pk).update(status=Job.Status.RUNNING)
    attempt = ScientificAttempt.objects.create(
        job=job,
        placement=ScientificAttempt.Placement.SERVERLESS,
        endpoint_id="ep-cuda-batch",
        provider_id="sls-live-88",
        quoted_hourly_usd=Decimal("0"),
        quoted_per_second_usd="0.001",
        started_at=dj_timezone.now(),
        reconcile_after=dj_timezone.now() + timedelta(minutes=5),
        provider_deadline=dj_timezone.now() + timedelta(minutes=10),
    )

    cancel_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v2/ep-cuda-batch/cancel/sls-live-88":
            cancel_calls.append("sls-live-88")
            return httpx.Response(200, json={"id": "sls-live-88", "status": "CANCELLED", "executionTime": 1500})
        return httpx.Response(404)

    adapter = BoundedGpuJobAdapter(
        serverless_client=RunpodServerlessClient(
            api_key="k",
            endpoint_id="ep-cuda-batch",
            client=httpx.Client(transport=httpx.MockTransport(handler)),
        ),
        utc_now=lambda: NOW,
    )
    receipt = cancel_bounded_gpu_job(tenant.id, job.id, spec=spec, adapter=adapter)
    assert cancel_calls == ["sls-live-88"]
    assert receipt.state == "canceled"
    assert receipt.release.state == "released_confirmed"
    assert receipt.release.verification_method == "serverless_cancel_confirmed"
    attempt.refresh_from_db()
    assert attempt.closed_at is not None

    # Already-SUCCEEDED job without stored receipt must NEVER be clobbered to CANCELED.
    done_spec = _serverless_spec_for(tenant, op_id="op-already-done")
    done_job, _ = admit_bounded_gpu_job(tenant.id, done_spec, now=NOW)
    Job.objects.filter(pk=done_job.pk).update(status=Job.Status.SUCCEEDED)
    cancel_bounded_gpu_job(tenant.id, done_job.id, spec=done_spec, adapter=adapter)
    done_job.refresh_from_db()
    assert done_job.status == Job.Status.SUCCEEDED
