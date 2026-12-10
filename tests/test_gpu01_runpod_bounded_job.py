"""GPU-01: RunPod REST v2 transport, bounded GPU job contract, and lifecycle tests.

All tests are CPU-only with mocked HTTP transports (zero live RunPod calls,
zero paid allocations, zero secret reads).
"""

from __future__ import annotations

import json

import httpx
import pytest

from apps.orchestration.runpod import (
    RunpodApiError,
    RunpodConfigurationError,
    RunpodServerlessClient,
)
from theorem_control.rl.runpod import (
    RunpodPodApiError,
    RunpodPodClient,
    RunpodPodConfigurationError,
)


# ---------------------------------------------------------------------------
# Unit 1: RunPod REST v2 client transport guarantees
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "retired_url",
    [
        "https://rest.runpod.io/v1",
        "https://rest.runpod.io/v1/",
        "https://api.runpod.io/v1",
    ],
)
def test_pod_client_rejects_retired_v1_base_url(retired_url: str):
    with pytest.raises(RunpodPodConfigurationError, match="v1 is retired"):
        RunpodPodClient(api_key="test-key", base_url=retired_url)


@pytest.mark.parametrize(
    "retired_url",
    [
        "https://rest.runpod.io/v1",
        "https://api.runpod.ai/v1",
    ],
)
def test_serverless_client_rejects_retired_v1_base_url(retired_url: str):
    with pytest.raises(RunpodConfigurationError, match="v1 is retired"):
        RunpodServerlessClient(
            api_key="test-key",
            endpoint_id="ep-1",
            base_url=retired_url,
        )


def test_pod_client_parses_v2_403_missing_scope_without_retrying():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.method == "GET"
        assert request.url.path == "/v2/pods"
        return httpx.Response(
            403,
            json={
                "title": "Forbidden",
                "status": 403,
                "code": "insufficient_scope",
                "detail": "API key is missing required scope: pods:read",
            },
        )

    client = RunpodPodClient(
        api_key="test-key",
        max_retries=3,
        sleep_fn=lambda _s: None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(RunpodPodApiError) as exc_info:
        client.find_owned_pod("bounded-job-1")

    err = exc_info.value
    assert calls == 1
    assert err.status_code == 403
    assert err.error_code == "insufficient_scope"
    assert err.missing_scope == "pods:read"
    assert err.is_auth_refusal is True
    assert err.is_transient is False
    assert err.is_pre_allocation_refusal is True


def test_pod_client_retries_transient_idempotent_reads_and_deletes_but_never_create():
    get_attempts = 0
    delete_attempts = 0
    create_attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal get_attempts, delete_attempts, create_attempts
        if request.method == "POST" and request.url.path == "/v2/pods":
            create_attempts += 1
            raise httpx.ReadTimeout("lost create reply", request=request)
        if request.method == "GET" and request.url.path == "/v2/pods/pod-1":
            get_attempts += 1
            if get_attempts < 3:
                return httpx.Response(503, json={"title": "Unavailable", "status": 503, "detail": "try again"})
            return httpx.Response(200, json={"id": "pod-1", "status": "RUNNING", "cost": 0.5})
        if request.method == "DELETE" and request.url.path == "/v2/pods/pod-1":
            delete_attempts += 1
            if delete_attempts == 1:
                return httpx.Response(429, json={"title": "Too Many Requests", "status": 429, "detail": "slow down"})
            return httpx.Response(204)
        return httpx.Response(404, json={"title": "Not Found", "status": 404, "detail": "not found"})

    client = RunpodPodClient(
        api_key="test-key",
        max_retries=2,
        sleep_fn=sleeps.append,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    # Non-idempotent POST /v2/pods MUST NEVER retry automatically on lost response.
    with pytest.raises(RunpodPodApiError) as create_err:
        client.create({"name": "job-pod-1", "image": "ghcr.io/theorem/w@sha256:" + "a" * 64})
    assert create_attempts == 1
    assert create_err.value.is_transient is True

    # Idempotent GET retries up to max_retries and succeeds.
    pod = client.get("pod-1")
    assert pod["status"] == "RUNNING"
    assert get_attempts == 3

    # Idempotent DELETE retries on 429 and observes 204 release.
    release = client.terminate_and_observe("pod-1", verify_get=False)
    assert delete_attempts == 2
    assert release == {
        "pod_id": "pod-1",
        "released": True,
        "verification": "delete_204",
        "status": "TERMINATED",
    }
    assert len(sleeps) == 3


def test_pod_client_supports_v2_action_serverless_inspect_and_credential_free_log_refs():
    seen: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.method == "POST" and request.url.path == "/v2/pods/pod-9/action":
            return httpx.Response(200, json={"id": "pod-9", "status": "EXITED"})
        if request.method == "GET" and request.url.path == "/v2/serverless/ep-gpu":
            return httpx.Response(
                200,
                json={
                    "id": "ep-gpu",
                    "name": "cuda-batch",
                    "workers": {"min": 0, "max": 1, "idleTimeout": 5},
                    "gpu": {"pools": ["ADA_24"], "count": 1},
                },
            )
        if request.method == "DELETE" and request.url.path == "/v2/pods/pod-9":
            return httpx.Response(204)
        if request.method == "GET" and request.url.path == "/v2/pods/pod-9":
            return httpx.Response(404, json={"title": "Not Found", "status": 404, "detail": "pod not found"})
        return httpx.Response(404)

    client = RunpodPodClient(
        api_key="super-secret-token",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    stopped = client.stop("pod-9")
    assert stopped["status"] == "EXITED"
    endpoint = client.get_serverless_endpoint("ep-gpu")
    assert endpoint["workers"] == {"min": 0, "max": 1, "idleTimeout": 5}
    observed = client.terminate_and_observe("pod-9", verify_get=True)
    assert observed["released"] is True
    assert observed["verification"] == "get_404"

    pod_log_ref = client.logs_url("pod-9")
    worker_log_ref = client.serverless_worker_logs_url("ep-gpu", "wrk-1")
    assert pod_log_ref == "https://api.runpod.io/v2/pods/pod-9/logs"
    assert worker_log_ref == "https://api.runpod.io/v2/serverless/ep-gpu/workers/wrk-1/logs"
    assert "super-secret-token" not in pod_log_ref
    assert "super-secret-token" not in worker_log_ref
    assert seen[0] == ("POST", "/v2/pods/pod-9/action", {"action": "stop"})


def test_serverless_client_retries_status_and_cancel_never_submit_and_supports_health_and_cancel():
    submit_calls = 0
    status_calls = 0
    cancel_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal submit_calls, status_calls, cancel_calls
        if request.url.path == "/v2/ep-1/run":
            submit_calls += 1
            raise httpx.ReadTimeout("lost submit ack", request=request)
        if request.url.path == "/v2/ep-1/health":
            return httpx.Response(200, json={"workers": {"idle": 0, "running": 0}, "jobs": {"inQueue": 0}})
        if request.url.path == "/v2/ep-1/status/job-1":
            status_calls += 1
            if status_calls == 1:
                return httpx.Response(503, json={"error": "temporary"})
            return httpx.Response(200, json={"id": "job-1", "status": "IN_PROGRESS"})
        if request.url.path == "/v2/ep-1/cancel/job-1":
            cancel_calls += 1
            if cancel_calls == 1:
                return httpx.Response(502, json={"error": "gateway"})
            return httpx.Response(200, json={"id": "job-1", "status": "CANCELLED"})
        return httpx.Response(404)

    client = RunpodServerlessClient(
        api_key="test-key",
        endpoint_id="ep-1",
        max_retries=2,
        sleep_fn=lambda _s: None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(RunpodApiError) as submit_err:
        client.submit({"hello": "world"})
    assert submit_calls == 1
    assert submit_err.value.is_transient is True

    assert client.health()["jobs"]["inQueue"] == 0
    assert client.status("job-1")["status"] == "IN_PROGRESS"
    assert status_calls == 2

    canceled_state = client.wait(
        "job-1",
        timeout_seconds=10,
        poll_interval_seconds=0.1,
        canceled=lambda: True,
        sleep_fn=lambda _s: None,
    )
    assert canceled_state["status"] == "CANCELLED"
    assert cancel_calls == 2


# ---------------------------------------------------------------------------
# Unit 2: GPU-01 Domain contracts, qualification, default-deny, and lifecycle
# ---------------------------------------------------------------------------

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from apps.orchestration.gpu_jobs import (
    AdmissionDeniedError,
    ApprovalGrant,
    BoundedGpuJobAdapter,
    BoundedGpuJobReceipt,
    BoundedGpuJobSpec,
    CostEnvelope,
    DriverQualificationEvidence,
    GpuApiCapability,
    GpuLaneRefusedError,
    GpuRequirement,
    InputSourceRevision,
    JobDeadline,
    JobIdentity,
    OutputRef,
    PermissionEnvelope,
    PinnedImageDigest,
    ServerlessScalingEnvelope,
    WorkloadLane,
    authorize_bounded_job,
    qualify_gpu_evidence,
    verify_receipt_hash,
    view_result,
)
from apps.orchestration.scientific import BudgetExceeded, PricingUnavailable, TransferLifetimeError

NOW = datetime(2026, 12, 10, 7, 0, 0, tzinfo=timezone.utc)
VALID_SHA = "sha256:" + "a" * 64
VALID_COMMIT = "b" * 40
VALID_IMAGE = "ghcr.io/theorem/gpu-worker@sha256:" + "c" * 64


def _approval(
    *,
    max_cost_usd: Decimal = Decimal("4.00"),
    lanes: frozenset[WorkloadLane] = frozenset(
        {WorkloadLane.CUDA_BATCH_SERVERLESS, WorkloadLane.INTERACTIVE_GPU_POD}
    ),
    expires_at: datetime | None = None,
    revoked: bool = False,
) -> ApprovalGrant:
    return ApprovalGrant(
        approval_id="apr-2026-12-10-gpu01",
        approved_by="travis",
        approved_at=NOW - timedelta(minutes=5),
        expires_at=expires_at or (NOW + timedelta(hours=4)),
        max_cost_usd=max_cost_usd,
        allowed_lanes=lanes,
        revoked=revoked,
        reason="bounded GPU-01 test approval",
    )


def _pod_spec(
    *,
    permission: PermissionEnvelope | None = None,
    max_usd: Decimal = Decimal("2.00"),
    quoted_hourly: Decimal = Decimal("0.72"),
    timeout_seconds: int = 300,
    required_apis: tuple[GpuApiCapability, ...] = (GpuApiCapability.VULKAN, GpuApiCapability.WEBGPU),
) -> BoundedGpuJobSpec:
    return BoundedGpuJobSpec(
        identity=JobIdentity(
            job_id="job-pod-001",
            operation_id="op-pod-001",
            attempt_id="att-pod-001",
            tenant_id="tenant-001",
            provider_name="theorem-gpu-att-pod-001",
        ),
        input_source=InputSourceRevision(
            kind="artifact_bundle",
            uri="tenants/tenant-001/content/bundle.tar.gz",
            revision=VALID_SHA,
            version_id="ver-1",
            lock_digest="sha256:" + "d" * 64,
        ),
        image=PinnedImageDigest(reference=VALID_IMAGE, registry_auth_id="reg-1"),
        gpu=GpuRequirement(
            lane=WorkloadLane.INTERACTIVE_GPU_POD,
            required_apis=required_apis,
            gpu_type_id="NVIDIA GeForce RTX 4090",
            gpu_count=1,
            min_vram_gb=24,
            min_cuda_version="12.4",
            pod_disk_gb=40,
            pod_ports=("8888/http",),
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
        else PermissionEnvelope(
            allow_paid_execution=True,
            approval=_approval(),
            network_access=False,
        ),
    )


def _serverless_spec(
    *,
    permission: PermissionEnvelope | None = None,
    max_usd: Decimal = Decimal("1.50"),
    quoted_per_second: Decimal = Decimal("0.0005"),
    timeout_seconds: int = 120,
) -> BoundedGpuJobSpec:
    return BoundedGpuJobSpec(
        identity=JobIdentity(
            job_id="job-sls-001",
            operation_id="op-sls-001",
            attempt_id="att-sls-001",
            tenant_id="tenant-001",
            provider_name="theorem-gpu-att-sls-001",
        ),
        input_source=InputSourceRevision(
            kind="git_commit",
            uri="https://github.com/Theoremrs/Django-Theorem",
            revision=VALID_COMMIT,
        ),
        image=PinnedImageDigest(reference=VALID_IMAGE),
        gpu=GpuRequirement(
            lane=WorkloadLane.CUDA_BATCH_SERVERLESS,
            required_apis=(GpuApiCapability.CUDA_RUNTIME,),
            gpu_pools=("ADA_24",),
            gpu_count=1,
            min_cuda_version="12.4",
            serverless_scaling=ServerlessScalingEnvelope(min_workers=0, max_workers_initial=1),
        ),
        deadline=JobDeadline.from_now(
            now=NOW,
            execution_timeout_seconds=timeout_seconds,
            startup_grace_seconds=300,
            transfer_grace_seconds=120,
        ),
        cost=CostEnvelope.for_serverless(
            max_usd=max_usd,
            quoted_per_second_usd=quoted_per_second,
            execution_timeout_seconds=timeout_seconds,
        ),
        permission=permission
        if permission is not None
        else PermissionEnvelope(
            allow_paid_execution=True,
            approval=_approval(),
            network_access=False,
        ),
        endpoint_id="ep-cuda-batch",
    )


# --- Domain boundary & type invariants ---


def test_input_source_revision_and_pinned_image_reject_mutable_or_secret_refs():
    with pytest.raises(ValueError, match="immutable"):
        InputSourceRevision(kind="git_commit", uri="https://github.com/Theoremrs/Theorem", revision="main")
    with pytest.raises(ValueError, match="sha256"):
        InputSourceRevision(kind="artifact_bundle", uri="tenants/t/bundle.tar.gz", revision="latest")
    with pytest.raises(ValueError, match="local"):
        InputSourceRevision(kind="dataset_archive", uri="/Users/travis/data.tar", revision=VALID_SHA)
    with pytest.raises(ValueError, match="credential|secret"):
        InputSourceRevision(
            kind="dataset_archive",
            uri="https://storage.example/data.tar?token=leaked-secret",
            revision=VALID_SHA,
        )
    with pytest.raises(ValueError, match="pinned.*sha256"):
        PinnedImageDigest(reference="ghcr.io/theorem/worker:latest")
    with pytest.raises(ValueError, match="pinned.*sha256"):
        PinnedImageDigest(reference="ghcr.io/theorem/worker:v1.2.3")


def test_gpu_lanes_distinguish_cuda_serverless_interactive_pod_and_refuse_apple_metal():
    # Apple Metal unconditionally stays on Mac.
    with pytest.raises(GpuLaneRefusedError) as metal_err:
        GpuRequirement(
            lane=WorkloadLane.APPLE_METAL_MAC,
            required_apis=(GpuApiCapability.APPLE_METAL,),
            gpu_type_id="Apple M4 Max",
        )
    assert metal_err.value.code == "apple_metal_remains_on_mac"

    with pytest.raises(GpuLaneRefusedError) as metal_cap_err:
        GpuRequirement(
            lane=WorkloadLane.INTERACTIVE_GPU_POD,
            required_apis=(GpuApiCapability.APPLE_METAL,),
            gpu_type_id="NVIDIA GeForce RTX 4090",
        )
    assert metal_cap_err.value.code == "apple_metal_remains_on_mac"

    # Interactive graphics/Vulkan/WebGPU/Blender cannot be placed on CUDA batch Serverless.
    with pytest.raises(GpuLaneRefusedError) as graphics_err:
        GpuRequirement(
            lane=WorkloadLane.CUDA_BATCH_SERVERLESS,
            required_apis=(GpuApiCapability.VULKAN, GpuApiCapability.BLENDER_EEVEE),
            gpu_pools=("ADA_24",),
            serverless_scaling=ServerlessScalingEnvelope(min_workers=0, max_workers_initial=1),
        )
    assert graphics_err.value.code == "interactive_gpu_requires_pod"

    # Serverless batch scaling enforces min_workers=0 and max_workers_initial=1.
    with pytest.raises(ValueError, match="min_workers"):
        ServerlessScalingEnvelope(min_workers=1, max_workers_initial=1)
    with pytest.raises(ValueError, match="max_workers_initial"):
        ServerlessScalingEnvelope(min_workers=0, max_workers_initial=4)

    # RunPod v2 OpenAPI mutual exclusion: minCudaVersion vs allowedCudaVersions.
    with pytest.raises(ValueError, match="mutually exclusive"):
        GpuRequirement(
            lane=WorkloadLane.INTERACTIVE_GPU_POD,
            required_apis=(GpuApiCapability.CUDA_RUNTIME,),
            gpu_type_id="NVIDIA GeForce RTX 4090",
            min_cuda_version="12.4",
            allowed_cuda_versions=("12.8",),
        )


def test_driver_api_qualification_rejects_nvidia_smi_only_and_software_fallbacks():
    cuda_req = _serverless_spec().gpu
    smi_only = DriverQualificationEvidence(
        nvidia_smi_gpu_name="NVIDIA GeForce RTX 4090",
        nvidia_driver_version="570.12",
        cuda_driver_version="12.8",
        cuda_runtime_ok=False,
    )
    verdict = qualify_gpu_evidence(cuda_req, smi_only)
    assert verdict.qualified is False
    assert verdict.nvidia_smi_only is True
    assert any("cuda_runtime" in item for item in verdict.failed_checks)

    # Numeric CUDA version comparison: 12.11 >= 12.4 (string sort would wrongly fail!).
    cuda_ok = DriverQualificationEvidence(
        nvidia_smi_gpu_name="NVIDIA GeForce RTX 4090",
        nvidia_driver_version="575.10",
        cuda_driver_version="12.11",
        cuda_runtime_ok=True,
        cuda_runtime_version="12.11",
        driver_capabilities_env=("compute", "utility"),
    )
    assert qualify_gpu_evidence(cuda_req, cuda_ok).qualified is True

    # Interactive Vulkan + WebGPU + Blender Pod refuses software fallback (llvmpipe / CPU).
    interactive_req = GpuRequirement(
        lane=WorkloadLane.INTERACTIVE_GPU_POD,
        required_apis=(
            GpuApiCapability.VULKAN,
            GpuApiCapability.WEBGPU,
            GpuApiCapability.BLENDER_CYCLES,
            GpuApiCapability.BLENDER_EEVEE,
        ),
        gpu_type_id="NVIDIA GeForce RTX 4090",
    )
    software_ev = DriverQualificationEvidence(
        nvidia_smi_gpu_name="NVIDIA GeForce RTX 4090",
        nvidia_driver_version="570.12",
        vulkan_icd_paths=("/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",),
        vulkan_device_name="llvmpipe (LLVM 19.1.0, 256 bits)",
        vulkan_is_hardware=False,
        webgpu_adapter_name="llvmpipe",
        webgpu_backend="cpu",
        webgpu_is_hardware=False,
        blender_version="4.3.0",
        blender_cycles_device="CPU",
        blender_eevee_egl_ok=False,
        driver_capabilities_env=("compute", "utility"),
    )
    sw_verdict = qualify_gpu_evidence(interactive_req, software_ev)
    assert sw_verdict.qualified is False
    assert any("vulkan" in item for item in sw_verdict.failed_checks)
    assert any("webgpu" in item for item in sw_verdict.failed_checks)
    assert any("blender_cycles" in item for item in sw_verdict.failed_checks)
    assert any("blender_eevee" in item for item in sw_verdict.failed_checks)

    hw_ev = DriverQualificationEvidence(
        nvidia_smi_gpu_name="NVIDIA GeForce RTX 4090",
        nvidia_driver_version="570.12",
        cuda_driver_version="12.8",
        cuda_runtime_ok=True,
        cuda_runtime_version="12.8",
        vulkan_icd_paths=("/usr/share/vulkan/icd.d/nvidia_icd.json",),
        vulkan_device_name="NVIDIA GeForce RTX 4090",
        vulkan_is_hardware=True,
        webgpu_adapter_name="NVIDIA GeForce RTX 4090",
        webgpu_backend="vulkan",
        webgpu_is_hardware=True,
        blender_version="4.3.0",
        blender_cycles_device="OPTIX",
        blender_eevee_egl_ok=True,
        driver_capabilities_env=("graphics", "compute", "utility"),
    )
    hw_verdict = qualify_gpu_evidence(interactive_req, hw_ev)
    assert hw_verdict.qualified is True
    assert hw_verdict.failed_checks == ()


# --- Default-deny admission & cost/permission envelope ---


def test_default_deny_refuses_unapproved_expired_revoked_readonly_or_over_cap_with_zero_http():
    http_calls = 0

    def explode(_request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        raise AssertionError("denied job must never call RunPod")

    pod_client = RunpodPodClient(api_key="k", client=httpx.Client(transport=httpx.MockTransport(explode)))
    adapter = BoundedGpuJobAdapter(pod_client=pod_client)

    # 1. Default PermissionEnvelope denies by default.
    with pytest.raises(AdmissionDeniedError) as default_err:
        adapter.admit(_pod_spec(permission=PermissionEnvelope()), now=NOW)
    assert default_err.value.code == "approval_required"

    # 2. Expired approval denied.
    with pytest.raises(AdmissionDeniedError) as exp_err:
        adapter.admit(
            _pod_spec(
                permission=PermissionEnvelope(
                    allow_paid_execution=True,
                    approval=_approval(expires_at=NOW - timedelta(seconds=1)),
                )
            ),
            now=NOW,
        )
    assert exp_err.value.code == "approval_expired"

    # 3. Revoked approval denied.
    with pytest.raises(AdmissionDeniedError) as rev_err:
        adapter.admit(
            _pod_spec(
                permission=PermissionEnvelope(
                    allow_paid_execution=True,
                    approval=_approval(revoked=True),
                )
            ),
            now=NOW,
        )
    assert rev_err.value.code == "approval_revoked"

    # 4. Lane not covered by approval denied.
    with pytest.raises(AdmissionDeniedError) as lane_err:
        adapter.admit(
            _pod_spec(
                permission=PermissionEnvelope(
                    allow_paid_execution=True,
                    approval=_approval(lanes=frozenset({WorkloadLane.CUDA_BATCH_SERVERLESS})),
                )
            ),
            now=NOW,
        )
    assert lane_err.value.code == "lane_not_approved"

    # 5. Read-only view envelope cannot execute paid jobs.
    with pytest.raises(AdmissionDeniedError) as ro_err:
        adapter.admit(
            _pod_spec(
                permission=PermissionEnvelope(
                    allow_paid_execution=True,
                    approval=_approval(),
                    read_only=True,
                )
            ),
            now=NOW,
        )
    assert ro_err.value.code == "read_only_view_forbids_paid_execution"

    # 6. Known missing scope (e.g. missing pods:read) denied before HTTP.
    with pytest.raises(AdmissionDeniedError) as scope_err:
        adapter.admit(
            _pod_spec(
                permission=PermissionEnvelope(
                    allow_paid_execution=True,
                    approval=_approval(),
                    declared_provider_scopes=frozenset({"serverless:read", "serverless:write"}),
                )
            ),
            now=NOW,
        )
    assert scope_err.value.code == "missing_provider_scope"
    assert "pods:read" in str(scope_err.value)

    # 7. Cost cap exceeded (per-job cap, approval cap, operator cap, monthly remaining).
    with pytest.raises(BudgetExceeded):
        adapter.admit(_pod_spec(max_usd=Decimal("0.05")), now=NOW)
    with pytest.raises(BudgetExceeded):
        adapter.admit(
            _pod_spec(
                permission=PermissionEnvelope(
                    allow_paid_execution=True,
                    approval=_approval(max_cost_usd=Decimal("0.05")),
                )
            ),
            now=NOW,
        )
    with pytest.raises(BudgetExceeded):
        adapter.admit(_pod_spec(), now=NOW, operator_max_job_usd=Decimal("0.05"))
    with pytest.raises(BudgetExceeded):
        adapter.admit(_pod_spec(), now=NOW, operator_monthly_remaining_usd=Decimal("0.05"))

    # 8. Unpriced paid execution denied.
    with pytest.raises(PricingUnavailable):
        authorize_bounded_job(_pod_spec(quoted_hourly=Decimal("0")), now=NOW)

    # 9. Presign transfer lifetime shorter than total window denied.
    with pytest.raises(TransferLifetimeError):
        adapter.admit(_pod_spec(), now=NOW, presign_seconds=60)

    assert http_calls == 0


# --- Mocked transport & full lifecycle scenarios ---


def test_serverless_batch_lifecycle_verifies_scaling_bounds_qualifies_and_emits_readonly_receipt():
    calls: list[tuple[str, str]] = []

    def mgmt_handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/v2/serverless/ep-cuda-batch":
            return httpx.Response(
                200,
                json={
                    "id": "ep-cuda-batch",
                    "workers": {"min": 0, "max": 1, "idleTimeout": 5},
                    "gpu": {"pools": ["ADA_24"], "count": 1},
                },
            )
        return httpx.Response(404)

    def data_handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/v2/ep-cuda-batch/run":
            body = json.loads(request.content)
            assert body["policy"]["executionTimeout"] == 240_000
            assert body["policy"]["ttl"] == 540_000
            return httpx.Response(200, json={"id": "sls-job-1", "status": "IN_QUEUE"})
        if request.url.path == "/v2/ep-cuda-batch/status/sls-job-1":
            return httpx.Response(
                200,
                json={
                    "id": "sls-job-1",
                    "status": "COMPLETED",
                    "workerId": "wrk-42",
                    "executionTime": 12_500,
                    "output": {
                        "output": {
                            "artifact_key": "tenants/tenant-001/outputs/op-sls-001.tar.gz",
                            "payload_digest": VALID_SHA,
                            "bytes": 4096,
                        },
                        "qualification": {
                            "nvidia_smi_gpu_name": "NVIDIA L40S",
                            "nvidia_driver_version": "570.12",
                            "cuda_driver_version": "12.8",
                            "cuda_runtime_ok": True,
                            "cuda_runtime_version": "12.8",
                            "driver_capabilities_env": ["compute", "utility"],
                        },
                    },
                },
            )
        return httpx.Response(404)

    pod_client = RunpodPodClient(api_key="test-key", client=httpx.Client(transport=httpx.MockTransport(mgmt_handler)))
    sls_client = RunpodServerlessClient(
        api_key="test-key",
        endpoint_id="ep-cuda-batch",
        client=httpx.Client(transport=httpx.MockTransport(data_handler)),
    )
    adapter = BoundedGpuJobAdapter(
        pod_client=pod_client,
        serverless_client=sls_client,
        sleep_fn=lambda _s: None,
    )

    admitted = adapter.admit(_serverless_spec(), now=NOW)
    receipt = adapter.execute(admitted, verify_endpoint_scaling=True)

    assert receipt.state == "succeeded"
    assert receipt.provider_id == "sls-job-1"
    assert receipt.release.is_released is True
    assert receipt.release.verification_method == "serverless_terminal_status"
    assert receipt.qualification is not None and receipt.qualification.qualified is True
    assert receipt.cost_observed_usd == Decimal("0.006250")
    assert receipt.cost_source == "observed"
    assert receipt.outputs == (
        OutputRef(
            name="result",
            artifact_key="tenants/tenant-001/outputs/op-sls-001.tar.gz",
            payload_digest=VALID_SHA,
            byte_length=4096,
            media_type="application/gzip",
        ),
    )
    assert any(ref.source == "runpod_serverless_worker_logs" and "wrk-42" in ref.ref for ref in receipt.logs)
    assert verify_receipt_hash(receipt) is True

    # Round-trip & strictly read-only view_result (zero HTTP calls).
    call_count_before_view = len(calls)
    serialized = receipt.to_dict()
    restored = BoundedGpuJobReceipt.from_dict(serialized)
    assert verify_receipt_hash(restored) is True
    viewed = view_result(restored)
    assert viewed["state"] == "succeeded"
    assert viewed["release"]["state"] == "released_confirmed"
    assert len(calls) == call_count_before_view

    # Tampered receipt fails hash verification.
    tampered = dict(serialized, provider_id="forged-id")
    assert verify_receipt_hash(BoundedGpuJobReceipt.from_dict(tampered)) is False


def test_serverless_batch_refuses_endpoint_violating_min0_max1_before_submitting():
    submitted = False

    def mgmt_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"id": "ep-cuda-batch", "workers": {"min": 1, "max": 4, "idleTimeout": 5}},
        )

    def data_handler(request: httpx.Request) -> httpx.Response:
        nonlocal submitted
        submitted = True
        return httpx.Response(200, json={"id": "should-never-run", "status": "IN_QUEUE"})

    adapter = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", client=httpx.Client(transport=httpx.MockTransport(mgmt_handler))),
        serverless_client=RunpodServerlessClient(
            api_key="k",
            endpoint_id="ep-cuda-batch",
            client=httpx.Client(transport=httpx.MockTransport(data_handler)),
        ),
    )
    admitted = adapter.admit(_serverless_spec(), now=NOW)
    receipt = adapter.execute(admitted, verify_endpoint_scaling=True)

    assert submitted is False
    assert receipt.state == "denied"
    assert receipt.error_code == "serverless_scaling_bounds_exceeded"
    assert receipt.release.state == "not_allocated"


def test_interactive_pod_lifecycle_success_and_observed_release():
    posted_payload: dict = {}
    poll_count = 0
    deleted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        if request.method == "POST" and request.url.path == "/v2/pods":
            posted_payload.update(json.loads(request.content))
            return httpx.Response(201, json={"id": "pod-gfx-1", "status": "PROVISIONING"})
        if request.method == "GET" and request.url.path == "/v2/pods/pod-gfx-1":
            poll_count += 1
            if poll_count == 1:
                return httpx.Response(200, json={"id": "pod-gfx-1", "status": "RUNNING", "cost": 0.72})
            return httpx.Response(200, json={"id": "pod-gfx-1", "status": "EXITED", "cost": 0.72})
        if request.method == "DELETE" and request.url.path == "/v2/pods/pod-gfx-1":
            deleted.append("pod-gfx-1")
            return httpx.Response(204)
        return httpx.Response(404)

    ticks = iter([0.0, 10.0, 45.0, 50.0, 55.0])
    adapter = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="test-key", client=httpx.Client(transport=httpx.MockTransport(handler))),
        clock=lambda: next(ticks),
        sleep_fn=lambda _s: None,
    )
    admitted = adapter.admit(_pod_spec(), now=NOW)
    receipt = adapter.execute(
        admitted,
        pod_outcome_loader=lambda _pod_id, _state: {
            "outputs": [
                {
                    "name": "render_frame",
                    "artifact_key": "tenants/tenant-001/outputs/frame.png",
                    "payload_digest": VALID_SHA,
                    "byte_length": 2048,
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

    assert posted_payload["image"] == VALID_IMAGE
    assert posted_payload["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
    assert posted_payload["stopAt"].endswith("Z")
    assert posted_payload["env"]["NVIDIA_DRIVER_CAPABILITIES"] == "graphics,compute,utility"
    assert posted_payload["registry"] == "reg-1"
    assert deleted == ["pod-gfx-1"]
    assert receipt.state == "succeeded"
    assert receipt.release.state == "released_confirmed"
    assert receipt.release.verification_method == "delete_204"
    assert receipt.qualification is not None and receipt.qualification.qualified is True
    assert receipt.cost_observed_usd is not None and receipt.cost_observed_usd > Decimal("0")
    assert any(ref.source == "runpod_pod_logs" and ref.ref == "https://api.runpod.io/v2/pods/pod-gfx-1/logs" for ref in receipt.logs)


def test_pod_unauthorized_403_missing_scope_fails_closed_without_allocation():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={
                "title": "Forbidden",
                "status": 403,
                "code": "insufficient_scope",
                "detail": "missing pods:write permission",
            },
        )

    adapter = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", max_retries=2, sleep_fn=lambda _s: None, client=httpx.Client(transport=httpx.MockTransport(handler))),
    )
    admitted = adapter.admit(_pod_spec(), now=NOW)
    receipt = adapter.execute(admitted)

    assert receipt.state == "failed"
    assert receipt.error_code == "provider_unauthorized"
    assert receipt.missing_scope == "pods:write"
    assert receipt.release.state == "not_allocated"
    assert receipt.release.verification_method == "provider_declined_before_allocation"
    assert receipt.cost_source == "zero_not_allocated"
    assert receipt.cost_observed_usd == Decimal("0")


def test_pod_lost_create_response_reconciles_without_repost_and_handles_403_missing_pods_read():
    # Case A: lost POST -> GET /v2/pods finds pod -> DELETE observes release.
    post_count = 0
    deleted: list[str] = []

    def recover_handler(request: httpx.Request) -> httpx.Response:
        nonlocal post_count
        if request.method == "POST" and request.url.path == "/v2/pods":
            post_count += 1
            raise httpx.ReadTimeout("connection dropped after send", request=request)
        if request.method == "GET" and request.url.path == "/v2/pods":
            return httpx.Response(
                200,
                json={
                    "pods": [{"id": "pod-orphan-1", "name": "theorem-gpu-att-pod-001", "cost": 0.72}],
                    "pagination": {"hasNextPage": False, "nextCursor": None},
                },
            )
        if request.method == "DELETE" and request.url.path == "/v2/pods/pod-orphan-1":
            deleted.append("pod-orphan-1")
            return httpx.Response(204)
        return httpx.Response(404)

    adapter_a = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", max_retries=2, sleep_fn=lambda _s: None, client=httpx.Client(transport=httpx.MockTransport(recover_handler))),
    )
    admitted = adapter_a.admit(_pod_spec(), now=NOW)
    receipt_a = adapter_a.execute(admitted)
    assert post_count == 1
    assert deleted == ["pod-orphan-1"]
    assert receipt_a.provider_id == "pod-orphan-1"
    assert receipt_a.state == "failed"
    assert receipt_a.error_code == "create_outcome_reconciled_terminated"
    assert receipt_a.release.state == "released_confirmed"
    assert receipt_a.reconciliation_attempts == 1

    # Case B: lost POST -> GET /v2/pods returns 403 missing pods:read -> release stays UNKNOWN!
    def forbidden_list_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v2/pods":
            raise httpx.ReadTimeout("connection dropped", request=request)
        if request.method == "GET" and request.url.path == "/v2/pods":
            return httpx.Response(
                403,
                json={"title": "Forbidden", "status": 403, "detail": "missing pods:read"},
            )
        return httpx.Response(404)

    adapter_b = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", client=httpx.Client(transport=httpx.MockTransport(forbidden_list_handler))),
    )
    receipt_b = adapter_b.execute(admitted)
    assert receipt_b.state == "unknown_outcome"
    assert receipt_b.error_code == "reconciliation_unauthorized"
    assert receipt_b.missing_scope == "pods:read"
    assert receipt_b.release.state == "release_unknown"
    assert receipt_b.release.is_released is False
    assert receipt_b.cost_source == "unsettled"

    # Case C: lost POST -> GET /v2/pods returns empty list -> NEVER claims not_allocated!
    def empty_list_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v2/pods":
            raise httpx.ReadTimeout("connection dropped", request=request)
        if request.method == "GET" and request.url.path == "/v2/pods":
            return httpx.Response(200, json={"pods": [], "pagination": {"hasNextPage": False, "nextCursor": None}})
        return httpx.Response(404)

    adapter_c = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", client=httpx.Client(transport=httpx.MockTransport(empty_list_handler))),
    )
    receipt_c = adapter_c.execute(admitted)
    assert receipt_c.state == "unknown_outcome"
    assert receipt_c.release.state == "release_unknown"
    assert receipt_c.cost_source == "unsettled"


def test_pod_deadline_timeout_cost_cap_breach_and_cancellation_with_deferred_release_reconciliation():
    # 1. Pre-submit cancellation makes ZERO HTTP calls.
    http_calls = 0

    def never_called(_request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(500)

    pre_adapter = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", client=httpx.Client(transport=httpx.MockTransport(never_called))),
    )
    admitted = pre_adapter.admit(_pod_spec(), now=NOW)
    pre_receipt = pre_adapter.execute(admitted, canceled=lambda: True)
    assert http_calls == 0
    assert pre_receipt.state == "canceled"
    assert pre_receipt.release.state == "not_allocated"

    # 2. Deadline exceeded terminates Pod and verifies observed release.
    deleted_timeout: list[str] = []

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(201, json={"id": "pod-slow", "status": "RUNNING"})
        if request.method == "GET":
            return httpx.Response(200, json={"id": "pod-slow", "status": "RUNNING", "cost": 0.50})
        if request.method == "DELETE":
            deleted_timeout.append("pod-slow")
            return httpx.Response(204)
        return httpx.Response(404)

    timeout_ticks = iter([0.0, 2000.0, 2005.0])
    timeout_adapter = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", client=httpx.Client(transport=httpx.MockTransport(timeout_handler))),
        clock=lambda: next(timeout_ticks),
        sleep_fn=lambda _s: None,
    )
    timeout_receipt = timeout_adapter.execute(admitted)
    assert deleted_timeout == ["pod-slow"]
    assert timeout_receipt.state == "failed"
    assert timeout_receipt.error_code == "deadline_exceeded"
    assert timeout_receipt.release.state == "released_confirmed"

    # 3. Mid-run cost cap breach (RunPod reports higher live hourly cost) terminates immediately.
    deleted_cap: list[str] = []

    def expensive_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(201, json={"id": "pod-pricey", "status": "RUNNING"})
        if request.method == "GET":
            return httpx.Response(200, json={"id": "pod-pricey", "status": "RUNNING", "cost": 36.0})
        if request.method == "DELETE":
            deleted_cap.append("pod-pricey")
            return httpx.Response(204)
        return httpx.Response(404)

    # At $36/hr = $0.01/sec; after 250s = $2.50 > max_usd ($2.00) while still under 1020s deadline.
    cap_ticks = iter([0.0, 250.0, 251.0])
    cap_adapter = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", client=httpx.Client(transport=httpx.MockTransport(expensive_handler))),
        clock=lambda: next(cap_ticks),
        sleep_fn=lambda _s: None,
    )
    cap_receipt = cap_adapter.execute(admitted)
    assert deleted_cap == ["pod-pricey"]
    assert cap_receipt.state == "failed"
    assert cap_receipt.error_code == "cost_cap_exceeded"
    assert cap_receipt.release.state == "released_confirmed"

    # 4. In-flight cancel when DELETE fails with 500 records release_pending, then reconcile() completes release.
    delete_attempts = 0
    cancel_flag = False

    def flaky_delete_handler(request: httpx.Request) -> httpx.Response:
        nonlocal delete_attempts, cancel_flag
        if request.method == "POST":
            return httpx.Response(201, json={"id": "pod-cancel", "status": "RUNNING"})
        if request.method == "GET":
            cancel_flag = True
            return httpx.Response(200, json={"id": "pod-cancel", "status": "RUNNING", "cost": 0.72})
        if request.method == "DELETE":
            delete_attempts += 1
            if delete_attempts == 1:
                return httpx.Response(500, json={"title": "Error", "status": 500, "detail": "internal"})
            return httpx.Response(204)
        return httpx.Response(404)

    cancel_ticks = iter([0.0, 5.0, 10.0, 15.0, 20.0])
    cancel_adapter = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", client=httpx.Client(transport=httpx.MockTransport(flaky_delete_handler))),
        clock=lambda: next(cancel_ticks),
        sleep_fn=lambda _s: None,
    )
    canceled_receipt = cancel_adapter.execute(admitted, canceled=lambda: cancel_flag)
    assert canceled_receipt.state == "canceled"
    assert canceled_receipt.release.state == "release_pending"
    assert canceled_receipt.release.is_released is False

    reconciled_receipt = cancel_adapter.reconcile(admitted, canceled_receipt)
    assert reconciled_receipt.release.state == "released_confirmed"
    assert reconciled_receipt.release.is_released is True
    assert reconciled_receipt.reconciliation_attempts == 1


def test_serverless_lost_submit_timeout_and_cancellation():
    # Lost submit response -> unknown_outcome, NEVER re-POSTs.
    submit_count = 0

    def lost_submit(request: httpx.Request) -> httpx.Response:
        nonlocal submit_count
        submit_count += 1
        raise httpx.ReadTimeout("lost ack", request=request)

    adapter_lost = BoundedGpuJobAdapter(
        serverless_client=RunpodServerlessClient(
            api_key="k",
            endpoint_id="ep-cuda-batch",
            max_retries=2,
            sleep_fn=lambda _s: None,
            client=httpx.Client(transport=httpx.MockTransport(lost_submit)),
        ),
    )
    admitted = adapter_lost.admit(_serverless_spec(), now=NOW)
    lost_receipt = adapter_lost.execute(admitted)
    assert submit_count == 1
    assert lost_receipt.state == "unknown_outcome"
    assert lost_receipt.release.state == "release_unknown"
    assert lost_receipt.cost_source == "unsettled"

    # Cancellation during Serverless poll -> POST /cancel/{id} -> released_confirmed.
    canceled_flag = False
    cancel_posts = 0

    def cancel_sls(request: httpx.Request) -> httpx.Response:
        nonlocal canceled_flag, cancel_posts
        if request.url.path.endswith("/run"):
            return httpx.Response(200, json={"id": "sls-c1", "status": "IN_QUEUE"})
        if request.url.path.endswith("/status/sls-c1"):
            canceled_flag = True
            return httpx.Response(200, json={"id": "sls-c1", "status": "IN_PROGRESS"})
        if request.url.path.endswith("/cancel/sls-c1"):
            cancel_posts += 1
            return httpx.Response(200, json={"id": "sls-c1", "status": "CANCELLED", "executionTime": 1000})
        return httpx.Response(404)

    adapter_cancel = BoundedGpuJobAdapter(
        serverless_client=RunpodServerlessClient(
            api_key="k",
            endpoint_id="ep-cuda-batch",
            client=httpx.Client(transport=httpx.MockTransport(cancel_sls)),
        ),
        sleep_fn=lambda _s: None,
    )
    cancel_receipt = adapter_cancel.execute(admitted, canceled=lambda: canceled_flag)
    assert cancel_posts == 1
    assert cancel_receipt.state == "canceled"
    assert cancel_receipt.release.state == "released_confirmed"
    assert cancel_receipt.release.verification_method == "serverless_cancel_confirmed"
    assert cancel_receipt.cost_observed_usd == Decimal("0.000500")


def test_pod_nvidia_smi_only_qualification_fails_job_while_still_releasing_pod():
    deleted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v2/pods":
            return httpx.Response(201, json={"id": "pod-smi-only", "status": "RUNNING"})
        if request.method == "GET" and request.url.path == "/v2/pods/pod-smi-only":
            return httpx.Response(200, json={"id": "pod-smi-only", "status": "EXITED", "cost": 0.72})
        if request.method == "DELETE" and request.url.path == "/v2/pods/pod-smi-only":
            deleted.append("pod-smi-only")
            return httpx.Response(204)
        return httpx.Response(404)

    adapter = BoundedGpuJobAdapter(
        pod_client=RunpodPodClient(api_key="k", client=httpx.Client(transport=httpx.MockTransport(handler))),
        sleep_fn=lambda _s: None,
    )
    admitted = adapter.admit(_pod_spec(), now=NOW)
    receipt = adapter.execute(
        admitted,
        pod_outcome_loader=lambda _pid, _st: {
            "qualification": {
                "nvidia_smi_gpu_name": "NVIDIA GeForce RTX 4090",
                "nvidia_driver_version": "570.12",
                "cuda_driver_version": "12.8",
            }
        },
    )
    assert deleted == ["pod-smi-only"]
    assert receipt.state == "failed"
    assert receipt.error_code == "gpu_qualification_failed"
    assert receipt.qualification is not None
    assert receipt.qualification.qualified is False
    assert receipt.qualification.nvidia_smi_only is True
    assert receipt.release.state == "released_confirmed"


def test_serverless_401_unauthorized_deadline_timeout_and_unknown_reconcile_to_completed():
    from apps.orchestration.gpu_jobs import build_serverless_endpoint_payload

    # Endpoint builder enforces RunPod v2 scaling min=0, max=1.
    admitted = BoundedGpuJobAdapter().admit(_serverless_spec(), now=NOW)
    ep_body = build_serverless_endpoint_payload(admitted, name="theorem-cuda-batch")
    assert ep_body["type"] == "QUEUE"
    assert ep_body["image"] == VALID_IMAGE
    assert ep_body["workers"] == {"min": 0, "max": 1, "idleTimeout": 5}
    assert ep_body["gpu"] == {"pools": ["ADA_24"], "count": 1, "minCudaVersion": "12.4"}

    # 401 fails closed with not_allocated.
    unauth_adapter = BoundedGpuJobAdapter(
        serverless_client=RunpodServerlessClient(
            api_key="bad-key",
            endpoint_id="ep-cuda-batch",
            client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(401, json={"error": "unauthorized"}))),
        ),
    )
    unauth_receipt = unauth_adapter.execute(admitted)
    assert unauth_receipt.state == "failed"
    assert unauth_receipt.error_code == "provider_unauthorized"
    assert unauth_receipt.release.state == "not_allocated"
    assert unauth_receipt.cost_source == "zero_not_allocated"

    # Deadline timeout cancels Serverless job and observes release.
    cancel_called = 0

    def timeout_sls(request: httpx.Request) -> httpx.Response:
        nonlocal cancel_called
        if request.url.path.endswith("/run"):
            return httpx.Response(200, json={"id": "sls-slow", "status": "IN_QUEUE"})
        if request.url.path.endswith("/status/sls-slow"):
            return httpx.Response(200, json={"id": "sls-slow", "status": "IN_PROGRESS"})
        if request.url.path.endswith("/cancel/sls-slow"):
            cancel_called += 1
            return httpx.Response(200, json={"id": "sls-slow", "status": "CANCELLED", "executionTime": 2000})
        return httpx.Response(404)

    ticks = iter([0.0, 2000.0])
    timeout_adapter = BoundedGpuJobAdapter(
        serverless_client=RunpodServerlessClient(
            api_key="k",
            endpoint_id="ep-cuda-batch",
            client=httpx.Client(transport=httpx.MockTransport(timeout_sls)),
        ),
        clock=lambda: next(ticks),
        sleep_fn=lambda _s: None,
    )
    timeout_receipt = timeout_adapter.execute(admitted)
    assert cancel_called == 1
    assert timeout_receipt.state == "failed"
    assert timeout_receipt.error_code == "deadline_exceeded"
    assert timeout_receipt.release.state == "released_confirmed"

    # Status outage leaves unknown_outcome; later reconcile observes COMPLETED and settles once.
    status_attempt = 0

    def outage_then_complete(request: httpx.Request) -> httpx.Response:
        nonlocal status_attempt
        if request.url.path.endswith("/run"):
            return httpx.Response(200, json={"id": "sls-rec", "status": "IN_QUEUE"})
        if request.url.path.endswith("/status/sls-rec"):
            status_attempt += 1
            if status_attempt == 1:
                raise httpx.ReadTimeout("network blip", request=request)
            return httpx.Response(
                200,
                json={"id": "sls-rec", "status": "COMPLETED", "executionTime": 4000, "output": {"output": None}},
            )
        return httpx.Response(404)

    rec_adapter = BoundedGpuJobAdapter(
        serverless_client=RunpodServerlessClient(
            api_key="k",
            endpoint_id="ep-cuda-batch",
            client=httpx.Client(transport=httpx.MockTransport(outage_then_complete)),
        ),
        sleep_fn=lambda _s: None,
    )
    unknown = rec_adapter.execute(admitted)
    assert unknown.state == "unknown_outcome"
    assert unknown.provider_id == "sls-rec"
    assert unknown.release.is_released is False

    settled = rec_adapter.reconcile(admitted, unknown)
    assert settled.state == "succeeded"
    assert settled.release.state == "released_confirmed"
    assert settled.cost_observed_usd == Decimal("0.002000")
    assert settled.reconciliation_attempts == 1
    # Reconciling an already-settled receipt is idempotent (no extra provider call).
    again = rec_adapter.reconcile(admitted, settled)
    assert again == settled
    assert status_attempt == 2


def test_spec_env_refuses_embedded_secret_keys():
    with pytest.raises(ValueError, match="credential key"):
        BoundedGpuJobSpec(
            identity=_pod_spec().identity,
            input_source=_pod_spec().input_source,
            image=_pod_spec().image,
            gpu=_pod_spec().gpu,
            deadline=_pod_spec().deadline,
            cost=_pod_spec().cost,
            permission=_pod_spec().permission,
            env={"RUNPOD_API_KEY": "must-not-be-here"},
        )


# ---------------------------------------------------------------------------
# Unit 4: Worker-to-control-plane actual driver/API qualification boundary
# ---------------------------------------------------------------------------


def test_worker_gpu_qualification_probe_integrates_with_control_plane_qualifier(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    worker_path = Path(__file__).resolve().parents[1] / "runpod" / "theorem_scientific_python_worker" / "worker.py"
    spec = importlib.util.spec_from_file_location("theorem_sci_worker_gpu01", worker_path)
    assert spec is not None and spec.loader is not None
    worker_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker_mod)

    icd_dir = tmp_path / "icd.d"
    icd_dir.mkdir()
    nvidia_icd = icd_dir / "nvidia_icd.json"
    nvidia_icd.write_text('{"ICD": {"library_path": "libGLX_nvidia.so.0"}}')

    # Case 1: nvidia-smi succeeds, but CUDA runtime probe fails -> nvidia_smi_only, NOT qualified!
    raw_smi_only = worker_mod.gpu_qualification(
        identity={"gpu_name": "NVIDIA GeForce RTX 4090", "driver": "570.12", "cuda_version": "12.8"},
        cuda_probe=lambda: (False, None),
        vulkan_probe=lambda: ((), None, False),
        env={"NVIDIA_DRIVER_CAPABILITIES": "compute,utility"},
    )
    verdict_smi = qualify_gpu_evidence(
        _serverless_spec().gpu,
        DriverQualificationEvidence.from_mapping(raw_smi_only),
    )
    assert verdict_smi.qualified is False
    assert verdict_smi.nvidia_smi_only is True

    # Case 2: Vulkan reports software rasterizer llvmpipe (CPU) -> rejected by control plane!
    llvmpipe_summary = (
        "GPU0:\n"
        "\tdeviceType = PHYSICAL_DEVICE_TYPE_CPU\n"
        "\tdeviceName = llvmpipe (LLVM 19.1.0, 256 bits)\n"
    )
    parsed_sw = worker_mod.parse_vulkaninfo_summary(llvmpipe_summary)
    assert parsed_sw == ("llvmpipe (LLVM 19.1.0, 256 bits)", False)

    raw_sw = worker_mod.gpu_qualification(
        identity={"gpu_name": "NVIDIA GeForce RTX 4090", "driver": "570.12", "cuda_version": "12.8"},
        cuda_probe=lambda: (True, "12.8"),
        vulkan_probe=lambda: ((str(nvidia_icd),), parsed_sw[0], parsed_sw[1]),
        env={"NVIDIA_DRIVER_CAPABILITIES": "graphics,compute,utility"},
    )
    vulkan_only_req = GpuRequirement(
        lane=WorkloadLane.INTERACTIVE_GPU_POD,
        required_apis=(GpuApiCapability.VULKAN,),
        gpu_type_id="NVIDIA GeForce RTX 4090",
    )
    assert qualify_gpu_evidence(vulkan_only_req, DriverQualificationEvidence.from_mapping(raw_sw)).qualified is False

    # Case 3: Real hardware Vulkan discrete GPU + NVIDIA ICD + graphics driver capability -> qualified!
    hw_summary = (
        "GPU0:\n"
        "\tdeviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n"
        "\tdeviceName = NVIDIA GeForce RTX 4090\n"
    )
    parsed_hw = worker_mod.parse_vulkaninfo_summary(hw_summary)
    assert parsed_hw == ("NVIDIA GeForce RTX 4090", True)

    raw_hw = worker_mod.gpu_qualification(
        identity={"gpu_name": "NVIDIA GeForce RTX 4090", "driver": "570.12", "cuda_version": "12.8"},
        cuda_probe=lambda: (True, "12.8"),
        vulkan_probe=lambda: ((str(nvidia_icd),), parsed_hw[0], parsed_hw[1]),
        env={"NVIDIA_DRIVER_CAPABILITIES": "graphics,compute,utility"},
    )
    assert qualify_gpu_evidence(vulkan_only_req, DriverQualificationEvidence.from_mapping(raw_hw)).qualified is True
