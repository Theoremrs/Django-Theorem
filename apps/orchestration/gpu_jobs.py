"""GPU-01: Typed bounded RunPod v2 job contract, qualification, and lifecycle adapter.

This module is the single pure-domain and adapter seam for bounded GPU execution
within Django-Theorem's existing RunPod owners (``RunpodPodClient``,
``RunpodServerlessClient``, ``scientific``, ``pod_attempts``, ``serverless_attempts``).

Domain glossary
---------------
- **CUDA/ML batch Serverless** (``cuda_batch_serverless``): RunPod Serverless
  queue endpoint with scale-to-zero ``workers.min = 0`` and initial burst cap
  ``workers.max = 1`` (data plane ``https://api.runpod.ai/v2/{endpoint}/...``;
  control plane ``https://api.runpod.io/v2/serverless/{endpoint}``).
- **Interactive / Graphics GPU Pod** (``interactive_gpu_pod``): RunPod REST v2
  bounded Pod (``https://api.runpod.io/v2/pods``) with explicit ``stopAt``,
  ``restarts = {"policy": "NEVER", "terminateOnExit": true}``, and graphics
  driver capabilities for Vulkan, WebGPU, or headless Blender workloads.
- **Apple Metal** (``apple_metal_mac``): Explicitly refused for RunPod dispatch;
  Apple Metal / MPS workloads remain on local Mac hosts.
- **Driver/API qualification**: Verifies actual target API execution (CUDA
  runtime, Vulkan hardware ICD/device, WebGPU hardware adapter, Blender
  Cycles/EEVEE hardware device) rather than trusting ``nvidia-smi`` alone.
- **Observed release**: Explicit, truthful proof of whether paid provider
  compute was never allocated, confirmed released, pending release, or unknown.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import StrEnum
from time import monotonic, sleep
from typing import Any, Literal
from urllib.parse import parse_qsl, urlparse

from apps.orchestration.artifacts import is_sha256_digest
from apps.orchestration.runpod import RunpodApiError, RunpodServerlessClient
from apps.orchestration.scientific import (
    MAX_S3_PRESIGN_SECONDS,
    MAX_SERVERLESS_TTL_SECONDS,
    SIGNED_URL_CLOCK_MARGIN_SECONDS,
    BudgetExceeded,
    PricingUnavailable,
    TransferLifetimeError,
    cost_from_status,
)
from theorem_control.rl.runpod import RunpodPodApiError, RunpodPodClient

RECEIPT_SCHEMA_VERSION = "theorem.runpod_bounded_job_receipt.v1"
MAX_BOUNDED_JOB_SECONDS = 24 * 60 * 60
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_PINNED_IMAGE_RE = re.compile(r"^[a-z0-9._/-]+(?::[0-9]+)?/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$|^[a-z0-9._-]+@sha256:[0-9a-f]{64}$")
_CUDA_VERSION_RE = re.compile(r"^(\d+)\.(\d+)$")
_SECRET_QUERY_KEYS = frozenset({"token", "api_key", "apikey", "key", "secret", "password", "auth", "access_token"})
_SOFTWARE_RENDERER_MARKERS = ("llvmpipe", "lavapipe", "swiftshader", "softpipe", "software")


class GpuLaneRefusedError(ValueError):
    """The requested GPU workload lane or API combination is forbidden on RunPod."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class AdmissionDeniedError(PermissionError):
    """Default-deny refusal before any paid provider call."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class WorkloadLane(StrEnum):
    CUDA_BATCH_SERVERLESS = "cuda_batch_serverless"
    INTERACTIVE_GPU_POD = "interactive_gpu_pod"
    APPLE_METAL_MAC = "apple_metal_mac"


class GpuApiCapability(StrEnum):
    CUDA_RUNTIME = "cuda_runtime"
    VULKAN = "vulkan"
    WEBGPU = "webgpu"
    BLENDER_CYCLES = "blender_cycles"
    BLENDER_EEVEE = "blender_eevee"
    APPLE_METAL = "apple_metal"


INTERACTIVE_GRAPHICS_APIS = frozenset(
    {
        GpuApiCapability.VULKAN,
        GpuApiCapability.WEBGPU,
        GpuApiCapability.BLENDER_CYCLES,
        GpuApiCapability.BLENDER_EEVEE,
    }
)


def _require_utc(dt: datetime, field_name: str) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware UTC")
    return dt.astimezone(timezone.utc)


def _parse_cuda_version(version: str) -> tuple[int, int]:
    match = _CUDA_VERSION_RE.match(version.strip())
    if not match:
        raise ValueError(f"CUDA version {version!r} must match major.minor")
    return int(match.group(1)), int(match.group(2))


def _contains_software_marker(name: str | None) -> bool:
    lowered = (name or "").lower()
    return any(marker in lowered for marker in _SOFTWARE_RENDERER_MARKERS)


def _validate_uri_no_local_or_secret(uri: str) -> None:
    stripped = uri.strip()
    if not stripped:
        raise ValueError("input_source.uri must be non-empty")
    if stripped.startswith(("/", "~", "file://")) or re.match(r"^[A-Za-z]:\\", stripped):
        raise ValueError("input_source.uri must not reference a local host path")
    parsed = urlparse(stripped)
    if parsed.username or parsed.password:
        raise ValueError("input_source.uri must not embed credentials")
    for key, _val in parse_qsl(parsed.query, keep_blank_values=True):
        if key.lower() in _SECRET_QUERY_KEYS:
            raise ValueError(f"input_source.uri must not carry secret query parameter {key!r}")


@dataclass(frozen=True)
class JobIdentity:
    """Stable tenant-scoped job and provider reconciliation identifiers."""

    job_id: str
    operation_id: str
    attempt_id: str
    tenant_id: str
    provider_name: str

    def __post_init__(self) -> None:
        for field_name in ("job_id", "operation_id", "attempt_id", "tenant_id", "provider_name"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip() or value != value.strip() or len(value) > 128:
                raise ValueError(f"identity.{field_name} must be a trimmed non-empty string (<=128 chars)")

    def to_dict(self) -> dict[str, str]:
        return {
            "job_id": self.job_id,
            "operation_id": self.operation_id,
            "attempt_id": self.attempt_id,
            "tenant_id": self.tenant_id,
            "provider_name": self.provider_name,
        }


@dataclass(frozen=True)
class InputSourceRevision:
    """Immutable content-addressed or commit-pinned input reference."""

    kind: Literal["git_commit", "artifact_bundle", "dataset_archive", "content_digest"]
    uri: str
    revision: str
    version_id: str = ""
    lock_digest: str = ""

    def __post_init__(self) -> None:
        _validate_uri_no_local_or_secret(self.uri)
        if self.kind == "git_commit":
            if not _GIT_SHA_RE.match(self.revision):
                raise ValueError("git_commit input_source.revision must be an immutable 40-char lowercase SHA")
        elif self.kind in ("artifact_bundle", "dataset_archive", "content_digest"):
            if not is_sha256_digest(self.revision):
                raise ValueError(f"{self.kind} input_source.revision must be a sha256 digest")
        else:
            raise ValueError(f"unsupported input_source.kind: {self.kind!r}")
        if self.lock_digest and not is_sha256_digest(self.lock_digest):
            raise ValueError("input_source.lock_digest must be a sha256 digest")

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "uri": self.uri,
            "revision": self.revision,
            "version_id": self.version_id,
            "lock_digest": self.lock_digest,
        }


@dataclass(frozen=True)
class PinnedImageDigest:
    """Immutable container image digest (never an unpinned tag such as :latest)."""

    reference: str
    platform: Literal["linux/amd64"] = "linux/amd64"
    registry_auth_id: str = ""

    def __post_init__(self) -> None:
        ref = self.reference.strip()
        if not ref or ref != self.reference or not _PINNED_IMAGE_RE.match(ref):
            raise ValueError(
                "image.reference must be a pinned @sha256:<64-hex> digest, never a mutable tag"
            )
        if self.platform != "linux/amd64":
            raise ValueError("RunPod GPU containers must target linux/amd64")

    def to_dict(self) -> dict[str, str]:
        return {
            "reference": self.reference,
            "platform": self.platform,
            "registry_auth_id": self.registry_auth_id,
        }


@dataclass(frozen=True)
class ServerlessScalingEnvelope:
    """Bounded Serverless scaling: scale-to-zero (min=0) and initial max=1."""

    min_workers: int = 0
    max_workers_initial: int = 1
    idle_timeout_seconds: int = 5

    def __post_init__(self) -> None:
        if self.min_workers != 0:
            raise ValueError("CUDA/ML batch Serverless requires min_workers == 0 (scale to zero)")
        if self.max_workers_initial != 1:
            raise ValueError("CUDA/ML batch Serverless requires max_workers_initial == 1")
        if not (1 <= self.idle_timeout_seconds <= 3600):
            raise ValueError("idle_timeout_seconds must be within 1..3600")

    def to_runpod_v2_workers(self) -> dict[str, int]:
        return {
            "min": self.min_workers,
            "max": self.max_workers_initial,
            "idleTimeout": self.idle_timeout_seconds,
        }

    def validate_observed_endpoint(self, endpoint: Mapping[str, Any]) -> str | None:
        """Return a violation message if an existing RunPod v2 Serverless endpoint exceeds bounds."""
        workers = endpoint.get("workers")
        if not isinstance(workers, Mapping):
            return "RunPod Serverless endpoint did not report workers scaling configuration"
        observed_min = workers.get("min")
        observed_max = workers.get("max")
        if observed_min != self.min_workers:
            return f"Serverless endpoint workers.min={observed_min!r} violates required min={self.min_workers}"
        if not isinstance(observed_max, int) or isinstance(observed_max, bool) or observed_max < 1 or observed_max > self.max_workers_initial:
            return (
                f"Serverless endpoint workers.max={observed_max!r} exceeds initial bound "
                f"max={self.max_workers_initial}"
            )
        return None

    def to_dict(self) -> dict[str, int]:
        return {
            "min_workers": self.min_workers,
            "max_workers_initial": self.max_workers_initial,
            "idle_timeout_seconds": self.idle_timeout_seconds,
        }


@dataclass(frozen=True)
class GpuRequirement:
    """Typed GPU lane, API capabilities, hardware constraints, and placement bounds."""

    lane: WorkloadLane
    required_apis: tuple[GpuApiCapability, ...]
    gpu_type_id: str = ""
    gpu_pools: tuple[str, ...] = ()
    gpu_count: int = 1
    min_vram_gb: int | None = None
    min_cuda_version: str | None = None
    allowed_cuda_versions: tuple[str, ...] = ()
    forbid_software_fallback: bool = True
    serverless_scaling: ServerlessScalingEnvelope | None = None
    pod_disk_gb: int = 40
    pod_cloud: Literal["SECURE", "COMMUNITY"] = "SECURE"
    pod_ports: tuple[str, ...] = ()
    network_volume_id: str | None = None

    def __post_init__(self) -> None:
        if self.lane == WorkloadLane.APPLE_METAL_MAC or GpuApiCapability.APPLE_METAL in self.required_apis:
            raise GpuLaneRefusedError(
                "apple_metal_remains_on_mac",
                "Apple Metal / MPS workloads remain on local Mac hosts and cannot run on RunPod",
            )
        if not self.required_apis:
            raise ValueError("gpu.required_apis must declare at least one GPU API capability")
        if self.gpu_count != 1:
            raise ValueError("Bounded GPU-01 jobs are capped at gpu_count == 1")
        if self.min_vram_gb is not None and self.min_vram_gb <= 0:
            raise ValueError("gpu.min_vram_gb must be positive")
        if self.min_cuda_version is not None:
            _parse_cuda_version(self.min_cuda_version)
        for ver in self.allowed_cuda_versions:
            _parse_cuda_version(ver)
        if self.min_cuda_version is not None and len(self.allowed_cuda_versions) > 0:
            raise ValueError("min_cuda_version and allowed_cuda_versions are mutually exclusive in RunPod v2")
        self._validate_lane_specific()

    def _validate_lane_specific(self) -> None:
        if self.lane == WorkloadLane.CUDA_BATCH_SERVERLESS:
            if any(api in INTERACTIVE_GRAPHICS_APIS for api in self.required_apis):
                raise GpuLaneRefusedError(
                    "interactive_gpu_requires_pod",
                    "Interactive GPU/Vulkan/WebGPU/Blender workloads require an interactive_gpu_pod lane",
                )
            if not self.gpu_pools:
                raise ValueError("CUDA/ML batch Serverless requires at least one RunPod v2 GPU pool")
            if self.serverless_scaling is None:
                raise ValueError("CUDA/ML batch Serverless requires an explicit ServerlessScalingEnvelope")
        elif self.lane == WorkloadLane.INTERACTIVE_GPU_POD:
            if not self.gpu_type_id.strip():
                raise ValueError("Interactive GPU Pod requires an explicit gpu_type_id")
            if self.serverless_scaling is not None:
                raise ValueError("serverless_scaling is only valid for cuda_batch_serverless")
            if self.pod_disk_gb < 1:
                raise ValueError("pod_disk_gb must be positive")

    @property
    def needs_graphics_driver(self) -> bool:
        return any(api in INTERACTIVE_GRAPHICS_APIS for api in self.required_apis)

    @property
    def required_driver_capabilities(self) -> tuple[str, ...]:
        if self.needs_graphics_driver:
            return ("graphics", "compute", "utility")
        return ("compute", "utility")

    @property
    def required_provider_scopes(self) -> frozenset[str]:
        if self.lane == WorkloadLane.INTERACTIVE_GPU_POD:
            return frozenset({"pods:read", "pods:write"})
        return frozenset({"serverless:read", "serverless:write"})

    def to_dict(self) -> dict[str, Any]:
        return {
            "lane": self.lane.value,
            "required_apis": [api.value for api in self.required_apis],
            "gpu_type_id": self.gpu_type_id,
            "gpu_pools": list(self.gpu_pools),
            "gpu_count": self.gpu_count,
            "min_vram_gb": self.min_vram_gb,
            "min_cuda_version": self.min_cuda_version,
            "allowed_cuda_versions": list(self.allowed_cuda_versions),
            "forbid_software_fallback": self.forbid_software_fallback,
            "serverless_scaling": self.serverless_scaling.to_dict() if self.serverless_scaling else None,
            "pod_disk_gb": self.pod_disk_gb,
            "pod_cloud": self.pod_cloud,
            "pod_ports": list(self.pod_ports),
            "network_volume_id": self.network_volume_id,
        }


@dataclass(frozen=True)
class DriverQualificationEvidence:
    """Worker-reported GPU driver and runtime API qualification probe output."""

    nvidia_smi_gpu_name: str | None = None
    nvidia_driver_version: str | None = None
    cuda_driver_version: str | None = None
    cuda_runtime_ok: bool = False
    cuda_runtime_version: str | None = None
    vulkan_icd_paths: tuple[str, ...] = ()
    vulkan_device_name: str | None = None
    vulkan_is_hardware: bool = False
    webgpu_adapter_name: str | None = None
    webgpu_backend: str | None = None
    webgpu_is_hardware: bool = False
    blender_version: str | None = None
    blender_cycles_device: str | None = None
    blender_eevee_egl_ok: bool = False
    driver_capabilities_env: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "DriverQualificationEvidence":
        return cls(
            nvidia_smi_gpu_name=raw.get("nvidia_smi_gpu_name"),
            nvidia_driver_version=raw.get("nvidia_driver_version"),
            cuda_driver_version=raw.get("cuda_driver_version"),
            cuda_runtime_ok=bool(raw.get("cuda_runtime_ok", False)),
            cuda_runtime_version=raw.get("cuda_runtime_version"),
            vulkan_icd_paths=tuple(raw.get("vulkan_icd_paths") or ()),
            vulkan_device_name=raw.get("vulkan_device_name"),
            vulkan_is_hardware=bool(raw.get("vulkan_is_hardware", False)),
            webgpu_adapter_name=raw.get("webgpu_adapter_name"),
            webgpu_backend=raw.get("webgpu_backend"),
            webgpu_is_hardware=bool(raw.get("webgpu_is_hardware", False)),
            blender_version=raw.get("blender_version"),
            blender_cycles_device=raw.get("blender_cycles_device"),
            blender_eevee_egl_ok=bool(raw.get("blender_eevee_egl_ok", False)),
            driver_capabilities_env=tuple(raw.get("driver_capabilities_env") or ()),
        )


@dataclass(frozen=True)
class QualificationVerdict:
    """Result of qualifying worker driver/API evidence against GpuRequirement."""

    qualified: bool
    checked_apis: tuple[str, ...]
    failed_checks: tuple[str, ...]
    nvidia_smi_only: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "qualified": self.qualified,
            "checked_apis": list(self.checked_apis),
            "failed_checks": list(self.failed_checks),
            "nvidia_smi_only": self.nvidia_smi_only,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "QualificationVerdict":
        return cls(
            qualified=bool(raw["qualified"]),
            checked_apis=tuple(raw.get("checked_apis") or ()),
            failed_checks=tuple(raw.get("failed_checks") or ()),
            nvidia_smi_only=bool(raw.get("nvidia_smi_only", False)),
        )


def _check_cuda_qualification(req: GpuRequirement, ev: DriverQualificationEvidence) -> list[str]:
    failures: list[str] = []
    if not ev.cuda_runtime_ok:
        failures.append("cuda_runtime: nvidia-smi alone does not qualify CUDA runtime execution")
        return failures
    reported = ev.cuda_runtime_version or ev.cuda_driver_version
    if req.min_cuda_version:
        if not reported:
            failures.append(f"cuda_runtime: missing CUDA version for min_cuda_version {req.min_cuda_version}")
        elif _parse_cuda_version(reported) < _parse_cuda_version(req.min_cuda_version):
            failures.append(f"cuda_runtime: version {reported} is below min_cuda_version {req.min_cuda_version}")
    if req.allowed_cuda_versions and reported not in req.allowed_cuda_versions:
        failures.append(f"cuda_runtime: version {reported!r} not in allowed_cuda_versions")
    return failures


def _has_graphics_driver_capability(caps: tuple[str, ...]) -> bool:
    lowered = {c.lower() for c in caps}
    return "graphics" in lowered or "all" in lowered


def _check_vulkan_qualification(req: GpuRequirement, ev: DriverQualificationEvidence) -> list[str]:
    failures: list[str] = []
    if not ev.vulkan_icd_paths:
        failures.append("vulkan: missing hardware Vulkan ICD path")
    if not ev.vulkan_device_name:
        failures.append("vulkan: no Vulkan physical device reported")
    if req.forbid_software_fallback and (not ev.vulkan_is_hardware or _contains_software_marker(ev.vulkan_device_name)):
        failures.append(f"vulkan: software rasterizer or non-hardware device {ev.vulkan_device_name!r} rejected")
    if not _has_graphics_driver_capability(ev.driver_capabilities_env):
        failures.append("vulkan: NVIDIA_DRIVER_CAPABILITIES lacks graphics")
    return failures


def _check_webgpu_qualification(req: GpuRequirement, ev: DriverQualificationEvidence) -> list[str]:
    failures: list[str] = []
    if not ev.webgpu_adapter_name:
        failures.append("webgpu: no WebGPU adapter reported")
    backend = (ev.webgpu_backend or "").lower()
    if backend not in ("vulkan", "gl", "egl"):
        failures.append(f"webgpu: unsupported or non-GPU backend {ev.webgpu_backend!r}")
    if req.forbid_software_fallback and (not ev.webgpu_is_hardware or _contains_software_marker(ev.webgpu_adapter_name)):
        failures.append(f"webgpu: software/CPU adapter {ev.webgpu_adapter_name!r} rejected")
    return failures


def _check_blender_qualification(
    api: GpuApiCapability, req: GpuRequirement, ev: DriverQualificationEvidence
) -> list[str]:
    failures: list[str] = []
    if not ev.blender_version:
        failures.append(f"{api.value}: Blender runtime version not verified")
    if api == GpuApiCapability.BLENDER_CYCLES and (ev.blender_cycles_device or "").upper() not in ("CUDA", "OPTIX"):
        failures.append(f"blender_cycles: hardware CUDA/OPTIX device required, got {ev.blender_cycles_device!r}")
    if api == GpuApiCapability.BLENDER_EEVEE and not ev.blender_eevee_egl_ok:
        failures.append("blender_eevee: headless EGL/hardware graphics qualification failed")
    if req.needs_graphics_driver and not _has_graphics_driver_capability(ev.driver_capabilities_env):
        failures.append(f"{api.value}: NVIDIA_DRIVER_CAPABILITIES lacks graphics")
    return failures


def qualify_gpu_evidence(
    requirement: GpuRequirement,
    evidence: DriverQualificationEvidence,
) -> QualificationVerdict:
    """Validate actual driver/API qualification evidence; never accept nvidia-smi alone."""
    failures: list[str] = []
    for api in requirement.required_apis:
        if api == GpuApiCapability.CUDA_RUNTIME:
            failures.extend(_check_cuda_qualification(requirement, evidence))
        elif api == GpuApiCapability.VULKAN:
            failures.extend(_check_vulkan_qualification(requirement, evidence))
        elif api == GpuApiCapability.WEBGPU:
            failures.extend(_check_webgpu_qualification(requirement, evidence))
        elif api in (GpuApiCapability.BLENDER_CYCLES, GpuApiCapability.BLENDER_EEVEE):
            failures.extend(_check_blender_qualification(api, requirement, evidence))
    has_any_api_proof = any(
        (
            evidence.cuda_runtime_ok,
            evidence.vulkan_is_hardware,
            evidence.webgpu_is_hardware,
            (evidence.blender_cycles_device or "").upper() in ("CUDA", "OPTIX"),
            evidence.blender_eevee_egl_ok,
        )
    )
    nvidia_smi_only = bool(evidence.nvidia_smi_gpu_name) and not has_any_api_proof
    return QualificationVerdict(
        qualified=len(failures) == 0,
        checked_apis=tuple(api.value for api in requirement.required_apis),
        failed_checks=tuple(failures),
        nvidia_smi_only=nvidia_smi_only,
    )


@dataclass(frozen=True)
class JobDeadline:
    """Explicit bounded wall-clock and provider stopAt/TTL deadlines."""

    execution_timeout_seconds: int
    startup_grace_seconds: int
    transfer_grace_seconds: int
    hard_deadline_at: datetime

    def __post_init__(self) -> None:
        if self.execution_timeout_seconds <= 0 or self.execution_timeout_seconds > MAX_BOUNDED_JOB_SECONDS:
            raise ValueError(f"execution_timeout_seconds must be within 1..{MAX_BOUNDED_JOB_SECONDS}")
        if self.startup_grace_seconds < 0:
            raise ValueError("startup_grace_seconds cannot be negative")
        if self.transfer_grace_seconds < 0:
            raise ValueError("transfer_grace_seconds cannot be negative")
        object.__setattr__(self, "hard_deadline_at", _require_utc(self.hard_deadline_at, "hard_deadline_at"))

    @classmethod
    def from_now(
        cls,
        *,
        now: datetime,
        execution_timeout_seconds: int,
        startup_grace_seconds: int,
        transfer_grace_seconds: int = 120,
    ) -> "JobDeadline":
        utc_now = _require_utc(now, "now")
        total = execution_timeout_seconds + startup_grace_seconds + transfer_grace_seconds
        return cls(
            execution_timeout_seconds=execution_timeout_seconds,
            startup_grace_seconds=startup_grace_seconds,
            transfer_grace_seconds=transfer_grace_seconds,
            hard_deadline_at=utc_now + timedelta(seconds=total),
        )

    @property
    def total_window_seconds(self) -> int:
        return self.execution_timeout_seconds + self.startup_grace_seconds + self.transfer_grace_seconds

    def pod_stop_at_rfc3339(self) -> str:
        """RFC 3339 UTC timestamp for RunPod REST v2 ``CreatePodRequest.stopAt``."""
        return self.hard_deadline_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def serverless_policy(self) -> dict[str, int]:
        """RunPod Serverless v2 per-job executionTimeout and queue TTL in milliseconds."""
        return {
            "executionTimeout": (self.execution_timeout_seconds + self.transfer_grace_seconds) * 1000,
            "ttl": self.total_window_seconds * 1000,
        }

    def validate_transfer_lifetime(
        self,
        *,
        presign_seconds: int,
        request_timeout_seconds: float,
        lane: WorkloadLane,
    ) -> None:
        if request_timeout_seconds <= 0 or not math.isfinite(request_timeout_seconds):
            raise TransferLifetimeError("The provider request timeout must be positive and finite")
        if lane == WorkloadLane.CUDA_BATCH_SERVERLESS and self.total_window_seconds > MAX_SERVERLESS_TTL_SECONDS:
            raise TransferLifetimeError("The Serverless queue and execution window exceeds its maximum TTL")
        required = self.total_window_seconds + 3 * math.ceil(request_timeout_seconds) + SIGNED_URL_CLOCK_MARGIN_SECONDS
        if presign_seconds > MAX_S3_PRESIGN_SECONDS:
            raise TransferLifetimeError("The artifact presign lifetime exceeds the S3 signing limit")
        if presign_seconds < required:
            raise TransferLifetimeError(
                f"The {presign_seconds}-second artifact grants cannot cover the {required}-second transfer window"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_timeout_seconds": self.execution_timeout_seconds,
            "startup_grace_seconds": self.startup_grace_seconds,
            "transfer_grace_seconds": self.transfer_grace_seconds,
            "hard_deadline_at": self.pod_stop_at_rfc3339(),
        }


@dataclass(frozen=True)
class ApprovalGrant:
    """Explicit bounded approval required before any paid GPU execution."""

    approval_id: str
    approved_by: str
    approved_at: datetime
    expires_at: datetime
    max_cost_usd: Decimal
    allowed_lanes: frozenset[WorkloadLane]
    revoked: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.approval_id.strip():
            raise ValueError("approval.approval_id is required")
        if not self.approved_by.strip():
            raise ValueError("approval.approved_by is required")
        approved_at = _require_utc(self.approved_at, "approved_at")
        expires_at = _require_utc(self.expires_at, "expires_at")
        object.__setattr__(self, "approved_at", approved_at)
        object.__setattr__(self, "expires_at", expires_at)
        if not self.max_cost_usd.is_finite() or self.max_cost_usd <= 0:
            raise ValueError("approval.max_cost_usd must be finite and positive")


@dataclass(frozen=True)
class PermissionEnvelope:
    """Default-deny permission envelope; paid execution is forbidden without explicit approval."""

    allow_paid_execution: bool = False
    approval: ApprovalGrant | None = None
    declared_provider_scopes: frozenset[str] | None = None
    network_access: bool = False
    read_only: bool = False

    def public_summary(self) -> dict[str, Any]:
        """Credential-free summary safe for durable receipts."""
        return {
            "allow_paid_execution": self.allow_paid_execution,
            "approval_id": self.approval.approval_id if self.approval else "",
            "approved_by": self.approval.approved_by if self.approval else "",
            "allowed_lanes": sorted(lane.value for lane in self.approval.allowed_lanes) if self.approval else [],
            "network_access": self.network_access,
            "read_only": self.read_only,
        }


@dataclass(frozen=True)
class CostEnvelope:
    """Explicit per-job cost cap and worst-case estimate."""

    max_usd: Decimal
    quoted_rate_usd: Decimal
    rate_unit: Literal["per_hour", "per_second"]
    estimated_max_usd: Decimal

    def __post_init__(self) -> None:
        for name in ("max_usd", "quoted_rate_usd", "estimated_max_usd"):
            val = getattr(self, name)
            if not isinstance(val, Decimal) or not val.is_finite() or val < 0:
                raise ValueError(f"cost.{name} must be a non-negative finite Decimal")
        if self.max_usd <= 0:
            raise ValueError("cost.max_usd must be positive")

    @classmethod
    def for_pod(
        cls,
        *,
        max_usd: Decimal,
        quoted_hourly_usd: Decimal,
        total_window_seconds: int,
    ) -> "CostEnvelope":
        est = ((quoted_hourly_usd / Decimal(3600)) * Decimal(max(total_window_seconds, 0))).quantize(
            Decimal("0.000001")
        )
        return cls(
            max_usd=max_usd,
            quoted_rate_usd=quoted_hourly_usd,
            rate_unit="per_hour",
            estimated_max_usd=est,
        )

    @classmethod
    def for_serverless(
        cls,
        *,
        max_usd: Decimal,
        quoted_per_second_usd: Decimal,
        execution_timeout_seconds: int,
    ) -> "CostEnvelope":
        est = (quoted_per_second_usd * Decimal(max(execution_timeout_seconds, 0))).quantize(Decimal("0.000001"))
        return cls(
            max_usd=max_usd,
            quoted_rate_usd=quoted_per_second_usd,
            rate_unit="per_second",
            estimated_max_usd=est,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "max_usd": str(self.max_usd),
            "quoted_rate_usd": str(self.quoted_rate_usd),
            "rate_unit": self.rate_unit,
            "estimated_max_usd": str(self.estimated_max_usd),
        }


@dataclass(frozen=True)
class OutputRef:
    name: str
    artifact_key: str
    payload_digest: str
    byte_length: int
    media_type: str = "application/octet-stream"
    version_id: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.artifact_key.strip():
            raise ValueError("OutputRef requires non-empty name and artifact_key")
        if not is_sha256_digest(self.payload_digest):
            raise ValueError("OutputRef.payload_digest must be a sha256 digest")
        if self.byte_length <= 0:
            raise ValueError("OutputRef.byte_length must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "artifact_key": self.artifact_key,
            "payload_digest": self.payload_digest,
            "byte_length": self.byte_length,
            "media_type": self.media_type,
            "version_id": self.version_id,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "OutputRef":
        return cls(
            name=str(raw["name"]),
            artifact_key=str(raw["artifact_key"]),
            payload_digest=str(raw["payload_digest"]),
            byte_length=int(raw["byte_length"]),
            media_type=str(raw.get("media_type") or "application/octet-stream"),
            version_id=str(raw.get("version_id") or ""),
        )


@dataclass(frozen=True)
class LogRef:
    source: Literal[
        "control_plane",
        "worker_stdout",
        "worker_stderr",
        "runpod_pod_logs",
        "runpod_serverless_worker_logs",
    ]
    ref: str
    digest: str = ""
    truncated: bool = False

    def __post_init__(self) -> None:
        if not self.ref.strip():
            raise ValueError("LogRef.ref must be non-empty")
        if self.digest and not is_sha256_digest(self.digest):
            raise ValueError("LogRef.digest must be a sha256 digest")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "ref": self.ref,
            "digest": self.digest,
            "truncated": self.truncated,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "LogRef":
        return cls(
            source=raw["source"],
            ref=str(raw["ref"]),
            digest=str(raw.get("digest") or ""),
            truncated=bool(raw.get("truncated", False)),
        )


@dataclass(frozen=True)
class ObservedRelease:
    """Truthful proof of whether paid GPU compute has been released."""

    state: Literal["not_allocated", "released_confirmed", "release_pending", "release_unknown"]
    provider_id: str = ""
    verification_method: str = ""
    observed_at: datetime | None = None
    final_provider_status: str = ""
    detail: str = ""

    @property
    def is_released(self) -> bool:
        return self.state in ("not_allocated", "released_confirmed")

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "provider_id": self.provider_id,
            "verification_method": self.verification_method,
            "observed_at": (
                self.observed_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                if self.observed_at is not None
                else None
            ),
            "final_provider_status": self.final_provider_status,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ObservedRelease":
        raw_ts = raw.get("observed_at")
        observed_at = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")) if isinstance(raw_ts, str) else None
        return cls(
            state=raw["state"],
            provider_id=str(raw.get("provider_id") or ""),
            verification_method=str(raw.get("verification_method") or ""),
            observed_at=observed_at,
            final_provider_status=str(raw.get("final_provider_status") or ""),
            detail=str(raw.get("detail") or ""),
        )


@dataclass(frozen=True)
class BoundedGpuJobSpec:
    """Complete typed specification for one bounded RunPod GPU job."""

    identity: JobIdentity
    input_source: InputSourceRevision
    image: PinnedImageDigest
    gpu: GpuRequirement
    deadline: JobDeadline
    cost: CostEnvelope
    permission: PermissionEnvelope = PermissionEnvelope()
    endpoint_id: str = ""
    command: tuple[str, ...] = ()
    worker_payload: Mapping[str, Any] = ()  # type: ignore[assignment]
    env: Mapping[str, str] = ()  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.gpu.lane == WorkloadLane.CUDA_BATCH_SERVERLESS and not self.endpoint_id.strip():
            raise ValueError("CUDA/ML batch Serverless spec requires endpoint_id")
        if self.worker_payload == ():
            object.__setattr__(self, "worker_payload", {})
        if self.env == ():
            object.__setattr__(self, "env", {})
        for key in self.env:
            upper = key.upper()
            if any(marker in upper for marker in ("API_KEY", "SECRET", "PASSWORD", "TOKEN")):
                raise ValueError(f"Spec env must not embed credential key {key!r}; use RunPod secrets")


@dataclass(frozen=True)
class AdmittedBoundedJob:
    """Proof that ``spec`` cleared default-deny, budget, scope, and lifetime admission."""

    spec: BoundedGpuJobSpec
    admitted_at: datetime
    effective_cost_cap_usd: Decimal


def _check_approval_grant(spec: BoundedGpuJobSpec, utc_now: datetime) -> ApprovalGrant:
    perm = spec.permission
    if perm.read_only:
        raise AdmissionDeniedError(
            "read_only_view_forbids_paid_execution",
            "Read-only result viewing cannot admit or start a paid GPU job",
        )
    if not perm.allow_paid_execution or perm.approval is None:
        raise AdmissionDeniedError(
            "approval_required",
            "Paid RunPod GPU execution is denied by default without explicit approval",
        )
    approval = perm.approval
    if approval.revoked:
        raise AdmissionDeniedError("approval_revoked", f"Approval {approval.approval_id} has been revoked")
    if approval.expires_at <= utc_now:
        raise AdmissionDeniedError("approval_expired", f"Approval {approval.approval_id} has expired")
    if spec.gpu.lane not in approval.allowed_lanes:
        raise AdmissionDeniedError(
            "lane_not_approved",
            f"Approval {approval.approval_id} does not permit lane {spec.gpu.lane.value}",
        )
    return approval


def _check_budget_and_scopes(
    spec: BoundedGpuJobSpec,
    approval: ApprovalGrant,
    *,
    operator_max_job_usd: Decimal,
    operator_monthly_remaining_usd: Decimal,
) -> Decimal:
    if spec.permission.declared_provider_scopes is not None:
        missing = sorted(spec.gpu.required_provider_scopes - spec.permission.declared_provider_scopes)
        if missing:
            raise AdmissionDeniedError(
                "missing_provider_scope",
                f"Configured token is missing required RunPod v2 scope(s): {', '.join(missing)}",
            )
    if spec.cost.quoted_rate_usd <= 0:
        raise PricingUnavailable("Paid GPU execution requires a positive pricing quote")
    effective_cap = min(
        spec.cost.max_usd,
        approval.max_cost_usd,
        operator_max_job_usd,
        max(operator_monthly_remaining_usd, Decimal("0")),
    )
    if spec.cost.estimated_max_usd > effective_cap:
        raise BudgetExceeded(
            f"estimated max cost ${spec.cost.estimated_max_usd:.6f} exceeds bounded cap ${effective_cap:.6f}"
        )
    return effective_cap


def authorize_bounded_job(
    spec: BoundedGpuJobSpec,
    *,
    now: datetime,
    operator_max_job_usd: Decimal = Decimal("5.00"),
    operator_monthly_remaining_usd: Decimal = Decimal("50.00"),
    presign_seconds: int | None = None,
    request_timeout_seconds: float = 30.0,
) -> AdmittedBoundedJob:
    """Pure default-deny admission gate. Refuses before any provider I/O."""
    utc_now = _require_utc(now, "now")
    approval = _check_approval_grant(spec, utc_now)
    effective_cap = _check_budget_and_scopes(
        spec,
        approval,
        operator_max_job_usd=operator_max_job_usd,
        operator_monthly_remaining_usd=operator_monthly_remaining_usd,
    )
    if presign_seconds is not None:
        spec.deadline.validate_transfer_lifetime(
            presign_seconds=presign_seconds,
            request_timeout_seconds=request_timeout_seconds,
            lane=spec.gpu.lane,
        )
    return AdmittedBoundedJob(spec=spec, admitted_at=utc_now, effective_cost_cap_usd=effective_cap)


@dataclass(frozen=True)
class BoundedGpuJobReceipt:
    """Content-addressed, credential-free receipt for a bounded GPU job lifecycle."""

    schema_version: str
    identity: dict[str, str]
    lane: str
    input_source: dict[str, str]
    image: dict[str, str]
    gpu_requirement: dict[str, Any]
    deadline: dict[str, Any]
    cost_envelope: dict[str, str]
    cost_observed_usd: Decimal | None
    cost_source: Literal["observed", "unsettled", "zero_not_allocated"]
    permission_summary: dict[str, Any]
    state: Literal["denied", "queued", "running", "succeeded", "failed", "canceled", "unknown_outcome"]
    provider_id: str
    error_code: str
    error: str
    missing_scope: str
    qualification: QualificationVerdict | None
    outputs: tuple[OutputRef, ...]
    logs: tuple[LogRef, ...]
    release: ObservedRelease
    reconciliation_attempts: int
    receipt_hash: str = ""

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "identity": self.identity,
            "lane": self.lane,
            "input_source": self.input_source,
            "image": self.image,
            "gpu_requirement": self.gpu_requirement,
            "deadline": self.deadline,
            "cost_envelope": self.cost_envelope,
            "cost_observed_usd": None if self.cost_observed_usd is None else str(self.cost_observed_usd),
            "cost_source": self.cost_source,
            "permission_summary": self.permission_summary,
            "state": self.state,
            "provider_id": self.provider_id,
            "error_code": self.error_code,
            "error": self.error,
            "missing_scope": self.missing_scope,
            "qualification": self.qualification.to_dict() if self.qualification else None,
            "outputs": [o.to_dict() for o in self.outputs],
            "logs": [log.to_dict() for log in self.logs],
            "release": self.release.to_dict(),
            "reconciliation_attempts": self.reconciliation_attempts,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.canonical_payload(), "receipt_hash": self.receipt_hash}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BoundedGpuJobReceipt":
        cost_raw = raw.get("cost_observed_usd")
        qual_raw = raw.get("qualification")
        return cls(
            schema_version=str(raw["schema_version"]),
            identity=dict(raw["identity"]),
            lane=str(raw["lane"]),
            input_source=dict(raw["input_source"]),
            image=dict(raw["image"]),
            gpu_requirement=dict(raw["gpu_requirement"]),
            deadline=dict(raw["deadline"]),
            cost_envelope=dict(raw["cost_envelope"]),
            cost_observed_usd=None if cost_raw is None else Decimal(str(cost_raw)),
            cost_source=raw["cost_source"],
            permission_summary=dict(raw["permission_summary"]),
            state=raw["state"],
            provider_id=str(raw.get("provider_id") or ""),
            error_code=str(raw.get("error_code") or ""),
            error=str(raw.get("error") or ""),
            missing_scope=str(raw.get("missing_scope") or ""),
            qualification=QualificationVerdict.from_dict(qual_raw) if isinstance(qual_raw, Mapping) else None,
            outputs=tuple(OutputRef.from_dict(item) for item in (raw.get("outputs") or ())),
            logs=tuple(LogRef.from_dict(item) for item in (raw.get("logs") or ())),
            release=ObservedRelease.from_dict(raw["release"]),
            reconciliation_attempts=int(raw.get("reconciliation_attempts", 0)),
            receipt_hash=str(raw.get("receipt_hash") or ""),
        )


def compute_receipt_hash(receipt: BoundedGpuJobReceipt) -> str:
    encoded = json.dumps(receipt.canonical_payload(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def stamp_receipt(receipt: BoundedGpuJobReceipt) -> BoundedGpuJobReceipt:
    return replace(receipt, receipt_hash=compute_receipt_hash(receipt))


def verify_receipt_hash(receipt: BoundedGpuJobReceipt) -> bool:
    return bool(receipt.receipt_hash) and receipt.receipt_hash == compute_receipt_hash(receipt)


def view_result(receipt: BoundedGpuJobReceipt) -> dict[str, Any]:
    """Strictly read-only result view: holds no transport client and triggers zero paid operations."""
    return {
        "schema_version": receipt.schema_version,
        "job_id": receipt.identity["job_id"],
        "operation_id": receipt.identity["operation_id"],
        "lane": receipt.lane,
        "state": receipt.state,
        "provider_id": receipt.provider_id,
        "outputs": [o.to_dict() for o in receipt.outputs],
        "logs": [log.to_dict() for log in receipt.logs],
        "qualification": receipt.qualification.to_dict() if receipt.qualification else None,
        "release": receipt.release.to_dict(),
        "cost_observed_usd": None if receipt.cost_observed_usd is None else str(receipt.cost_observed_usd),
        "cost_source": receipt.cost_source,
        "error_code": receipt.error_code,
        "error": receipt.error,
        "missing_scope": receipt.missing_scope,
        "receipt_hash": receipt.receipt_hash,
        "receipt_hash_valid": verify_receipt_hash(receipt),
    }


def build_pod_create_payload(admitted: AdmittedBoundedJob) -> dict[str, Any]:
    """Build a RunPod REST API v2 ``POST /v2/pods`` CreatePodRequest body."""
    spec = admitted.spec
    gpu_block: dict[str, Any] = {"id": spec.gpu.gpu_type_id, "count": spec.gpu.gpu_count}
    if spec.gpu.min_cuda_version:
        gpu_block["minCudaVersion"] = spec.gpu.min_cuda_version
    elif spec.gpu.allowed_cuda_versions:
        gpu_block["allowedCudaVersions"] = list(spec.gpu.allowed_cuda_versions)
    env = dict(spec.env)
    env.setdefault("NVIDIA_DRIVER_CAPABILITIES", ",".join(spec.gpu.required_driver_capabilities))
    env.setdefault("THEOREM_GPU_JOB_ID", spec.identity.job_id)
    env.setdefault("THEOREM_GPU_ATTEMPT_ID", spec.identity.attempt_id)
    env.setdefault("THEOREM_INPUT_REVISION", spec.input_source.revision)
    payload: dict[str, Any] = {
        "name": spec.identity.provider_name,
        "image": spec.image.reference,
        "cloud": spec.gpu.pod_cloud,
        "gpu": gpu_block,
        "disk": spec.gpu.pod_disk_gb,
        "stopAt": spec.deadline.pod_stop_at_rfc3339(),
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
        "env": env,
    }
    if spec.gpu.pod_ports:
        payload["ports"] = list(spec.gpu.pod_ports)
    if spec.command:
        payload["cmd"] = list(spec.command)
    if spec.image.registry_auth_id:
        payload["registry"] = spec.image.registry_auth_id
    if spec.gpu.network_volume_id:
        payload["mounts"] = {"network": {"id": spec.gpu.network_volume_id, "path": "/workspace"}}
    return payload


def build_serverless_endpoint_payload(admitted: AdmittedBoundedJob, *, name: str) -> dict[str, Any]:
    """Build a RunPod REST API v2 ``POST /v2/serverless`` CreateEndpointRequest body."""
    spec = admitted.spec
    assert spec.gpu.serverless_scaling is not None
    gpu_block: dict[str, Any] = {"pools": list(spec.gpu.gpu_pools), "count": spec.gpu.gpu_count}
    if spec.gpu.min_cuda_version:
        gpu_block["minCudaVersion"] = spec.gpu.min_cuda_version
    elif spec.gpu.allowed_cuda_versions:
        gpu_block["allowedCudaVersions"] = list(spec.gpu.allowed_cuda_versions)
    body: dict[str, Any] = {
        "name": name,
        "image": spec.image.reference,
        "type": "QUEUE",
        "gpu": gpu_block,
        "workers": spec.gpu.serverless_scaling.to_runpod_v2_workers(),
        "timeout": (spec.deadline.execution_timeout_seconds + spec.deadline.transfer_grace_seconds) * 1000,
    }
    if spec.image.registry_auth_id:
        body["registry"] = spec.image.registry_auth_id
    return body


def _parse_outputs(raw_outputs: Any) -> tuple[OutputRef, ...]:
    if isinstance(raw_outputs, Mapping):
        if "artifact_key" in raw_outputs and "payload_digest" in raw_outputs:
            size = int(raw_outputs.get("byte_length") or raw_outputs.get("bytes") or 0)
            return (
                OutputRef(
                    name=str(raw_outputs.get("name") or "result"),
                    artifact_key=str(raw_outputs["artifact_key"]),
                    payload_digest=str(raw_outputs["payload_digest"]),
                    byte_length=size,
                    media_type=str(raw_outputs.get("media_type") or "application/gzip"),
                    version_id=str(raw_outputs.get("version_id") or ""),
                ),
            )
    if isinstance(raw_outputs, list):
        return tuple(OutputRef.from_dict(item) for item in raw_outputs if isinstance(item, Mapping))
    return ()


def _pod_accrued_cost(state: Mapping[str, Any], elapsed_seconds: float, quoted_hourly: Decimal) -> Decimal:
    raw = state.get("cost")
    hourly = Decimal(str(raw)) if type(raw) in (int, float) and Decimal(str(raw)) > 0 else quoted_hourly
    return ((hourly / Decimal(3600)) * Decimal(str(max(elapsed_seconds, 0.0)))).quantize(Decimal("0.000001"))


class BoundedGpuJobAdapter:
    """Reusable scoped RunPod v2 lifecycle adapter wrapping existing pod/serverless clients."""

    def __init__(
        self,
        *,
        pod_client: RunpodPodClient | None = None,
        serverless_client: RunpodServerlessClient | None = None,
        clock: Callable[[], float] | None = None,
        utc_now: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        poll_interval_seconds: float = 2.0,
    ) -> None:
        self.pod_client = pod_client
        self.serverless_client = serverless_client
        self._clock = clock or monotonic
        self._utc_now = utc_now or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep_fn or sleep
        self.poll_interval_seconds = max(poll_interval_seconds, 0.1)

    def admit(
        self,
        spec: BoundedGpuJobSpec,
        *,
        now: datetime | None = None,
        operator_max_job_usd: Decimal = Decimal("5.00"),
        operator_monthly_remaining_usd: Decimal = Decimal("50.00"),
        presign_seconds: int | None = None,
        request_timeout_seconds: float = 30.0,
    ) -> AdmittedBoundedJob:
        return authorize_bounded_job(
            spec,
            now=now or self._utc_now(),
            operator_max_job_usd=operator_max_job_usd,
            operator_monthly_remaining_usd=operator_monthly_remaining_usd,
            presign_seconds=presign_seconds,
            request_timeout_seconds=request_timeout_seconds,
        )

    def _make_receipt(
        self,
        admitted: AdmittedBoundedJob,
        *,
        state: Literal["denied", "queued", "running", "succeeded", "failed", "canceled", "unknown_outcome"],
        release: ObservedRelease,
        cost_source: Literal["observed", "unsettled", "zero_not_allocated"],
        cost_observed_usd: Decimal | None = None,
        provider_id: str = "",
        error_code: str = "",
        error: str = "",
        missing_scope: str = "",
        qualification: QualificationVerdict | None = None,
        outputs: tuple[OutputRef, ...] = (),
        logs: tuple[LogRef, ...] = (),
        reconciliation_attempts: int = 0,
    ) -> BoundedGpuJobReceipt:
        spec = admitted.spec
        return stamp_receipt(
            BoundedGpuJobReceipt(
                schema_version=RECEIPT_SCHEMA_VERSION,
                identity=spec.identity.to_dict(),
                lane=spec.gpu.lane.value,
                input_source=spec.input_source.to_dict(),
                image=spec.image.to_dict(),
                gpu_requirement=spec.gpu.to_dict(),
                deadline=spec.deadline.to_dict(),
                cost_envelope=spec.cost.to_dict(),
                cost_observed_usd=cost_observed_usd,
                cost_source=cost_source,
                permission_summary=spec.permission.public_summary(),
                state=state,
                provider_id=provider_id,
                error_code=error_code,
                error=error,
                missing_scope=missing_scope,
                qualification=qualification,
                outputs=outputs,
                logs=logs,
                release=release,
                reconciliation_attempts=reconciliation_attempts,
            )
        )

    def execute(
        self,
        admitted: AdmittedBoundedJob,
        *,
        canceled: Callable[[], bool] | None = None,
        verify_endpoint_scaling: bool = False,
        verify_pod_delete_get: bool = False,
        pod_outcome_loader: Callable[[str, Mapping[str, Any]], Mapping[str, Any] | None] | None = None,
        on_provider_id: Callable[[str], None] | None = None,
    ) -> BoundedGpuJobReceipt:
        if canceled is not None and canceled():
            return self._make_receipt(
                admitted,
                state="canceled",
                cost_source="zero_not_allocated",
                cost_observed_usd=Decimal("0"),
                release=ObservedRelease(
                    state="not_allocated",
                    verification_method="canceled_before_submit",
                    observed_at=self._utc_now(),
                ),
            )
        if admitted.spec.gpu.lane == WorkloadLane.CUDA_BATCH_SERVERLESS:
            return self._execute_serverless(
                admitted,
                canceled=canceled,
                verify_endpoint_scaling=verify_endpoint_scaling,
                on_provider_id=on_provider_id,
            )
        return self._execute_pod(
            admitted,
            canceled=canceled,
            verify_pod_delete_get=verify_pod_delete_get,
            pod_outcome_loader=pod_outcome_loader,
            on_provider_id=on_provider_id,
        )

    def _terminate_pod_release(
        self,
        pod_id: str,
        *,
        verify_get: bool = False,
    ) -> tuple[ObservedRelease, str]:
        assert self.pod_client is not None
        try:
            obs = self.pod_client.terminate_and_observe(pod_id, verify_get=verify_get)
        except RunpodPodApiError as exc:
            return (
                ObservedRelease(
                    state="release_pending",
                    provider_id=pod_id,
                    verification_method="reconciliation_unauthorized" if exc.is_auth_refusal else "release_failed",
                    observed_at=self._utc_now(),
                    detail=exc.detail or str(exc),
                ),
                exc.missing_scope,
            )
        return (
            ObservedRelease(
                state="released_confirmed" if obs["released"] else "release_pending",
                provider_id=pod_id,
                verification_method=str(obs["verification"]),
                observed_at=self._utc_now(),
                final_provider_status=str(obs["status"]),
            ),
            "",
        )

    def _reconcile_lost_pod_create(
        self,
        admitted: AdmittedBoundedJob,
        *,
        on_provider_id: Callable[[str], None] | None = None,
    ) -> BoundedGpuJobReceipt:
        assert self.pod_client is not None
        name = admitted.spec.identity.provider_name
        try:
            found = self.pod_client.find_owned_pod(name)
        except RunpodPodApiError as exc:
            code = "reconciliation_unauthorized" if exc.is_auth_refusal else "pod_create_outcome_unknown"
            return self._make_receipt(
                admitted,
                state="unknown_outcome",
                cost_source="unsettled",
                error_code=code,
                error=exc.detail or str(exc),
                missing_scope=exc.missing_scope,
                release=ObservedRelease(
                    state="release_unknown",
                    verification_method="reconciliation_unauthorized" if exc.is_auth_refusal else "unknown_submission",
                    observed_at=self._utc_now(),
                    detail=exc.detail or str(exc),
                ),
                reconciliation_attempts=1,
            )
        if found is None:
            return self._make_receipt(
                admitted,
                state="unknown_outcome",
                cost_source="unsettled",
                error_code="pod_create_outcome_unknown",
                error="Lost Pod create response; empty listing cannot confirm absence of allocation",
                release=ObservedRelease(
                    state="release_unknown",
                    verification_method="unknown_submission",
                    observed_at=self._utc_now(),
                ),
                reconciliation_attempts=1,
            )
        pod_id = str(found["id"])
        if on_provider_id is not None:
            on_provider_id(pod_id)
        release, missing_scope = self._terminate_pod_release(pod_id)
        logs = (LogRef(source="runpod_pod_logs", ref=self.pod_client.logs_url(pod_id)),)
        return self._make_receipt(
            admitted,
            state="failed",
            provider_id=pod_id,
            cost_source="unsettled",
            error_code="create_outcome_reconciled_terminated",
            error="Recovered orphaned Pod from lost create reply and requested termination",
            missing_scope=missing_scope,
            logs=logs,
            release=release,
            reconciliation_attempts=1,
        )

    def _poll_pod_until_stop(
        self,
        admitted: AdmittedBoundedJob,
        pod_id: str,
        *,
        started_monotonic: float,
        canceled: Callable[[], bool] | None,
    ) -> tuple[str, dict[str, Any], str]:
        assert self.pod_client is not None
        deadline_monotonic = started_monotonic + admitted.spec.deadline.total_window_seconds
        seen: dict[str, Any] = {}
        while True:
            if canceled is not None and canceled():
                return "canceled", seen, ""
            state = self.pod_client.get(pod_id)
            seen.update(state)
            status = str(state.get("status") or "").upper()
            if status in RunpodPodClient.TERMINAL_STATUSES:
                return ("terminal", seen, "")
            now = self._clock()
            elapsed = now - started_monotonic
            accrued = _pod_accrued_cost(seen, elapsed, admitted.spec.cost.quoted_rate_usd)
            if accrued >= admitted.effective_cost_cap_usd:
                return "cost_cap_exceeded", seen, f"Accrued Pod spend ${accrued:.6f} reached cap ${admitted.effective_cost_cap_usd:.6f}"
            if now >= deadline_monotonic:
                return "deadline_exceeded", seen, f"Pod {pod_id} exceeded bounded deadline"
            self._sleep(self.poll_interval_seconds)

    def _finalize_with_qualification(
        self,
        admitted: AdmittedBoundedJob,
        *,
        provider_id: str,
        release: ObservedRelease,
        cost_usd: Decimal | None,
        cost_source: Literal["observed", "unsettled", "zero_not_allocated"],
        outputs: tuple[OutputRef, ...],
        logs: tuple[LogRef, ...],
        qual_raw: Any,
    ) -> BoundedGpuJobReceipt:
        verdict = (
            qualify_gpu_evidence(admitted.spec.gpu, DriverQualificationEvidence.from_mapping(qual_raw))
            if isinstance(qual_raw, Mapping)
            else None
        )
        if verdict is not None and not verdict.qualified:
            return self._make_receipt(
                admitted,
                state="failed",
                provider_id=provider_id,
                cost_source=cost_source,
                cost_observed_usd=cost_usd,
                error_code="gpu_qualification_failed",
                error="; ".join(verdict.failed_checks),
                qualification=verdict,
                outputs=outputs,
                logs=logs,
                release=release,
            )
        return self._make_receipt(
            admitted,
            state="succeeded",
            provider_id=provider_id,
            cost_source=cost_source,
            cost_observed_usd=cost_usd,
            qualification=verdict,
            outputs=outputs,
            logs=logs,
            release=release,
        )

    def _create_pod_or_receipt(
        self,
        admitted: AdmittedBoundedJob,
        *,
        on_provider_id: Callable[[str], None] | None,
    ) -> tuple[str | None, BoundedGpuJobReceipt | None]:
        assert self.pod_client is not None
        try:
            created = self.pod_client.create(build_pod_create_payload(admitted))
            return created.pod_id, None
        except RunpodPodApiError as exc:
            if exc.is_pre_allocation_refusal:
                return None, self._make_receipt(
                    admitted,
                    state="failed",
                    cost_source="zero_not_allocated",
                    cost_observed_usd=Decimal("0"),
                    error_code="provider_unauthorized" if exc.is_auth_refusal else "provider_request_refused",
                    error=exc.detail or str(exc),
                    missing_scope=exc.missing_scope,
                    release=ObservedRelease(
                        state="not_allocated",
                        verification_method="provider_declined_before_allocation",
                        observed_at=self._utc_now(),
                        detail=exc.detail or str(exc),
                    ),
                )
            return None, self._reconcile_lost_pod_create(admitted, on_provider_id=on_provider_id)

    def _execute_pod(
        self,
        admitted: AdmittedBoundedJob,
        *,
        canceled: Callable[[], bool] | None,
        verify_pod_delete_get: bool,
        pod_outcome_loader: Callable[[str, Mapping[str, Any]], Mapping[str, Any] | None] | None,
        on_provider_id: Callable[[str], None] | None,
    ) -> BoundedGpuJobReceipt:
        if self.pod_client is None:
            raise ValueError("BoundedGpuJobAdapter requires pod_client for interactive_gpu_pod")
        started = self._clock()
        pod_id, early_receipt = self._create_pod_or_receipt(admitted, on_provider_id=on_provider_id)
        if early_receipt is not None or pod_id is None:
            assert early_receipt is not None
            return early_receipt
        if on_provider_id is not None:
            on_provider_id(pod_id)
        logs = (LogRef(source="runpod_pod_logs", ref=self.pod_client.logs_url(pod_id)),)
        poll_err = ""
        try:
            reason, seen, detail = self._poll_pod_until_stop(
                admitted, pod_id, started_monotonic=started, canceled=canceled
            )
        except RunpodPodApiError as exc:
            reason, seen, detail, poll_err = "poll_error", {}, exc.detail or str(exc), exc.missing_scope

        release, release_scope = self._terminate_pod_release(pod_id, verify_get=verify_pod_delete_get)
        elapsed = self._clock() - started
        cost_usd = _pod_accrued_cost(seen, elapsed, admitted.spec.cost.quoted_rate_usd) if release.is_released else None
        cost_source: Literal["observed", "unsettled", "zero_not_allocated"] = "observed" if cost_usd is not None else "unsettled"

        if reason == "canceled":
            return self._make_receipt(
                admitted, state="canceled", provider_id=pod_id, cost_source=cost_source,
                cost_observed_usd=cost_usd, missing_scope=release_scope, logs=logs, release=release,
            )
        if reason in ("deadline_exceeded", "cost_cap_exceeded", "poll_error"):
            return self._make_receipt(
                admitted, state="failed", provider_id=pod_id, cost_source=cost_source,
                cost_observed_usd=cost_usd, error_code=reason, error=detail,
                missing_scope=poll_err or release_scope, logs=logs, release=release,
            )
        return self._finalize_pod_terminal(
            admitted, pod_id, seen, release, cost_usd, cost_source, logs, pod_outcome_loader
        )

    def _finalize_pod_terminal(
        self,
        admitted: AdmittedBoundedJob,
        pod_id: str,
        seen: Mapping[str, Any],
        release: ObservedRelease,
        cost_usd: Decimal | None,
        cost_source: Literal["observed", "unsettled", "zero_not_allocated"],
        logs: tuple[LogRef, ...],
        pod_outcome_loader: Callable[[str, Mapping[str, Any]], Mapping[str, Any] | None] | None,
    ) -> BoundedGpuJobReceipt:
        if str(seen.get("status") or "").upper() == "ERROR":
            return self._make_receipt(
                admitted, state="failed", provider_id=pod_id, cost_source=cost_source,
                cost_observed_usd=cost_usd, error_code="pod_runtime_error",
                error=f"RunPod Pod {pod_id} ended in ERROR", logs=logs, release=release,
            )
        outcome = pod_outcome_loader(pod_id, seen) if pod_outcome_loader is not None else None
        if isinstance(outcome, Mapping) and outcome.get("error"):
            return self._make_receipt(
                admitted, state="failed", provider_id=pod_id, cost_source=cost_source,
                cost_observed_usd=cost_usd,
                error_code=str(outcome.get("code") or "worker_error"),
                error=str(outcome["error"]), logs=logs, release=release,
            )
        outputs = _parse_outputs(outcome.get("outputs")) if isinstance(outcome, Mapping) else ()
        qual_raw = outcome.get("qualification") if isinstance(outcome, Mapping) else None
        return self._finalize_with_qualification(
            admitted, provider_id=pod_id, release=release, cost_usd=cost_usd,
            cost_source=cost_source, outputs=outputs, logs=logs, qual_raw=qual_raw,
        )

    def _check_serverless_scaling(self, admitted: AdmittedBoundedJob) -> BoundedGpuJobReceipt | None:
        if self.pod_client is None:
            raise ValueError("verify_endpoint_scaling requires pod_client pointed at https://api.runpod.io/v2")
        try:
            endpoint = self.pod_client.get_serverless_endpoint(admitted.spec.endpoint_id)
        except RunpodPodApiError as exc:
            return self._make_receipt(
                admitted,
                state="failed",
                cost_source="zero_not_allocated",
                cost_observed_usd=Decimal("0"),
                error_code="provider_unauthorized" if exc.is_auth_refusal else "endpoint_inspection_failed",
                error=exc.detail or str(exc),
                missing_scope=exc.missing_scope,
                release=ObservedRelease(
                    state="not_allocated",
                    verification_method="provider_declined_before_allocation",
                    observed_at=self._utc_now(),
                ),
            )
        assert admitted.spec.gpu.serverless_scaling is not None
        violation = admitted.spec.gpu.serverless_scaling.validate_observed_endpoint(endpoint)
        if violation is None:
            return None
        return self._make_receipt(
            admitted,
            state="denied",
            cost_source="zero_not_allocated",
            cost_observed_usd=Decimal("0"),
            error_code="serverless_scaling_bounds_exceeded",
            error=violation,
            release=ObservedRelease(
                state="not_allocated",
                verification_method="never_submitted",
                observed_at=self._utc_now(),
            ),
        )

    def _execute_serverless(
        self,
        admitted: AdmittedBoundedJob,
        *,
        canceled: Callable[[], bool] | None,
        verify_endpoint_scaling: bool,
        on_provider_id: Callable[[str], None] | None,
    ) -> BoundedGpuJobReceipt:
        if self.serverless_client is None:
            raise ValueError("BoundedGpuJobAdapter requires serverless_client for cuda_batch_serverless")
        if verify_endpoint_scaling:
            refusal = self._check_serverless_scaling(admitted)
            if refusal is not None:
                return refusal
        payload = {
            **dict(admitted.spec.worker_payload),
            "job_id": admitted.spec.identity.job_id,
            "attempt_id": admitted.spec.identity.attempt_id,
            "input_source": admitted.spec.input_source.to_dict(),
            "image_digest": admitted.spec.image.reference,
        }
        try:
            submitted = self.serverless_client.submit(payload, policy=admitted.spec.deadline.serverless_policy())
        except RunpodApiError as exc:
            if exc.is_auth_refusal or exc.is_pre_allocation_refusal:
                return self._make_receipt(
                    admitted,
                    state="failed",
                    cost_source="zero_not_allocated",
                    cost_observed_usd=Decimal("0"),
                    error_code="provider_unauthorized" if exc.is_auth_refusal else "provider_request_refused",
                    error=exc.detail or str(exc),
                    missing_scope=exc.missing_scope,
                    release=ObservedRelease(
                        state="not_allocated",
                        verification_method="provider_declined_before_allocation",
                        observed_at=self._utc_now(),
                    ),
                )
            return self._make_receipt(
                admitted,
                state="unknown_outcome",
                cost_source="unsettled",
                error_code="serverless_submit_outcome_unknown",
                error=str(exc),
                release=ObservedRelease(
                    state="release_unknown",
                    verification_method="unknown_submission",
                    observed_at=self._utc_now(),
                ),
            )
        remote_id = submitted.job_id
        if on_provider_id is not None:
            on_provider_id(remote_id)
        return self._poll_serverless(admitted, remote_id, canceled=canceled)

    def _cancel_serverless_job(self, remote_id: str) -> tuple[ObservedRelease, Mapping[str, Any]]:
        assert self.serverless_client is not None
        try:
            state = self.serverless_client.cancel(remote_id)
        except RunpodApiError as exc:
            return (
                ObservedRelease(
                    state="release_pending",
                    provider_id=remote_id,
                    verification_method="release_failed",
                    observed_at=self._utc_now(),
                    detail=str(exc),
                ),
                {},
            )
        status = str(state.get("status") or "").upper()
        confirmed = status in RunpodServerlessClient.FAILURE_STATUSES or status == RunpodServerlessClient.SUCCESS
        return (
            ObservedRelease(
                state="released_confirmed" if confirmed else "release_pending",
                provider_id=remote_id,
                verification_method="serverless_cancel_confirmed" if confirmed else "release_pending",
                observed_at=self._utc_now(),
                final_provider_status=status,
            ),
            state,
        )

    def _poll_serverless(
        self,
        admitted: AdmittedBoundedJob,
        remote_id: str,
        *,
        canceled: Callable[[], bool] | None,
    ) -> BoundedGpuJobReceipt:
        assert self.serverless_client is not None
        started = self._clock()
        deadline_monotonic = started + admitted.spec.deadline.total_window_seconds
        while True:
            if canceled is not None and canceled():
                release, cancel_state = self._cancel_serverless_job(remote_id)
                cost = cost_from_status(dict(cancel_state), price=admitted.spec.cost.quoted_rate_usd)
                return self._make_receipt(
                    admitted,
                    state="canceled",
                    provider_id=remote_id,
                    cost_observed_usd=cost,
                    cost_source="observed" if cost is not None else "unsettled",
                    release=release,
                )
            try:
                state = self.serverless_client.status(remote_id)
            except RunpodApiError as exc:
                return self._make_receipt(
                    admitted,
                    state="unknown_outcome",
                    provider_id=remote_id,
                    cost_source="unsettled",
                    error_code="serverless_status_unavailable",
                    error=str(exc),
                    missing_scope=exc.missing_scope,
                    release=ObservedRelease(
                        state="release_unknown",
                        provider_id=remote_id,
                        verification_method="unknown_submission",
                        observed_at=self._utc_now(),
                    ),
                )
            status = state["status"]
            if status == RunpodServerlessClient.SUCCESS or status in RunpodServerlessClient.FAILURE_STATUSES:
                return self._finalize_serverless_terminal(admitted, remote_id, state)
            if self._clock() >= deadline_monotonic:
                release, cancel_state = self._cancel_serverless_job(remote_id)
                cost = cost_from_status(dict(cancel_state), price=admitted.spec.cost.quoted_rate_usd)
                return self._make_receipt(
                    admitted,
                    state="failed",
                    provider_id=remote_id,
                    cost_observed_usd=cost,
                    cost_source="observed" if cost is not None else "unsettled",
                    error_code="deadline_exceeded",
                    error=f"RunPod Serverless job {remote_id} exceeded bounded deadline",
                    release=release,
                )
            self._sleep(self.poll_interval_seconds)

    def _serverless_worker_logs(self, endpoint_id: str, state: Mapping[str, Any]) -> tuple[LogRef, ...]:
        worker_id = state.get("workerId")
        if isinstance(worker_id, str) and worker_id and self.pod_client is not None:
            return (
                LogRef(
                    source="runpod_serverless_worker_logs",
                    ref=self.pod_client.serverless_worker_logs_url(endpoint_id, worker_id),
                ),
            )
        return ()

    def _finalize_serverless_terminal(
        self,
        admitted: AdmittedBoundedJob,
        remote_id: str,
        state: Mapping[str, Any],
    ) -> BoundedGpuJobReceipt:
        status = str(state["status"]).upper()
        cost = cost_from_status(dict(state), price=admitted.spec.cost.quoted_rate_usd)
        cost_source: Literal["observed", "unsettled", "zero_not_allocated"] = "observed" if cost is not None else "unsettled"
        logs = self._serverless_worker_logs(admitted.spec.endpoint_id, state)
        release = ObservedRelease(
            state="released_confirmed",
            provider_id=remote_id,
            verification_method="serverless_terminal_status",
            observed_at=self._utc_now(),
            final_provider_status=status,
        )
        if status != RunpodServerlessClient.SUCCESS:
            final_state: Literal["failed", "canceled"] = "canceled" if status == "CANCELLED" else "failed"
            return self._make_receipt(
                admitted, state=final_state, provider_id=remote_id, cost_observed_usd=cost,
                cost_source=cost_source,
                error_code="serverless_job_failed" if final_state == "failed" else "",
                error=str(state.get("error") or f"Serverless job ended as {status}") if final_state == "failed" else "",
                logs=logs, release=release,
            )
        envelope = state.get("output") if isinstance(state.get("output"), Mapping) else {}
        return self._finalize_with_qualification(
            admitted, provider_id=remote_id, release=release, cost_usd=cost,
            cost_source=cost_source, outputs=_parse_outputs(envelope.get("output")),
            logs=logs, qual_raw=envelope.get("qualification"),
        )

    def _reconcile_pod(
        self,
        admitted: AdmittedBoundedJob,
        receipt: BoundedGpuJobReceipt,
        attempts: int,
    ) -> BoundedGpuJobReceipt:
        if not receipt.provider_id:
            reconciled = self._reconcile_lost_pod_create(admitted)
            return stamp_receipt(replace(reconciled, reconciliation_attempts=attempts))
        release, missing_scope = self._terminate_pod_release(receipt.provider_id)
        return stamp_receipt(
            replace(
                receipt,
                release=release,
                missing_scope=missing_scope or receipt.missing_scope,
                reconciliation_attempts=attempts,
            )
        )

    def _reconcile_serverless(
        self,
        admitted: AdmittedBoundedJob,
        receipt: BoundedGpuJobReceipt,
        attempts: int,
    ) -> BoundedGpuJobReceipt:
        if not receipt.provider_id or self.serverless_client is None:
            return stamp_receipt(replace(receipt, reconciliation_attempts=attempts))
        try:
            state = self.serverless_client.status(receipt.provider_id)
        except RunpodApiError:
            return stamp_receipt(replace(receipt, reconciliation_attempts=attempts))
        if state["status"] == RunpodServerlessClient.SUCCESS or state["status"] in RunpodServerlessClient.FAILURE_STATUSES:
            done = self._finalize_serverless_terminal(admitted, receipt.provider_id, state)
            return stamp_receipt(replace(done, reconciliation_attempts=attempts))
        return stamp_receipt(replace(receipt, reconciliation_attempts=attempts))

    def reconcile(
        self,
        admitted: AdmittedBoundedJob,
        receipt: BoundedGpuJobReceipt,
    ) -> BoundedGpuJobReceipt:
        """Idempotently reconcile an unknown or release-pending receipt."""
        if receipt.release.is_released and receipt.state != "unknown_outcome":
            return receipt
        attempts = receipt.reconciliation_attempts + 1
        if admitted.spec.gpu.lane == WorkloadLane.INTERACTIVE_GPU_POD:
            return self._reconcile_pod(admitted, receipt, attempts)
        return self._reconcile_serverless(admitted, receipt, attempts)

    def cancel(
        self,
        admitted: AdmittedBoundedJob,
        *,
        provider_id: str = "",
        current_receipt: BoundedGpuJobReceipt | None = None,
    ) -> BoundedGpuJobReceipt:
        """Idempotently cancel an admitted or active bounded GPU job and observe release."""
        if current_receipt is not None and current_receipt.release.is_released:
            return stamp_receipt(replace(current_receipt, state="canceled"))
        effective_id = provider_id or (current_receipt.provider_id if current_receipt else "")
        if admitted.spec.gpu.lane == WorkloadLane.INTERACTIVE_GPU_POD:
            if not effective_id:
                reconciled = self._reconcile_lost_pod_create(admitted)
                return stamp_receipt(replace(reconciled, state="canceled"))
            release, missing_scope = self._terminate_pod_release(effective_id)
            logs = (
                (LogRef(source="runpod_pod_logs", ref=self.pod_client.logs_url(effective_id)),)
                if self.pod_client is not None
                else ()
            )
            return self._make_receipt(
                admitted, state="canceled", provider_id=effective_id, cost_source="unsettled",
                missing_scope=missing_scope, logs=logs, release=release,
            )
        if not effective_id or self.serverless_client is None:
            return self._make_receipt(
                admitted,
                state="canceled",
                provider_id=effective_id,
                cost_source="unsettled",
                release=ObservedRelease(
                    state="release_unknown",
                    provider_id=effective_id,
                    verification_method="unknown_submission",
                    observed_at=self._utc_now(),
                ),
            )
        release, cancel_state = self._cancel_serverless_job(effective_id)
        cost = cost_from_status(dict(cancel_state), price=admitted.spec.cost.quoted_rate_usd)
        return self._make_receipt(
            admitted,
            state="canceled",
            provider_id=effective_id,
            cost_observed_usd=cost,
            cost_source="observed" if cost is not None else "unsettled",
            release=release,
        )
