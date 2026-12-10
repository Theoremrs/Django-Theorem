"""Django owner seam bridging ``BoundedGpuJobAdapter`` to ``Job`` & ``ScientificAttempt``.

Reuses Django-Theorem's existing durable models (``Job``, ``ScientificAttempt``,
``ScientificBudgetGate``), tenant credit allowance, and shared RunPod spend caps
without introducing a duplicate orchestrator or database migration.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from apps.billing.credit import credit_allowance
from apps.orchestration import scientific, scientific_attempts
from apps.orchestration.gpu_jobs import (
    AdmittedBoundedJob,
    BoundedGpuJobAdapter,
    BoundedGpuJobReceipt,
    BoundedGpuJobSpec,
    ObservedRelease,
    WorkloadLane,
    authorize_bounded_job,
    stamp_receipt,
    verify_receipt_hash,
    view_result,
)
from apps.orchestration.models import Job, ScientificAttempt, ScientificBudgetGate
from apps.tenancy.models import Tenant

BOUNDED_GPU_OPERATION = scientific.BOUNDED_GPU_OPERATION


class BoundedJobConflictError(ValueError):
    """The operation_id is already bound to a different bounded GPU job request."""


def _spec_request_digest(spec: BoundedGpuJobSpec) -> str:
    payload = {
        "operation": BOUNDED_GPU_OPERATION,
        "lane": spec.gpu.lane.value,
        "input_source": spec.input_source.to_dict(),
        "image": spec.image.to_dict(),
        "gpu": spec.gpu.to_dict(),
        "deadline": spec.deadline.to_dict(),
        "cost": spec.cost.to_dict(),
        "endpoint_id": spec.endpoint_id,
        "command": list(spec.command),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "v1:sha256:" + hashlib.sha256(encoded).hexdigest()


def _remaining_monthly_operator_usd() -> Decimal:
    month_limit = scientific._usd_setting("RUNPOD_SCIENTIFIC_MONTHLY_USD")
    return max(month_limit - scientific.month_spend_usd(), Decimal("0"))


def _remaining_tenant_credit_usd(tenant_id: UUID, now: datetime) -> Decimal | None:
    allowance = credit_allowance(tenant_id, now.date())
    if allowance.limit_usd is None:
        return None
    return max(allowance.limit_usd - allowance.used_usd - scientific.reserved_usd(tenant_id), Decimal("0"))


def _effective_monthly_cap_usd(tenant_id: UUID, now: datetime) -> Decimal:
    remaining_month = _remaining_monthly_operator_usd()
    remaining_tenant = _remaining_tenant_credit_usd(tenant_id, now)
    if remaining_tenant is None:
        return remaining_month
    return min(remaining_month, remaining_tenant)


def admit_bounded_gpu_job(
    tenant_id: UUID,
    spec: BoundedGpuJobSpec,
    *,
    now: datetime | None = None,
    presign_seconds: int | None = None,
) -> tuple[Job, bool]:
    """Admit a bounded GPU job under the existing tenant + budget locks.

    Enforces default-deny approval, lane/API rules, pinned digest/input revision,
    operator per-job/monthly caps, and tenant period credit before persisting a ``Job``.
    """
    effective_now = now or timezone.now()
    digest = _spec_request_digest(spec)
    with transaction.atomic():
        Tenant.objects.select_for_update().get(id=tenant_id)
        existing = Job.objects.filter(
            tenant_id=tenant_id,
            operation_id=spec.identity.operation_id,
        ).first()
        if existing is not None:
            if existing.request_digest != digest:
                raise BoundedJobConflictError("operation_id is already bound to a different GPU job spec")
            return existing, True
        ScientificBudgetGate.objects.select_for_update().get_or_create(pk=1)
        operator_job_cap = scientific._usd_setting("RUNPOD_SCIENTIFIC_MAX_JOB_USD")
        remaining_cap = _effective_monthly_cap_usd(tenant_id, effective_now)
        admitted = authorize_bounded_job(
            spec,
            now=effective_now,
            operator_max_job_usd=operator_job_cap,
            operator_monthly_remaining_usd=remaining_cap,
            presign_seconds=presign_seconds,
            request_timeout_seconds=settings.RUNPOD_REQUEST_TIMEOUT_SECONDS,
        )
        job = Job.objects.create(
            tenant_id=tenant_id,
            operation=BOUNDED_GPU_OPERATION,
            operation_id=spec.identity.operation_id,
            request_digest=digest,
            input_payload_digest=spec.input_source.revision if spec.input_source.revision.startswith("sha256:") else "",
            estimated_cost_usd=spec.cost.estimated_max_usd,
            kwargs_json={
                "gpu_job": {
                    "lane": spec.gpu.lane.value,
                    "input_source": spec.input_source.to_dict(),
                    "image": spec.image.to_dict(),
                    "gpu": spec.gpu.to_dict(),
                    "deadline": spec.deadline.to_dict(),
                    "cost": spec.cost.to_dict(),
                    "permission": spec.permission.public_summary(),
                    "effective_cost_cap_usd": str(admitted.effective_cost_cap_usd),
                }
            },
        )
        return job, False


def _claim_bounded_attempt(job_id: UUID, spec: BoundedGpuJobSpec) -> tuple[Job, ScientificAttempt | None]:
    now = timezone.now()
    placement = (
        ScientificAttempt.Placement.POD
        if spec.gpu.lane == WorkloadLane.INTERACTIVE_GPU_POD
        else ScientificAttempt.Placement.SERVERLESS
    )
    quoted_hourly = spec.cost.quoted_rate_usd if placement == ScientificAttempt.Placement.POD else Decimal("0")
    quoted_per_second = str(spec.cost.quoted_rate_usd) if placement == ScientificAttempt.Placement.SERVERLESS else ""
    deadline_dt = now + timedelta(seconds=spec.deadline.total_window_seconds)
    with transaction.atomic():
        locked = Job.objects.select_for_update().get(pk=job_id)
        existing_attempt = ScientificAttempt.objects.filter(job_id=locked.pk).first()
        if locked.status != Job.Status.QUEUED or existing_attempt is not None:
            return locked, None
        locked.status = Job.Status.RUNNING
        locked.started_at = now
        locked.save(update_fields=["status", "started_at", "updated_at"])
        attempt = ScientificAttempt.objects.create(
            job=locked,
            placement=placement,
            endpoint_id=spec.endpoint_id if placement == ScientificAttempt.Placement.SERVERLESS else "",
            quoted_hourly_usd=quoted_hourly,
            quoted_per_second_usd=quoted_per_second,
            started_at=now,
            reconcile_after=deadline_dt,
            provider_deadline=deadline_dt,
        )
        return locked, attempt


def _bind_spec_to_attempt(spec: BoundedGpuJobSpec, job: Job, attempt: ScientificAttempt) -> BoundedGpuJobSpec:
    return replace(
        spec,
        identity=replace(
            spec.identity,
            job_id=str(job.id),
            attempt_id=str(attempt.id),
            provider_name=attempt.provider_name,
        ),
    )


def _map_job_status(receipt_state: str) -> str:
    return {
        "succeeded": Job.Status.SUCCEEDED,
        "canceled": Job.Status.CANCELED,
        "failed": Job.Status.FAILED,
        "denied": Job.Status.FAILED,
        "unknown_outcome": Job.Status.FAILED,
    }.get(receipt_state, Job.Status.RUNNING)


def _persist_receipt_and_attempt(
    job: Job,
    attempt: ScientificAttempt | None,
    receipt: BoundedGpuJobReceipt,
) -> None:
    now = timezone.now()
    with transaction.atomic():
        locked_job = Job.objects.select_for_update().get(pk=job.pk)
        metadata = dict(locked_job.kwargs_json or {})
        metadata["gpu_receipt"] = receipt.to_dict()
        if receipt.provider_id:
            metadata["runpod"] = {"placement": receipt.lane, "provider_id": receipt.provider_id}
        locked_job.kwargs_json = metadata
        locked_job.status = _map_job_status(receipt.state)
        locked_job.error = receipt.error
        locked_job.error_code = receipt.error_code
        if receipt.outputs:
            first = receipt.outputs[0]
            locked_job.output_artifact_key = first.artifact_key
            locked_job.output_payload_digest = first.payload_digest
            locked_job.output_artifact_byte_length = first.byte_length
            locked_job.output_artifact_media_type = first.media_type
            locked_job.output_artifact_version_id = first.version_id
        if locked_job.status in (Job.Status.SUCCEEDED, Job.Status.FAILED, Job.Status.CANCELED):
            locked_job.ended_at = locked_job.ended_at or now
        locked_job.save()

        if attempt is not None:
            locked_attempt = ScientificAttempt.objects.select_for_update().get(pk=attempt.pk)
            if receipt.provider_id and not locked_attempt.provider_id:
                locked_attempt.provider_id = receipt.provider_id
            if receipt.release.state == "not_allocated":
                locked_attempt.disposition = ScientificAttempt.Disposition.DECLINED
                locked_attempt.closed_at = locked_attempt.closed_at or now
            elif receipt.release.state == "released_confirmed":
                locked_attempt.terminated_at = locked_attempt.terminated_at or now
                if receipt.cost_source == "observed" and receipt.cost_observed_usd is not None:
                    scientific.charge(locked_job, receipt.cost_observed_usd)
                    locked_attempt.disposition = ScientificAttempt.Disposition.METERED
                    locked_attempt.closed_at = locked_attempt.closed_at or now
            locked_attempt.save(
                update_fields=["provider_id", "terminated_at", "closed_at", "disposition"]
            )


def _admitted_from_job(job: Job, bound_spec: BoundedGpuJobSpec) -> AdmittedBoundedJob:
    gpu_job = (job.kwargs_json or {}).get("gpu_job") or {}
    cap_str = gpu_job.get("effective_cost_cap_usd") or str(bound_spec.cost.max_usd)
    return AdmittedBoundedJob(
        spec=bound_spec,
        admitted_at=job.created_at or timezone.now(),
        effective_cost_cap_usd=Decimal(cap_str),
    )


def run_bounded_gpu_job(
    job_id: UUID,
    *,
    spec: BoundedGpuJobSpec,
    adapter: BoundedGpuJobAdapter,
    verify_endpoint_scaling: bool = False,
    verify_pod_delete_get: bool = False,
    pod_outcome_loader: Callable[[str, Mapping[str, Any]], Mapping[str, Any] | None] | None = None,
) -> BoundedGpuJobReceipt:
    """Claim the single ``ScientificAttempt`` for ``job_id``, execute once, and persist receipt."""
    job, attempt = _claim_bounded_attempt(job_id, spec)
    if attempt is None:
        stored = (job.kwargs_json or {}).get("gpu_receipt")
        if isinstance(stored, Mapping):
            return BoundedGpuJobReceipt.from_dict(stored)
        raise RuntimeError(f"Job {job_id} already claimed or terminal without stored receipt")

    bound_spec = _bind_spec_to_attempt(spec, job, attempt)
    admitted = _admitted_from_job(job, bound_spec)

    def _record_id(provider_id: str) -> None:
        scientific_attempts.record_provider_id(attempt, provider_id)

    receipt = adapter.execute(
        admitted,
        canceled=lambda: Job.objects.filter(pk=job.pk, status=Job.Status.CANCELED).exists(),
        verify_endpoint_scaling=verify_endpoint_scaling,
        verify_pod_delete_get=verify_pod_delete_get,
        pod_outcome_loader=pod_outcome_loader,
        on_provider_id=_record_id,
    )
    _persist_receipt_and_attempt(job, attempt, receipt)
    return receipt


def reconcile_bounded_gpu_job(
    job_id: UUID,
    *,
    spec: BoundedGpuJobSpec,
    adapter: BoundedGpuJobAdapter,
) -> BoundedGpuJobReceipt:
    """Idempotently reconcile an unknown-outcome or release-pending durable GPU job."""
    job = Job.objects.get(pk=job_id)
    attempt = ScientificAttempt.objects.filter(job_id=job.pk).first()
    stored = (job.kwargs_json or {}).get("gpu_receipt")
    if attempt is None or not isinstance(stored, Mapping):
        raise RuntimeError(f"Job {job_id} has no reconcilable attempt/receipt")
    bound_spec = _bind_spec_to_attempt(spec, job, attempt)
    admitted = _admitted_from_job(job, bound_spec)
    current = BoundedGpuJobReceipt.from_dict(stored)
    reconciled = adapter.reconcile(admitted, current)
    if reconciled.provider_id and not attempt.provider_id:
        scientific_attempts.record_provider_id(attempt, reconciled.provider_id)
    _persist_receipt_and_attempt(job, attempt, reconciled)
    return reconciled


def cancel_bounded_gpu_job(
    tenant_id: UUID,
    job_id: UUID,
    *,
    spec: BoundedGpuJobSpec,
    adapter: BoundedGpuJobAdapter,
) -> BoundedGpuJobReceipt:
    """Cancel a tenant-owned bounded GPU job; never makes provider calls before allocation."""
    now = timezone.now()
    with transaction.atomic():
        job = Job.objects.select_for_update().get(pk=job_id, tenant_id=tenant_id)
        attempt = ScientificAttempt.objects.filter(job_id=job.pk).first()
        if job.status in (Job.Status.SUCCEEDED, Job.Status.FAILED):
            stored = (job.kwargs_json or {}).get("gpu_receipt")
            if isinstance(stored, Mapping):
                return BoundedGpuJobReceipt.from_dict(stored)
        job.status = Job.Status.CANCELED
        job.ended_at = job.ended_at or now
        job.save(update_fields=["status", "ended_at", "updated_at"])

    if attempt is None:
        admitted = _admitted_from_job(job, replace(spec, identity=replace(spec.identity, job_id=str(job.id))))
        receipt = adapter.execute(admitted, canceled=lambda: True)
        _persist_receipt_and_attempt(job, None, receipt)
        return receipt

    stored = (job.kwargs_json or {}).get("gpu_receipt")
    bound_spec = _bind_spec_to_attempt(spec, job, attempt)
    admitted = _admitted_from_job(job, bound_spec)
    if isinstance(stored, Mapping):
        current = BoundedGpuJobReceipt.from_dict(stored)
        reconciled = adapter.reconcile(admitted, current)
        canceled_receipt = stamp_receipt(replace(reconciled, state="canceled"))
    else:
        canceled_receipt = adapter._make_receipt(
            admitted,
            state="canceled",
            provider_id=attempt.provider_id,
            cost_source="unsettled",
            release=ObservedRelease(
                state="release_pending" if attempt.provider_id else "release_unknown",
                provider_id=attempt.provider_id,
                verification_method="cancel_requested",
                observed_at=now,
            ),
        )
        canceled_receipt = adapter.reconcile(admitted, canceled_receipt)
    _persist_receipt_and_attempt(job, attempt, canceled_receipt)
    return canceled_receipt


def read_bounded_gpu_job(tenant_id: UUID, job_id: UUID) -> dict[str, Any]:
    """Strictly read-only result viewer for a tenant-owned bounded GPU job.

    Reads only persisted Django rows and stored receipts; never constructs a
    RunPod client or triggers any paid provider operation.
    """
    job = Job.objects.get(pk=job_id, tenant_id=tenant_id)
    attempt = ScientificAttempt.objects.filter(job_id=job.pk).first()
    stored = (job.kwargs_json or {}).get("gpu_receipt")
    if isinstance(stored, Mapping):
        receipt = BoundedGpuJobReceipt.from_dict(stored)
        view = view_result(receipt)
        view["attempt_closed"] = attempt.closed_at is not None if attempt else False
        return view
    return {
        "job_id": str(job.id),
        "operation_id": job.operation_id,
        "state": job.status,
        "provider_id": attempt.provider_id if attempt else "",
        "outputs": [],
        "logs": [],
        "qualification": None,
        "release": {
            "state": "not_allocated" if attempt is None else "release_unknown",
            "provider_id": attempt.provider_id if attempt else "",
        },
        "cost_observed_usd": None if job.cost_usd is None else str(job.cost_usd),
        "cost_source": "observed" if job.cost_usd is not None else "unsettled",
        "error_code": job.error_code,
        "error": job.error,
        "missing_scope": "",
        "receipt_hash": "",
        "receipt_hash_valid": False,
        "attempt_closed": attempt.closed_at is not None if attempt else False,
    }
