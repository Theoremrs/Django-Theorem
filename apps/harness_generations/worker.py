"""Fence provider submission before sending and publish only settled candidate bytes."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Protocol

from django.db import transaction
from django.utils import timezone

from apps.harness_generations.contract import sha256_prefixed
from apps.harness_generations.models import (
    HarnessExperimentJob,
    HarnessImmutableArtifact,
)


class WorkerCrashPoint(str, Enum):
    NONE = "none"
    BEFORE_LAUNCH = "before_launch"
    AFTER_ACCEPTANCE_CHECKPOINT = "after_acceptance_checkpoint"
    BEFORE_PUBLICATION = "before_publication"


class InjectedWorkerCrash(RuntimeError):
    def __init__(self, point: WorkerCrashPoint) -> None:
        self.point = point
        super().__init__(f"injected worker crash at `{point.value}`")


@dataclass(frozen=True)
class ProviderAcceptance:
    launch_token: str


@dataclass(frozen=True)
class ProviderLaunchResult(ProviderAcceptance):
    candidate_bytes: bytes
    cost_units: float


class ExperimentProvider(Protocol):
    def launch(self, job: HarnessExperimentJob) -> ProviderAcceptance:
        """Issue one billable provider launch."""

    def reconcile_accepted(self, job: HarnessExperimentJob) -> ProviderAcceptance | None:
        """Read only: resolve by durable job ID, or return None when acceptance is unknown."""

    def poll_existing(self, launch_token: str) -> ProviderLaunchResult | None:
        """Reconcile an already-accepted launch without incurring a duplicate billable launch."""


def execute_experiment_job(
    job_id: str,
    provider: ExperimentProvider,
    *,
    crash_point: WorkerCrashPoint = WorkerCrashPoint.NONE,
    on_before_publish: Callable[[HarnessExperimentJob], None] | None = None,
) -> HarnessExperimentJob:
    """Execute or recover one `HarnessExperimentJob` idempotently with zero duplicate launches."""
    status = HarnessExperimentJob.Status
    if crash_point == WorkerCrashPoint.BEFORE_LAUNCH:
        raise InjectedWorkerCrash(crash_point)

    # Commit the only submit claim before issuing a possibly billable effect.
    # A crash from this point until acknowledgment is ambiguous. No worker
    # uses absence of a receipt as evidence that another launch is safe.
    with transaction.atomic(durable=True):
        won_claim = HarnessExperimentJob.objects.filter(pk=job_id, status=status.QUEUED).update(
            status=status.LAUNCH_OUTCOME_UNKNOWN, launch_claimed_at=timezone.now(),
            error_detail="", updated_at=timezone.now(),
        )
    job = HarnessExperimentJob.objects.get(pk=job_id)
    if job.status in TERMINAL and not needs_cancelled_settlement(job):
        return job
    if won_claim and job.status == status.CANCELLED:
        # The claimant can attest that it did not submit a provider request.
        HarnessExperimentJob.objects.filter(
            pk=job_id, status=status.CANCELLED, provider_launch_token="",
        ).update(budget_spent_units=0)
        return HarnessExperimentJob.objects.get(pk=job_id)
    if won_claim:
        launch_result = provider.launch(job)
    elif job.provider_launch_token:
        launch_result = _read_checkpoint(job, provider)
    elif job.status in {status.LAUNCHING, status.LAUNCH_OUTCOME_UNKNOWN, status.CANCELLED}:
        lookup = getattr(provider, "reconcile_accepted", None)
        launch_result = lookup(job) if lookup is not None else None
    else:
        return job

    if launch_result is None:
        return job
    job = record_provider_acceptance(job_id, launch_result)
    if job.status in TERMINAL:
        return job
    if won_claim and crash_point == WorkerCrashPoint.AFTER_ACCEPTANCE_CHECKPOINT:
        raise InjectedWorkerCrash(crash_point)

    if not isinstance(launch_result, ProviderLaunchResult):
        return job
    if on_before_publish is not None:
        on_before_publish(job)

    if crash_point == WorkerCrashPoint.BEFORE_PUBLICATION:
        raise InjectedWorkerCrash(crash_point)

    # Atomic durable publication of immutable content-addressed artifact.
    payload = launch_result.candidate_bytes
    digest = sha256_prefixed(payload)
    handle = f"art-{job.pk}-{digest.removeprefix('sha256:')}"

    with transaction.atomic():
        job = HarnessExperimentJob.objects.select_for_update().get(id=job_id)
        if job.status in TERMINAL:
            return job
        HarnessImmutableArtifact.objects.get_or_create(
            handle=handle,
            defaults={
                "tenant": job.tenant,
                "job": job,
                "sha256_digest": digest,
                "media_type": "application/json",
                "byte_length": len(payload),
                "payload_bytes": payload,
            },
        )
        job.artifact_handle = handle
        job.artifact_sha256 = digest
        job.status = HarnessExperimentJob.Status.COMPLETED
        job.save(
            update_fields=[
                "artifact_handle",
                "artifact_sha256",
                "status",
                "updated_at",
            ]
        )
        return job


TERMINAL = frozenset({
    HarnessExperimentJob.Status.CANCELLED,
    HarnessExperimentJob.Status.COMPLETED,
    HarnessExperimentJob.Status.FAILED,
    HarnessExperimentJob.Status.INCONCLUSIVE,
    HarnessExperimentJob.Status.QUARANTINED,
})


def needs_cancelled_settlement(job: HarnessExperimentJob) -> bool:
    return (
        job.status == HarnessExperimentJob.Status.CANCELLED
        and job.launch_claimed_at is not None
        and job.budget_spent_units is None
    )


def _read_checkpoint(job: HarnessExperimentJob, provider: ExperimentProvider) -> ProviderLaunchResult | None:
    checkpoint = job.checkpoint_json
    if "candidate_utf8" not in checkpoint:
        return provider.poll_existing(job.provider_launch_token)
    payload = checkpoint["candidate_utf8"].encode("utf-8")
    if sha256_prefixed(payload) != checkpoint.get("candidate_sha256"):
        raise ValueError("experiment checkpoint bytes do not match their digest")
    return ProviderLaunchResult(job.provider_launch_token, payload, checkpoint["cost_units"])


MAX_ARTIFACT_BYTES = 4 * 1024 * 1024


def _candidate_json(result: ProviderLaunchResult) -> str:
    if len(result.candidate_bytes) > MAX_ARTIFACT_BYTES:
        raise ValueError("provider candidate exceeded artifact size limit")
    candidate_utf8 = result.candidate_bytes.decode("utf-8")
    candidate_value = json.loads(candidate_utf8)
    if not isinstance(candidate_value, dict):
        raise ValueError("provider candidate was not a JSON object")
    json.dumps(candidate_value, allow_nan=False)
    return candidate_utf8


@transaction.atomic
def record_provider_acceptance(job_id: str, result: ProviderAcceptance) -> HarnessExperimentJob:
    job = HarnessExperimentJob.objects.select_for_update().get(pk=job_id)
    if not result.launch_token or len(result.launch_token) > 160:
        raise ValueError("invalid provider launch token")
    if job.provider_launch_token and job.provider_launch_token != result.launch_token:
        raise ValueError("provider returned conflicting launch tokens")
    if job.status in TERMINAL - {HarnessExperimentJob.Status.CANCELLED}:
        return job
    if job.provider_launch_token and "candidate_sha256" in job.checkpoint_json:
        if isinstance(result, ProviderLaunchResult) and (
            job.checkpoint_json.get("candidate_sha256") != sha256_prefixed(result.candidate_bytes)
        ):
            raise ValueError("provider returned conflicting candidate bytes")
        return job

    job.provider_launch_token = result.launch_token
    job.launch_count = 1
    if not isinstance(result, ProviderLaunchResult):
        if job.status != HarnessExperimentJob.Status.CANCELLED:
            job.status = HarnessExperimentJob.Status.LAUNCH_ACCEPTED_UNACKED
        job.save(update_fields=["provider_launch_token", "launch_count", "status", "updated_at"])
        return job
    if not math.isfinite(result.cost_units) or result.cost_units < 0:
        if job.status != HarnessExperimentJob.Status.CANCELLED:
            job.status = HarnessExperimentJob.Status.QUARANTINED
            job.error_detail = "invalid provider cost receipt"
    else:
        job.budget_spent_units = result.cost_units
        if job.status != HarnessExperimentJob.Status.CANCELLED:
            if result.cost_units > job.budget_ceiling_units:
                job.status = HarnessExperimentJob.Status.QUARANTINED
                job.error_detail = "provider cost exceeded experiment budget"
            else:
                try:
                    candidate_utf8 = _candidate_json(result)
                except (ValueError, UnicodeError, RecursionError):
                    job.status = HarnessExperimentJob.Status.QUARANTINED
                    job.error_detail = "provider did not return a bounded UTF-8 JSON candidate object"
                else:
                    job.status = HarnessExperimentJob.Status.LAUNCH_ACCEPTED_UNACKED
                    job.checkpoint_json = {
                        "candidate_utf8": candidate_utf8,
                        "candidate_sha256": sha256_prefixed(result.candidate_bytes),
                        "cost_units": result.cost_units,
                    }
    job.save(update_fields=[
        "provider_launch_token", "launch_count", "budget_spent_units", "status",
        "error_detail", "checkpoint_json", "updated_at",
    ])
    return job
