"""Crash-safe experiment worker with deterministic fault injection (HG-TR15, HG-A36).

Guarantees across broker/worker crashes:
1. Crash BEFORE launch -> safe retry launches once (`launch_count == 1`).
2. Crash AFTER provider accepted launch BEFORE ack -> `provider_launch_token` and
   `status = LAUNCH_ACCEPTED_UNACKED` are durably persisted; retry reconciles the
   existing accepted launch without issuing a second billable provider launch!
3. Crash BEFORE artifact publication -> retry publishes from durable checkpoint with
   ZERO duplicate provider launch (`launch_count == 1`).
4. Partial/crashed output NEVER promotes or reaches `COMPLETED`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Protocol

from django.db import transaction

from apps.harness_generations.contract import sha256_prefixed
from apps.harness_generations.models import (
    HarnessExperimentJob,
    HarnessImmutableArtifact,
)


class WorkerCrashPoint(str, Enum):
    NONE = "none"
    BEFORE_LAUNCH = "before_launch"
    AFTER_LAUNCH_ACCEPTED_BEFORE_ACK = "after_launch_accepted_before_ack"
    BEFORE_PUBLICATION = "before_publication"


class InjectedWorkerCrash(RuntimeError):
    def __init__(self, point: WorkerCrashPoint) -> None:
        self.point = point
        super().__init__(f"injected worker crash at `{point.value}`")


@dataclass(frozen=True)
class ProviderLaunchResult:
    launch_token: str
    candidate_bytes: bytes
    cost_units: float


class ExperimentProvider(Protocol):
    def launch(self, job: HarnessExperimentJob) -> ProviderLaunchResult:
        """Issue one billable provider launch."""

    def poll_existing(self, launch_token: str) -> ProviderLaunchResult:
        """Reconcile an already-accepted launch without incurring a duplicate billable launch."""


def execute_experiment_job(
    job_id: str,
    provider: ExperimentProvider,
    *,
    crash_point: WorkerCrashPoint = WorkerCrashPoint.NONE,
    on_before_publish: Callable[[HarnessExperimentJob], None] | None = None,
) -> HarnessExperimentJob:
    """Execute or recover one `HarnessExperimentJob` idempotently with zero duplicate launches."""
    with transaction.atomic():
        job = HarnessExperimentJob.objects.select_for_update().get(id=job_id)
        if job.status in {
            HarnessExperimentJob.Status.COMPLETED,
            HarnessExperimentJob.Status.CANCELLED,
            HarnessExperimentJob.Status.QUARANTINED,
        }:
            return job

        # Check if we already have an accepted launch token from a previous crash!
        existing_token = job.provider_launch_token
        existing_checkpoint = dict(job.checkpoint_json or {})

        if not existing_token:
            job.status = HarnessExperimentJob.Status.LAUNCHING
            job.save(update_fields=["status", "updated_at"])

    if not existing_token:
        if crash_point == WorkerCrashPoint.BEFORE_LAUNCH:
            raise InjectedWorkerCrash(crash_point)

        # Perform exactly ONE billable provider launch and persist token atomically immediately.
        launch_result = provider.launch(job)
        with transaction.atomic():
            job = HarnessExperimentJob.objects.select_for_update().get(id=job_id)
            if job.status == HarnessExperimentJob.Status.CANCELLED:
                return job
            job.provider_launch_token = launch_result.launch_token
            job.launch_count += 1
            job.budget_spent_units = launch_result.cost_units
            job.status = HarnessExperimentJob.Status.LAUNCH_ACCEPTED_UNACKED
            job.checkpoint_json = {
                "launch_token": launch_result.launch_token,
                "candidate_utf8": launch_result.candidate_bytes.decode("utf-8"),
                "candidate_sha256": sha256_prefixed(launch_result.candidate_bytes),
                "cost_units": launch_result.cost_units,
            }
            job.save(
                update_fields=[
                    "provider_launch_token",
                    "launch_count",
                    "budget_spent_units",
                    "status",
                    "checkpoint_json",
                    "updated_at",
                ]
            )
        if crash_point == WorkerCrashPoint.AFTER_LAUNCH_ACCEPTED_BEFORE_ACK:
            raise InjectedWorkerCrash(crash_point)
    else:
        # Recovery path: NEVER issue a duplicate billable launch! Reconcile accepted token / checkpoint.
        if "candidate_utf8" in existing_checkpoint:
            launch_result = ProviderLaunchResult(
                launch_token=existing_token,
                candidate_bytes=existing_checkpoint["candidate_utf8"].encode("utf-8"),
                cost_units=float(existing_checkpoint.get("cost_units", 0.0)),
            )
        else:
            launch_result = provider.poll_existing(existing_token)

    if on_before_publish is not None:
        on_before_publish(job)

    if crash_point == WorkerCrashPoint.BEFORE_PUBLICATION:
        raise InjectedWorkerCrash(crash_point)

    # Atomic durable publication of immutable content-addressed artifact.
    payload = launch_result.candidate_bytes
    digest = sha256_prefixed(payload)
    handle = f"art-{job.experiment_id}-{digest.removeprefix('sha256:')[:16]}"

    with transaction.atomic():
        job = HarnessExperimentJob.objects.select_for_update().get(id=job_id)
        if job.status in {
            HarnessExperimentJob.Status.CANCELLED,
            HarnessExperimentJob.Status.QUARANTINED,
        }:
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
