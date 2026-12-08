"""HG-A36 — Worker/broker crash fault injection across all three failure boundaries.

Verifies zero duplicate billable provider launches, explicit tracking of unacknowledged
accepted launches, durable resumption/cancellation, and zero promotion from partial output.
"""

from __future__ import annotations

import json

import pytest

from apps.harness_generations.contract import OPENEVOLVE_PIN, sha256_prefixed
from apps.harness_generations.models import HarnessExperimentJob
from apps.harness_generations.worker import (
    InjectedWorkerCrash,
    ProviderLaunchResult,
    WorkerCrashPoint,
    execute_experiment_job,
)
from apps.tenancy.models import Tenant


class StrictBillingProvider:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.billable_launches = 0
        self.poll_reconciliations = 0

    def launch(self, job: HarnessExperimentJob) -> ProviderLaunchResult:
        self.billable_launches += 1
        return ProviderLaunchResult(
            launch_token=f"tok-{job.experiment_id}-{self.billable_launches}",
            candidate_bytes=self.payload,
            cost_units=2.5,
        )

    def poll_existing(self, launch_token: str) -> ProviderLaunchResult:
        self.poll_reconciliations += 1
        return ProviderLaunchResult(
            launch_token=launch_token,
            candidate_bytes=self.payload,
            cost_units=2.5,
        )


def _create_job(tenant: Tenant, suffix: str) -> HarnessExperimentJob:
    return HarnessExperimentJob.objects.create(
        tenant=tenant,
        experiment_id=f"exp-a36-{suffix}",
        harness_id="hrn_crash_test",
        idempotency_key=f"idem-a36-{suffix}",
        manifest_digest="sha256:" + ("a" * 64),
        incumbent_ordinal=1,
        incumbent_composition_digest="sha256:" + ("b" * 64),
        objective_digest="sha256:" + ("c" * 64),
        evaluator_pin="eval-v1",
        optimizer_pin=OPENEVOLVE_PIN,
        budget_ceiling_units=10.0,
    )


@pytest.mark.django_db
@pytest.mark.parametrize(
    "crash_point",
    [
        WorkerCrashPoint.BEFORE_LAUNCH,
        WorkerCrashPoint.AFTER_LAUNCH_ACCEPTED_BEFORE_ACK,
        WorkerCrashPoint.BEFORE_PUBLICATION,
    ],
)
def test_hg_a36_crash_recovery_never_duplicates_billable_launch(crash_point: WorkerCrashPoint):
    tenant = Tenant.objects.create(slug=f"tenant-a36-{crash_point.value}", display_name="Crash Tenant")
    job = _create_job(tenant, crash_point.value)
    payload = json.dumps({"candidate": crash_point.value}).encode("utf-8")
    provider = StrictBillingProvider(payload)

    # First worker attempt crashes at the injected boundary.
    with pytest.raises(InjectedWorkerCrash):
        execute_experiment_job(str(job.id), provider, crash_point=crash_point)

    job.refresh_from_db()
    # Partial crashed execution MUST NEVER mark COMPLETED or publish an artifact!
    assert job.status != HarnessExperimentJob.Status.COMPLETED
    assert job.artifact_handle == ""

    if crash_point == WorkerCrashPoint.BEFORE_LAUNCH:
        assert provider.billable_launches == 0
        assert job.launch_count == 0
    else:
        # Accepted launch token & unacked state MUST be durably recorded!
        assert provider.billable_launches == 1
        assert job.launch_count == 1
        assert job.status == HarnessExperimentJob.Status.LAUNCH_ACCEPTED_UNACKED
        assert job.provider_launch_token != ""

    # Second attempt recovers cleanly after restart with AT MOST ONE total billable launch!
    recovered = execute_experiment_job(str(job.id), provider, crash_point=WorkerCrashPoint.NONE)
    assert recovered.status == HarnessExperimentJob.Status.COMPLETED
    assert recovered.launch_count == 1
    assert provider.billable_launches == 1
    assert recovered.artifact_sha256 == sha256_prefixed(payload)

    # Third replay after completion is a no-op with zero extra launches.
    replayed = execute_experiment_job(str(job.id), provider, crash_point=WorkerCrashPoint.NONE)
    assert replayed.status == HarnessExperimentJob.Status.COMPLETED
    assert provider.billable_launches == 1


@pytest.mark.django_db
def test_hg_a36_cancelled_job_after_unacked_crash_never_publishes():
    tenant = Tenant.objects.create(slug="tenant-a36-cancel", display_name="Cancel Tenant")
    job = _create_job(tenant, "cancel")
    payload = b'{"candidate": "cancelled"}'
    provider = StrictBillingProvider(payload)

    with pytest.raises(InjectedWorkerCrash):
        execute_experiment_job(
            str(job.id),
            provider,
            crash_point=WorkerCrashPoint.AFTER_LAUNCH_ACCEPTED_BEFORE_ACK,
        )

    # Cancel before recovery.
    job.refresh_from_db()
    job.status = HarnessExperimentJob.Status.CANCELLED
    job.save(update_fields=["status"])

    settled = execute_experiment_job(str(job.id), provider)
    assert settled.status == HarnessExperimentJob.Status.CANCELLED
    assert settled.artifact_handle == ""
    assert provider.billable_launches == 1
