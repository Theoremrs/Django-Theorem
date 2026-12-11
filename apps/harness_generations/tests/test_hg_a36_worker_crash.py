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
    ProviderAcceptance,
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
        WorkerCrashPoint.AFTER_ACCEPTANCE_CHECKPOINT,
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
            crash_point=WorkerCrashPoint.AFTER_ACCEPTANCE_CHECKPOINT,
        )

    # Cancel before recovery.
    job.refresh_from_db()
    job.status = HarnessExperimentJob.Status.CANCELLED
    job.save(update_fields=["status"])

    settled = execute_experiment_job(str(job.id), provider)
    assert settled.status == HarnessExperimentJob.Status.CANCELLED
    assert settled.artifact_handle == ""
    assert provider.billable_launches == 1


@pytest.mark.django_db(transaction=True)
def test_hg_a36_provider_acceptance_before_token_never_resubmits():
    tenant = Tenant.objects.create(slug="tenant-a36-unknown", display_name="Crash Tenant")
    job = _create_job(tenant, "unknown")

    class LostAcknowledgement(StrictBillingProvider):
        receipt = None

        def launch(self, job):
            self.receipt = super().launch(job)
            raise ConnectionError("response lost after provider acceptance")

        def reconcile_accepted(self, job):
            assert job.pk
            return self.receipt if self.poll_reconciliations else None

    provider = LostAcknowledgement(b'{"candidate": "recovered"}')
    with pytest.raises(ConnectionError):
        execute_experiment_job(str(job.id), provider)

    unresolved = execute_experiment_job(str(job.id), provider)
    assert unresolved.status == "launch_outcome_unknown"
    assert not unresolved.provider_launch_token
    assert not unresolved.artifact_handle
    assert provider.billable_launches == 1

    provider.poll_reconciliations += 1
    recovered = execute_experiment_job(str(job.id), provider)
    assert recovered.status == "completed"
    assert recovered.provider_launch_token == provider.receipt.launch_token
    assert provider.billable_launches == 1


@pytest.mark.django_db(transaction=True)
def test_hg_a36_pending_provider_is_never_resubmitted():
    job = _create_job(
        Tenant.objects.create(slug="tenant-a36-pending", display_name="Crash Tenant"), "pending",
    )

    class PendingProvider(StrictBillingProvider):
        ready = False

        def launch(self, job):
            self.billable_launches += 1
            return ProviderAcceptance("provider-tok")

        def poll_existing(self, token):
            assert token == "provider-tok"
            return super().poll_existing(token) if self.ready else None

    provider = PendingProvider(b'{"candidate":"settled"}')
    pending = execute_experiment_job(str(job.pk), provider)
    assert pending.status == "launch_accepted_unacked"
    assert pending.provider_launch_token == "provider-tok"
    assert pending.launch_count == 1
    assert pending.artifact_handle == ""

    still_pending = execute_experiment_job(str(job.pk), provider)
    assert still_pending.status == "launch_accepted_unacked"
    provider.ready = True
    completed = execute_experiment_job(str(job.pk), provider)
    assert completed.status == "completed"
    assert provider.billable_launches == 1


@pytest.mark.django_db(transaction=True)
def test_hg_a36_duplicate_delivery_while_first_provider_call_is_in_flight():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from django.db import close_old_connections

    job = _create_job(
        Tenant.objects.create(slug="tenant-a36-parallel", display_name="Crash Tenant"), "parallel",
    )
    started, finish = Event(), Event()

    class BlockingProvider(StrictBillingProvider):
        def launch(self, job):
            result = super().launch(job)
            started.set()
            assert finish.wait(10)
            return result

        def reconcile_accepted(self, job):
            return None

    provider = BlockingProvider(b'{"candidate":"one-launch"}')

    def execute_first_delivery():
        try:
            return execute_experiment_job(str(job.pk), provider)
        finally:
            close_old_connections()

    with ThreadPoolExecutor(max_workers=1) as workers:
        first = workers.submit(execute_first_delivery)
        try:
            assert started.wait(10)
            competing = execute_experiment_job(str(job.pk), provider)
            assert competing.status == "launch_outcome_unknown"
            assert not competing.artifact_handle
        finally:
            finish.set()
        assert first.result(timeout=10).status == "completed"
    assert provider.billable_launches == 1


@pytest.mark.django_db(transaction=True)
def test_scoped_cancel_erases_pending_inputs_and_rejects_late_publication(settings):
    from django.test import Client

    from apps.keys.auth import EVOLUTION_WILDCARD_SCOPE
    from apps.keys.mint import mint_api_key

    settings.ROOT_URLCONF = "apps.harness_generations.urls"
    tenant = Tenant.objects.create(slug="cancel-retention", display_name="Cancel retention")
    key = mint_api_key(tenant, scopes=[EVOLUTION_WILDCARD_SCOPE], label="cancel retention")
    client = Client()
    provider = StrictBillingProvider(b'{"candidate":"discard-after-retention"}')

    def cancel(job):
        response = client.post(
            f"/api/v1/harness-generations/experiments/{job.experiment_id}/cancel/",
            data=json.dumps({"reason": "source retired"}),
            content_type="application/json", HTTP_AUTHORIZATION=f"Bearer {key.plaintext}",
        )
        assert response.status_code == 200
        assert response.json()["status"] == "cancelled"
        assert response.json()["manifest_digest"] == job.manifest_digest
        return response.json()

    queued = _create_job(tenant, "queued-retention")
    queued.local_inputs_json = {"private": "pending-journal"}
    queued.save(update_fields=["local_inputs_json"])
    assert cancel(queued)["budget_spent_units"] == 0.0
    queued.refresh_from_db()
    assert queued.local_inputs_json is None
    assert queued.launch_count == 0
    execute_experiment_job(str(queued.pk), provider)
    assert provider.billable_launches == 0

    quarantined = _create_job(tenant, "prior-quarantine")
    quarantined.status = "quarantined"
    quarantined.local_inputs_json = {"private": "quarantined-journal"}
    quarantined.budget_spent_units = 4.0
    quarantined.save(update_fields=["status", "local_inputs_json", "budget_spent_units"])
    assert cancel(quarantined)["budget_spent_units"] == 4.0
    quarantined.refresh_from_db()
    assert quarantined.local_inputs_json is None

    late = _create_job(tenant, "late-production-publish")
    late.local_inputs_json = {"private": "journal-purged-before-publish"}
    late.save(update_fields=["local_inputs_json"])
    settled = execute_experiment_job(str(late.pk), provider, on_before_publish=cancel)
    assert settled.status == "cancelled"
    assert settled.budget_spent_units == 2.5
    assert settled.local_inputs_json is None
    assert settled.checkpoint_json == {}
    assert settled.artifacts.count() == 0
    assert provider.billable_launches == 1
