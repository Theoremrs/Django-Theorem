"""The production Celery entry point dispatches a digest-pinned deterministic workload."""

import json
import time

import pytest
from celery.contrib.testing.worker import start_worker

from apps.harness_generations.contract import sha256_prefixed
from apps.harness_generations.models import HarnessExperimentJob
from apps.harness_generations.tasks import run_experiment
from apps.tenancy.models import Tenant
from theorem_control.celery import app as celery_app


@pytest.mark.django_db(transaction=True)
def test_registered_deterministic_workload_uses_production_task_without_spend(settings, tmp_path):
    settings.HARNESS_EVOLUTION_PROVIDER_FACTORY = ""
    settings.HARNESS_EVOLUTION_PROFILE_DIR = str(tmp_path)
    tenant = Tenant.objects.create(slug="register-evaluator", display_name="Registered evaluator")
    events = b'[{"event_type":"RUN.CREATED"},{"event_type":"RUN.CLOSED"}]'
    evidence_digest = sha256_prefixed(events)
    (tmp_path / "journal.json").write_bytes(events)
    frozen = {
        "experiment_id": "exp-registered-test",
        "harness_id": "hrn-registered",
        "manifest_digest": "sha256:" + "a" * 64,
        "objective_digest": "sha256:" + "b" * 64,
        "incumbent_composition_digest": "sha256:" + "c" * 64,
        "evaluator_pin": "theorem.duplicate-instructions/v1",
        "optimizer_pin": "theorem.deterministic-text/v1",
        "purpose": "hosted_structural_optimization",
        "locality": "hosted_control_plane",
        "budget_ceiling_units": 1.0,
        "pinned_source_digests_json": {"experience-a": evidence_digest.removeprefix("sha256:")},
    }
    job = HarnessExperimentJob.objects.create(
        tenant=tenant, callback_tenant_id=tenant.slug, incumbent_ordinal=1,
        idempotency_key="registered-test", objective_json={"permitted_component_roles": ["turn-instructions"]}, **frozen,
    )
    seed = b"Check citations.\nKeep attribution.\nCheck citations."
    (tmp_path / "seed.txt").write_bytes(seed)
    profile = {
        **frozen, "tenant_id": tenant.slug, "incumbent_ordinal": 1,
        "component_id": "turn-instructions", "component_role": "turn-instructions",
        "files": {
            "seed": {"path": "seed.txt", "sha256": sha256_prefixed(seed)},
            "experience:experience-a": {"path": "journal.json", "sha256": evidence_digest},
        },
    }
    (tmp_path / ("a" * 64 + ".json")).write_text(json.dumps(profile))

    (tmp_path / "seed.txt").write_text("unregistered altered input")
    run_experiment.apply(args=[str(job.pk)]).get()
    job.refresh_from_db()
    assert job.status == "queued"
    assert job.launch_claimed_at is None
    (tmp_path / "seed.txt").write_bytes(seed)

    with start_worker(celery_app, queues=["harness.evolution"], perform_ping_check=False, pool="solo"):
        run_experiment.delay(str(job.pk))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            job.refresh_from_db()
            if job.status == "completed":
                break
            time.sleep(0.05)
    assert job.status == "completed"
    assert job.launch_count == 1
    assert job.budget_spent_units == 0.0
    artifact = json.loads(bytes(job.artifacts.get().payload_bytes))
    assert artifact["schema"] == "theorem.harness.optimizer-candidate/v1"
    assert artifact["replacement_kind"] == "semantic_instructions"
    assert artifact["component_id"] == "turn-instructions"
    assert artifact["replacement_text"] == "Check citations.\nKeep attribution."
    assert artifact["receipt"]["external_cost_units"] == 0.0
    assert artifact["receipt"]["source_event_count"] == 2
    assert "RUN.CREATED" not in str(artifact)
    assert artifact["receipt"]["source_digests"] == frozen["pinned_source_digests_json"]

    run_experiment.apply(args=[str(job.pk)]).get()
    job.refresh_from_db()
    assert job.launch_count == 1
    assert job.artifacts.count() == 1
