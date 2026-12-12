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
    events = b'[{"type":"RUN.CREATED"},{"type":"RUN.CLOSED"}]'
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


@pytest.mark.django_db(transaction=True)
def test_structural_receipt_binds_the_isolated_incumbent_before_search(settings, monkeypatch):
    from apps.harness_generations import providers
    from apps.harness_generations.sandbox import IsolatedPython
    from apps.harness_generations.worker import execute_experiment_job

    settings.HARNESS_EVOLUTION_SANDBOX_IMAGE = "test/python@sha256:" + "a" * 64
    settings.HARNESS_EVOLUTION_SANDBOX_SOCKET = "unix:///fixture/no-daemon.sock"
    tenant = Tenant.objects.create(slug="registered-structural", display_name="Structural fixture")
    job = HarnessExperimentJob.objects.create(
        tenant=tenant,
        experiment_id="exp-structural",
        idempotency_key="exp-structural",
        harness_id="hrn-structural",
        manifest_digest="sha256:" + "a" * 64,
        incumbent_composition_digest="sha256:" + "b" * 64,
        incumbent_ordinal=1,
        objective_digest="sha256:" + "c" * 64,
        evaluator_pin="structural-eval",
        optimizer_pin=providers.OPENEVOLVE_PIN,
        budget_ceiling_units=1,
    )
    before = {"short_task_max_bytes": 512, "short_task_max_output_tokens": 384, "long_task_max_output_tokens": 1024}
    after = dict(before, short_task_max_output_tokens=128)
    seed, winner = "# pinned baseline", "# evolved proposal"
    flow = []

    def case_call(self, request, deadline):
        assert request["method"] == "output_policy"
        flow.append(request["source"])
        return {seed: before, winner: after}[request["source"]]

    async def search(**arguments):
        assert arguments["initial_program_path"].read_text() == seed
        flow.append("optimizer")
        return {
            "best_program_id": "winner",
            "population": [{"id": "winner", "source": winner}],
            "external_cost_units": 0.0,
        }

    monkeypatch.setattr(IsolatedPython, "execute", case_call)
    monkeypatch.setattr(providers, "run_live_openevolve", search)
    provider = providers.RegisteredOptimizerProvider(
        {"component_id": "turn-output-policy", "iterations": 2},
        {"seed": seed.encode(), "search_evaluator": b"# fixture", "search_corpus": b"{}"},
        providers.OptimizerAccess(str(job.pk), 1.0, {}, lambda: 0.0, openevolve_config=b"{}"),
    )
    completed = execute_experiment_job(str(job.pk), provider)
    artifact = json.loads(bytes(completed.artifacts.get().payload_bytes))
    assert flow == [seed, "optimizer", winner]
    assert artifact["receipt"]["incumbent_output_policy"] == before
    assert artifact["replacement_kind"] == "structural_output_policy"
    assert json.loads(artifact["replacement_text"]) == after


@pytest.mark.django_db(transaction=True)
def test_local_authorized_inputs_need_no_profile_and_never_appear_in_status(settings):
    from django.test import Client

    from apps.keys.auth import EVOLUTION_WILDCARD_SCOPE
    from apps.keys.mint import mint_api_key

    settings.ROOT_URLCONF = "apps.harness_generations.urls"
    settings.HARNESS_EVOLUTION_LOCAL_DEPLOYMENT = True
    settings.HARNESS_EVOLUTION_PROFILE_DIR = ""
    settings.HARNESS_EVOLUTION_PROVIDER_FACTORY = ""
    settings.HARNESS_EVOLUTION_CALLBACKS = {}
    client = Client()
    tenant = Tenant.objects.create(slug="local-registration", display_name="Local registration")
    key = mint_api_key(tenant, scopes=[EVOLUTION_WILDCARD_SCOPE], label="local-registration")
    auth = {"HTTP_AUTHORIZATION": f"Bearer {key.plaintext}"}
    # Exact compact, sorted Rust EventState wire, including the serde "type" field.
    journal = (
        '[{"event_id":"e1","payload":{"private":"secret-journal-data"},"run_id":"r","seq":1,"type":"RUN.CREATED"},'
        '{"event_id":"e2","payload":{},"run_id":"r","seq":2,"type":"RUN.CLOSED"}]'
    )
    objective_digest = "sha256:" + "b" * 64
    manifest = {
        "experiment_id": "local-registration",
        "harness_id": "hrn-local",
        "tenant_id": tenant.slug,
        "idempotency_key": "local-registration",
        "manifest_digest": "sha256:" + "a" * 64,
        "objective_digest": objective_digest,
        "incumbent_composition_digest": "sha256:" + "c" * 64,
        "incumbent_ordinal": 1,
        "evaluator_pin": "theorem.duplicate-instructions/v1",
        "optimizer_pin": "theorem.deterministic-text/v1",
        "purpose": "local_candidate_discovery",
        "locality": "local_only",
        "budget_ceiling_units": 1.0,
        "pinned_source_digests": {"xp": sha256_prefixed(journal.encode())},
        "objective": {
            "tenant_id": tenant.slug, "harness_id": "hrn-local", "objective_digest": objective_digest,
            "requested_purpose": "local_candidate_discovery", "requested_locality": "local_only",
            "max_budget_units": 1.0, "selected_experience_ids": ["xp"], "permitted_component_roles": ["foreground"],
        },
        "local_inputs": {
            "component_id": "turn-instructions", "component_role": "foreground",
            "seed": "Check sources.\nKeep attribution.\nCheck sources.",
            "journals": {"xp": journal},
        },
    }

    url = "/api/v1/harness-generations/experiments/"

    def submit(patch):
        return client.post(url, data=json.dumps({**manifest, **patch}), content_type="application/json", **auth)

    inputs = manifest["local_inputs"]
    settings.HARNESS_EVOLUTION_LOCAL_DEPLOYMENT = False
    assert submit({}).status_code == 403
    settings.HARNESS_EVOLUTION_LOCAL_DEPLOYMENT = True
    hosted = dict(manifest["objective"], requested_locality="hosted_control_plane")
    assert submit({"locality": "hosted_control_plane", "objective": hosted}).status_code == 403
    assert submit({"local_inputs": {**inputs, "journals": {"xp": journal + " "}}}).status_code == 422
    oversized_journal = json.dumps([{"type": "RUN.CLOSED", "data": "x" * (256 * 1024)}])
    assert submit({
        "pinned_source_digests": {"xp": sha256_prefixed(oversized_journal.encode())},
        "local_inputs": {**inputs, "journals": {"xp": oversized_journal}},
    }).status_code == 422
    created = submit({})
    assert created.status_code == 201, created.content
    assert submit({}).status_code == 200
    assert submit({"local_inputs": {**inputs, "seed": "Different instructions."}}).status_code == 409

    job_id = created.json()["job_id"]
    run_experiment.apply(args=[job_id]).get()
    result = client.get(f"{url}local-registration/", **auth)
    assert result.json()["status"] == "completed"
    assert result.json()["launch_count"] == 1
    assert "local_inputs" not in result.json()
    artifact = client.get(
        f"/api/v1/harness-generations/artifacts/{result.json()['artifact_handle']}/", **auth,
    )
    assert artifact.json()["receipt"]["source_event_count"] == 2
    assert artifact.json()["replacement_text"] == "Check sources.\nKeep attribution."
    assert b"secret-journal-data" not in artifact.content

    cancel_url = f"{url}local-registration/cancel/"
    for _ in range(2):
        cancellation = client.post(cancel_url, data=json.dumps({"reason": "source retired"}),
                                   content_type="application/json", **auth)
        assert cancellation.status_code == 200
        assert cancellation.json()["status"] == "cancelled"
        assert cancellation.json()["manifest_digest"] == manifest["manifest_digest"]
        assert cancellation.json()["budget_spent_units"] == 0.0
    retired = HarnessExperimentJob.objects.get(pk=job_id)
    assert retired.local_inputs_json is None
    assert retired.checkpoint_json == {}
    assert retired.artifacts.get().quarantined
    assert client.get(f"/api/v1/harness-generations/artifacts/{retired.artifact_handle}/", **auth).status_code in (403, 404)
    assert submit({}).json()["status"] == "cancelled"
    retired.refresh_from_db()
    assert retired.local_inputs_json is None


@pytest.mark.parametrize("split", [True, 0, 3, 4])
def test_invalid_restart_refused_before_provider_access(split, settings, monkeypatch, tmp_path):
    """A split must leave at least one mutation on each side of the checkpoint."""
    from types import SimpleNamespace

    from apps.harness_generations import providers

    settings.HARNESS_EVOLUTION_PROFILE_DIR = str(tmp_path)
    profile = {
        "component_id": "turn-output-policy", "component_role": "foreground-output-policy",
        "files": {}, "iterations": 3, "restart_after": split,
    }
    monkeypatch.setattr(providers, "_load_profile", lambda job, root: profile)
    monkeypatch.setattr(providers, "_authorize_live_optimizer", lambda job: pytest.fail("access requested"))
    job = SimpleNamespace(
        pk="blocked", local_inputs_json=None, locality="hosted_control_plane",
        optimizer_pin=providers.OPENEVOLVE_PIN, purpose="hosted_structural_optimization",
    )
    assert providers.registered_provider(job) is None


@pytest.mark.django_db(transaction=True)
def test_structural_result_waits_for_cost_without_repeating_search(monkeypatch):
    from apps.harness_generations import providers
    from apps.harness_generations.worker import execute_experiment_job

    tenant = Tenant.objects.create(slug="delayed-meter", display_name="Delayed metering")
    job = HarnessExperimentJob.objects.create(
        tenant=tenant, experiment_id="delayed", idempotency_key="delayed",
        harness_id="synthetic", manifest_digest="sha256:" + "1" * 64,
        incumbent_composition_digest="sha256:" + "2" * 64,
        objective_digest="sha256:" + "3" * 64, incumbent_ordinal=1,
        evaluator_pin="search", optimizer_pin=providers.OPENEVOLVE_PIN, budget_ceiling_units=1,
    )
    token = str(job.pk)
    calls = []
    costs = iter([None, 0.25])

    def search(self):
        calls.append(token)
        return "structural_output_policy", '{"proposal":1}', {"external_cost_units": None}

    monkeypatch.setattr(providers.RegisteredOptimizerProvider, "_structural", search)
    provider = providers.RegisteredOptimizerProvider(
        {"component_id": "turn-output-policy"}, {},
        providers.OptimizerAccess(token, 1.0, {}, lambda: next(costs)),
    )
    for _ in range(2):
        pending = execute_experiment_job(token, provider)
        assert pending.budget_spent_units is None
        assert not pending.artifacts.exists()
    assert provider.poll_existing("another-job") is None
    completed = execute_experiment_job(token, provider)
    assert completed.status == "completed"
    assert calls == [token] and completed.launch_count == 1
    assert completed.budget_spent_units == 0.25
    artifact = json.loads(bytes(completed.artifacts.get().payload_bytes))
    assert artifact["receipt"]["external_cost_units"] == 0.25
    assert artifact["replacement_text"] == '{"proposal":1}'


def test_live_provider_refuses_missing_or_cross_boundary_profile(settings, tmp_path):
    from types import SimpleNamespace

    from apps.harness_generations.providers import registered_provider

    root = tmp_path / "profiles"
    root.mkdir()
    settings.HARNESS_EVOLUTION_PROFILE_DIR = str(root)
    settings.HARNESS_EVOLUTION_LOCAL_DEPLOYMENT = False
    job = SimpleNamespace(
        pk="absent", local_inputs_json=None, locality="hosted_control_plane",
        manifest_digest="sha256:" + "0" * 64,
    )
    assert registered_provider(job) is None
    outside = tmp_path / "not-a-profile"
    outside.write_text("{}")
    (root / ("0" * 64 + ".json")).symlink_to(outside)
    assert registered_provider(job) is None
    job.manifest_digest = "invalid"
    assert registered_provider(job) is None
    job.locality = "local_only"
    assert registered_provider(job) is None
    job.locality = "external_gpu_worker"
    assert registered_provider(job) is None
