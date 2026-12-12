"""HG-A35 — Authenticated experiment contract round-trip, idempotency, SHA-256 readback, and MAC parity."""

from __future__ import annotations

import json

import pytest
from django.test import Client, override_settings

from apps.harness_generations.contract import (
    OPENEVOLVE_PIN,
    compute_callback_mac,
    sha256_prefixed,
)
from apps.harness_generations.models import HarnessExperimentJob
from apps.harness_generations.worker import (
    ProviderLaunchResult,
    execute_experiment_job,
)
from apps.keys.auth import EVOLUTION_WILDCARD_SCOPE
from apps.keys.mint import mint_api_key
from apps.tenancy.models import Tenant


class CountingProvider:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.launches = 0

    def launch(self, job: HarnessExperimentJob) -> ProviderLaunchResult:
        self.launches += 1
        return ProviderLaunchResult(
            launch_token=f"launch-{job.experiment_id}-{self.launches}",
            candidate_bytes=self.payload,
            cost_units=1.25,
        )

    def poll_existing(self, launch_token: str) -> ProviderLaunchResult:
        return ProviderLaunchResult(
            launch_token=launch_token,
            candidate_bytes=self.payload,
            cost_units=1.25,
        )


@pytest.mark.django_db
@override_settings(ROOT_URLCONF="apps.harness_generations.urls")
def test_hg_a35_experiment_submit_idempotency_and_sha256_artifact_readback():
    tenant = Tenant.objects.create(slug="tenant-hg-a35", display_name="Tenant HG A35")
    key = mint_api_key(tenant, scopes=[EVOLUTION_WILDCARD_SCOPE], label="hg-a35")
    client = Client()
    headers = {"HTTP_AUTHORIZATION": f"Bearer {key.plaintext}"}

    manifest = {
        "experiment_id": "exp-a35-001",
        "idempotency_key": "idem-a35-001",
        "tenant_id": tenant.slug,
        "harness_id": "hrn_abc123",
        "incumbent_ordinal": 1,
        "incumbent_composition_digest": "sha256:" + ("1" * 64),
        "objective_digest": "sha256:" + ("2" * 64),
        "pinned_source_digests": {"exp-1": "sha256:" + ("3" * 64)},
        "evaluator_pin": "eval-v1",
        "optimizer_pin": OPENEVOLVE_PIN,
        "budget_ceiling_units": 5.0,
        "manifest_digest": "sha256:" + ("4" * 64),
        "purpose": "hosted_structural_optimization",
        "locality": "hosted_control_plane",
        "objective": {
            "tenant_id": tenant.slug,
            "harness_id": "hrn_abc123",
            "objective_digest": "sha256:" + ("2" * 64),
            "requested_purpose": "hosted_structural_optimization",
            "requested_locality": "hosted_control_plane",
            "max_budget_units": 5.0,
            "selected_experience_ids": ["exp-1"],
        },
    }

    r1 = client.post(
        "/api/v1/harness-generations/experiments/",
        data=json.dumps(manifest),
        content_type="application/json",
        HTTP_IDEMPOTENCY_KEY="idem-a35-001",
        **headers,
    )
    assert r1.status_code == 201, r1.content
    j1 = r1.json()

    # Exact idempotent replay returns same job without duplicating rows.
    r2 = client.post(
        "/api/v1/harness-generations/experiments/",
        data=json.dumps(manifest),
        content_type="application/json",
        HTTP_IDEMPOTENCY_KEY="idem-a35-001",
        **headers,
    )
    assert r2.status_code == 200
    assert r2.json()["job_id"] == j1["job_id"]

    # Conflicting manifest digest with reused key returns 409 Conflict.
    conflicting = dict(manifest, manifest_digest="sha256:" + ("9" * 64))
    r_conflict = client.post(
        "/api/v1/harness-generations/experiments/",
        data=json.dumps(conflicting),
        content_type="application/json",
        HTTP_IDEMPOTENCY_KEY="idem-a35-001",
        **headers,
    )
    assert r_conflict.status_code == 409

    # Reusing the same manifest digest cannot change frozen execution fields.
    edited_objective = dict(manifest["objective"], goal_description="replacement")
    changed = client.post(
        "/api/v1/harness-generations/experiments/",
        data=json.dumps(dict(manifest, objective=edited_objective)),
        content_type="application/json",
        **headers,
    )
    assert changed.status_code == 409

    # Run bounded worker once -> produces SHA-256 verified immutable artifact.
    cand_bytes = json.dumps({"candidate_version": 2, "components": {}}).encode("utf-8")
    provider = CountingProvider(cand_bytes)
    done = execute_experiment_job(j1["job_id"], provider)
    assert done.status == HarnessExperimentJob.Status.COMPLETED
    assert done.launch_count == 1
    assert provider.launches == 1

    # Read job status and verify exact readback bytes + digest!
    r_get = client.get("/api/v1/harness-generations/experiments/exp-a35-001/", **headers)
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["launch_count"] == 1
    assert body["artifact_sha256"] == sha256_prefixed(cand_bytes)

    r_art = client.get(f"/api/v1/harness-generations/artifacts/{body['artifact_handle']}/", **headers)
    assert r_art.status_code == 200
    assert r_art.content == cand_bytes
    assert r_art["X-Artifact-Sha256"] == sha256_prefixed(cand_bytes)



def test_hg_a35_callback_matches_independent_v2_hmac_vector():
    fields = ("tenant-ü", "harness", "experiment", "manifest", "handle", "sha256:digest")
    assert compute_callback_mac("qualified-secret", *fields) == (
        "416402b82957fa9e601df17f13ea0a66204a5b478bfbfda574c5a850278cabb9"
    )


@pytest.mark.django_db(transaction=True)
def test_hg_a35_callback_delivery_waits_for_ack_and_replays_exact_signed_artifact(settings):
    import httpx

    from apps.harness_generations.tasks import send_completion_callback

    tenant = Tenant.objects.create(slug="callback-delivery", display_name="Callback tenant")
    job = HarnessExperimentJob.objects.create(
        tenant=tenant, callback_tenant_id=tenant.slug,
        experiment_id="exp-callback", harness_id="hrn-callback",
        idempotency_key="callback-test", manifest_digest="sha256:" + "a" * 64,
        incumbent_ordinal=1, incumbent_composition_digest="sha256:" + "b" * 64,
        objective_digest="sha256:" + "c" * 64, evaluator_pin="eval",
        optimizer_pin=OPENEVOLVE_PIN, budget_ceiling_units=5.0,
    )
    settings.HARNESS_EVOLUTION_CALLBACKS = {
        tenant.slug: {"base_url": "https://theorem.test", "secret": "qualification-only-secret"},
    }
    signed_requests = []

    def handle(request):
        assert str(request.url) == (
            "https://theorem.test/api/generations/v1/harnesses/hrn-callback/experiments/exp-callback/callback"
        )
        signed_requests.append(json.loads(request.content))
        return httpx.Response(503 if len(signed_requests) == 1 else 200)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        assert not send_completion_callback(job, client=client)
        completed = execute_experiment_job(str(job.pk), CountingProvider(b'{"candidate":"callback"}'))
        with pytest.raises(httpx.HTTPStatusError):
            send_completion_callback(completed, client=client)
        job.refresh_from_db()
        assert job.callback_delivered_at is None
        assert send_completion_callback(job, client=client)
        job.refresh_from_db()
        assert job.callback_delivered_at is not None
        assert not send_completion_callback(job, client=client)

    assert signed_requests == [{
        "tenant_id": tenant.slug,
        "artifact_handle": job.artifact_handle,
        "artifact_sha256": job.artifact_sha256,
        "callback_signature_hex": compute_callback_mac(
            "qualification-only-secret", tenant.slug, job.harness_id, job.experiment_id,
            job.manifest_digest, job.artifact_handle, job.artifact_sha256,
        ),
    }] * 2
