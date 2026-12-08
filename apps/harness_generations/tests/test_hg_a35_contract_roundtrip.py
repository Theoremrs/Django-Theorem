"""HG-A35 — Authenticated experiment contract round-trip, idempotency, SHA-256 readback, and MAC parity."""

from __future__ import annotations

import json

import pytest
from django.test import Client, override_settings

from apps.harness_generations.contract import (
    OPENEVOLVE_PIN,
    compute_callback_mac,
    sha256_prefixed,
    verify_callback_mac,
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

    # Verify Rust-compatible authenticated callback MAC round-trip.
    mac = compute_callback_mac(
        "theorem-local-dev-callback-secret",
        "exp-a35-001",
        body["artifact_sha256"],
        manifest["incumbent_composition_digest"],
    )
    assert verify_callback_mac(
        "theorem-local-dev-callback-secret",
        "exp-a35-001",
        body["artifact_sha256"],
        manifest["incumbent_composition_digest"],
        mac,
    )
    assert not verify_callback_mac(
        "theorem-local-dev-callback-secret",
        "exp-a35-001",
        body["artifact_sha256"],
        manifest["incumbent_composition_digest"],
        "0" * 64,
    )
