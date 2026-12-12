"""HG-A37 — Corrupt artifact bytes, quarantined artifact refusal, and unauthorized scope refusal."""

from __future__ import annotations

import pytest
from django.test import Client, override_settings

from apps.harness_generations.contract import OPENEVOLVE_PIN, sha256_prefixed
from apps.harness_generations.models import (
    HarnessExperimentJob,
    HarnessImmutableArtifact,
)
from apps.keys.auth import EVOLUTION_READ_SCOPE
from apps.keys.mint import mint_api_key
from apps.tenancy.models import Tenant


@pytest.mark.django_db
@override_settings(ROOT_URLCONF="apps.harness_generations.urls")
def test_hg_a37_corrupt_and_quarantined_artifacts_refused_on_readback():
    tenant = Tenant.objects.create(slug="tenant-a37", display_name="Tenant A37")
    other_tenant = Tenant.objects.create(slug="tenant-a37-other", display_name="Other Tenant")
    key = mint_api_key(tenant, scopes=[EVOLUTION_READ_SCOPE], label="reader")
    other_key = mint_api_key(other_tenant, scopes=[EVOLUTION_READ_SCOPE], label="other-reader")
    client = Client()

    job = HarnessExperimentJob.objects.create(
        tenant=tenant,
        status=HarnessExperimentJob.Status.COMPLETED,
        experiment_id="exp-a37",
        harness_id="hrn_a37",
        idempotency_key="idem-a37",
        manifest_digest="sha256:" + ("1" * 64),
        incumbent_ordinal=1,
        incumbent_composition_digest="sha256:" + ("2" * 64),
        objective_digest="sha256:" + ("3" * 64),
        evaluator_pin="eval-v1",
        optimizer_pin=OPENEVOLVE_PIN,
        budget_ceiling_units=3.0,
    )

    good_bytes = b'{"valid": true}'
    HarnessImmutableArtifact.objects.create(
        tenant=tenant,
        job=job,
        handle="art-corrupt",
        sha256_digest=sha256_prefixed(good_bytes),
        byte_length=len(good_bytes),
        payload_bytes=b'{"tampered": true}',
    )
    HarnessImmutableArtifact.objects.create(
        tenant=tenant,
        job=job,
        handle="art-quarantined",
        sha256_digest=sha256_prefixed(good_bytes),
        byte_length=len(good_bytes),
        payload_bytes=good_bytes,
        quarantined=True,
        quarantine_reason="source consent revoked",
    )
    HarnessImmutableArtifact.objects.create(
        tenant=tenant,
        job=job,
        handle="art-valid",
        sha256_digest=sha256_prefixed(good_bytes),
        byte_length=len(good_bytes),
        payload_bytes=good_bytes,
    )

    headers = {"HTTP_AUTHORIZATION": f"Bearer {key.plaintext}"}
    # Corrupt stored bytes MUST refuse (422) rather than returning tampered data!
    assert client.get("/api/v1/harness-generations/artifacts/art-corrupt/", **headers).status_code == 422
    # Quarantined artifact MUST refuse (403)!
    assert client.get("/api/v1/harness-generations/artifacts/art-quarantined/", **headers).status_code == 403
    # Cross-tenant read MUST refuse (404)!
    other_headers = {"HTTP_AUTHORIZATION": f"Bearer {other_key.plaintext}"}
    assert client.get("/api/v1/harness-generations/artifacts/art-valid/", **other_headers).status_code == 404
    # Valid authorized artifact reads back cleanly!
    ok = client.get("/api/v1/harness-generations/artifacts/art-valid/", **headers)
    assert ok.status_code == 200
    assert ok.content == good_bytes
