"""Pinned contracts, schemas, and Rust-compatible callback MAC for Harness Generations 1.0.

Matches `rustyred-thg-server::harness_generations_api` (`DjangoExperimentClient` +
`compute_callback_mac`) and S0 reconciled upstream pins.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any

from ninja import Schema
from pydantic import Field

# Exact S0 reconciled external pins (never use floating `latest`).
OPENEVOLVE_PIN = "openevolve==0.4.1"
DSPY_PIN = "dspy==3.5.0"
GEPA_PIN = "gepa==0.1.4"
HUGINN_MODEL_ID = "tomg-group-umd/huginn-0125"
HUGINN_MODEL_REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"


def sha256_prefixed(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def compute_callback_mac(
    secret: str,
    experiment_id: str,
    artifact_sha256: str,
    incumbent_digest: str,
) -> str:
    """Compute authenticated callback digest matching Rust `compute_callback_mac` byte-for-byte."""
    hasher = hashlib.sha256()
    hasher.update(b"theorem.harness.callback/v1:")
    hasher.update(secret.encode("utf-8"))
    hasher.update(b":")
    hasher.update(experiment_id.encode("utf-8"))
    hasher.update(b":")
    hasher.update(artifact_sha256.encode("utf-8"))
    hasher.update(b":")
    hasher.update(incumbent_digest.encode("utf-8"))
    return hasher.hexdigest()


def verify_callback_mac(
    secret: str,
    experiment_id: str,
    artifact_sha256: str,
    incumbent_digest: str,
    signature_hex: str,
) -> bool:
    expected = compute_callback_mac(secret, experiment_id, artifact_sha256, incumbent_digest)
    return hmac.compare_digest(expected.encode("ascii"), signature_hex.strip().encode("ascii"))


class ExperimentSubmitSchema(Schema):
    experiment_id: str
    idempotency_key: str
    tenant_id: str
    harness_id: str
    incumbent_ordinal: int = Field(ge=1)
    incumbent_composition_digest: str
    objective_digest: str
    pinned_source_digests: dict[str, str] = Field(default_factory=dict)
    evaluator_pin: str
    optimizer_pin: str
    budget_ceiling_units: float = Field(gt=0.0)
    manifest_digest: str


class ExperimentJobHandleSchema(Schema):
    job_id: str
    experiment_id: str
    manifest_digest: str
    status: str
    launch_count: int
    provider_launch_token: str | None = None
    artifact_handle: str | None = None
    artifact_sha256: str | None = None
    violations: list[dict[str, Any]] = Field(default_factory=list)
    error_detail: str = ""


class CancelExperimentSchema(Schema):
    reason: str = "cancelled_by_caller"


class ErrorRefusalSchema(Schema):
    code: str
    detail: str
