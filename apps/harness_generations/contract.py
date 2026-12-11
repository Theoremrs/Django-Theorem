"""Pinned contracts, schemas, and Rust-compatible callback MAC for Harness Generations 1.0.

Matches `rustyred-thg-server::harness_generations_api` (`DjangoExperimentClient` +
`compute_callback_mac`) and S0 reconciled upstream pins.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any, Literal

from ninja import Schema
from pydantic import ConfigDict, Field

# Exact S0 reconciled external pins (never use floating `latest`).
DETERMINISTIC_PIN = "theorem.deterministic-text/v1"
DETERMINISTIC_EVALUATOR = "theorem.duplicate-instructions/v1"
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
        allow_nan=False,
    ).encode("utf-8")


def compute_callback_mac(
    secret: str,
    tenant_id: str,
    harness_id: str,
    experiment_id: str,
    manifest_digest: str,
    artifact_handle: str,
    artifact_sha256: str,
) -> str:
    """Authenticate the tenant, experiment and exact immutable artifact identity."""
    payload = canonical_json_bytes([
        "theorem.harness.callback/v2", tenant_id, harness_id, experiment_id,
        manifest_digest, artifact_handle, artifact_sha256,
    ])
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


class LocalInputsSchema(Schema):
    model_config = ConfigDict(extra="forbid")

    component_id: Literal["turn-instructions"]
    component_role: Literal["foreground"]
    seed: str = Field(min_length=1, max_length=16 * 1024)
    journals: dict[str, str]


class ExperimentSubmitSchema(Schema):
    experiment_id: str = Field(min_length=1, max_length=128)
    idempotency_key: str = Field(min_length=1, max_length=160)
    tenant_id: str = Field(min_length=1, max_length=160)
    harness_id: str = Field(min_length=1, max_length=128)
    incumbent_ordinal: int = Field(ge=1)
    incumbent_composition_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    objective_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    objective: dict[str, Any]
    purpose: Literal["local_candidate_discovery", "hosted_structural_optimization", "semantic_prompt_optimization", "neural_adapter_training"]
    locality: Literal["local_only", "hosted_control_plane", "external_gpu_worker"]
    pinned_source_digests: dict[str, str] = Field(default_factory=dict)
    evaluator_pin: str = Field(min_length=1, max_length=160)
    optimizer_pin: str = Field(min_length=1, max_length=160)
    budget_ceiling_units: float = Field(gt=0.0, allow_inf_nan=False)
    manifest_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    local_inputs: LocalInputsSchema | None = None


class ExperimentJobHandleSchema(Schema):
    job_id: str
    experiment_id: str
    manifest_digest: str
    status: str
    launch_count: int
    launch_claimed: bool = False
    budget_spent_units: float | None = None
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
