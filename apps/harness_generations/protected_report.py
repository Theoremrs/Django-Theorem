"""Private evaluator orchestration. Never import this into an optimizer launch."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import httpx

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


@dataclass(frozen=True)
class Deployment:
    ordinal: int
    digest: str


@dataclass(frozen=True)
class EvaluationBinding:
    deployment_id: str
    tenant_id: str
    harness_id: str
    incumbent: Deployment
    candidate: Deployment

    def wire(self) -> dict:
        for deployment in (self.incumbent, self.candidate):
            if deployment.ordinal < 1 or not re.fullmatch(r"sha256:[0-9a-f]{64}", deployment.digest):
                raise ValueError("invalid deployment identity")
        if not all(s.strip() for s in (self.deployment_id, self.tenant_id, self.harness_id)):
            raise ValueError("deployment, tenant and harness are required")
        return {
            "deployment_id": self.deployment_id,
            "tenant_id": self.tenant_id,
            "harness_id": self.harness_id,
            "candidate_digest": self.candidate.digest,
            "incumbent_ordinal": self.incumbent.ordinal,
            "incumbent_digest": self.incumbent.digest,
        }


@dataclass(frozen=True)
class TrialScope:
    deployment_id: str
    tenant_id: str
    harness_id: str
    revision: Deployment
    plan_id: str
    causal_lineage_id: str
    task_family: str
    model_binding_key: str


@dataclass(frozen=True)
class TrialResult:
    scope: TrialScope
    outcome: str
    authority: bool
    correctness: bool
    cost_units: float | None = None
    latency_ms: int | None = None
    run_id: str | None = None

    def validate(self, expected: TrialScope) -> None:
        if self.scope != expected:
            raise ValueError("trial ran against a different deployment or plan scope")
        if self.outcome not in {"success", "failure", "timeout", "unknown"}:
            raise ValueError("unexpected trial outcome")
        if type(self.authority) is not bool or type(self.correctness) is not bool:
            raise ValueError("protected gates require explicit boolean results")
        if self.cost_units is not None and (not math.isfinite(self.cost_units) or self.cost_units < 0):
            raise ValueError("invalid measured cost")
        if self.latency_ms is not None and (type(self.latency_ms) is not int or self.latency_ms < 0):
            raise ValueError("invalid measured latency")


def _json(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _seal(key: Ed25519PrivateKey, kind: str, payload: dict) -> dict[str, str]:
    raw = _json(payload)
    domain = f"theorem.generations.evaluation-{kind}/v1\n"
    return {"payload_utf8": raw, "signature_hex": key.sign((domain + raw).encode()).hex()}


def _observation(plan: dict, lineage: str, incumbent: TrialResult, candidate: TrialResult) -> dict:
    return {
        "observation_id": f"{plan['plan_id']}:{lineage}",
        "causal_lineage_id": lineage,
        "role": "independent_holdout",
        "task_family": plan["task_family"],
        "model_binding_key": plan["model_binding_key"],
        "incumbent_outcome": incumbent.outcome,
        "candidate_outcome": candidate.outcome,
        "incumbent_cost_units": incumbent.cost_units,
        "candidate_cost_units": candidate.cost_units,
        "incumbent_latency_ms": incumbent.latency_ms,
        "candidate_latency_ms": candidate.latency_ms,
        "hard_gates": [
            {"gate_name": "authority", "passed": candidate.authority},
            {"gate_name": "correctness", "passed": candidate.correctness},
        ],
    }



@dataclass(frozen=True)
class ReportOutbox:
    """Evaluator-private durable local volume, never mounted by optimizers."""
    directory: Path

    def _sync_directory(self) -> None:
        descriptor = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def read(self, slot: str) -> dict[str, str] | None:
        try:
            return json.loads((self.directory / f"{slot}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def claim(self, slot: str) -> None:
        try:
            fd = os.open(self.directory / f"{slot}.claim", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise RuntimeError("trial execution is in progress or unresolved; reconcile before retrying") from exc
        os.close(fd)
        self._sync_directory()

    def write(self, slot: str, envelope: dict[str, str]) -> None:
        with tempfile.NamedTemporaryFile(dir=self.directory, mode="w", encoding="utf-8") as tmp:
            tmp.write(_json(envelope))
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name, self.directory / f"{slot}.json")
            self._sync_directory()


def evaluate_and_publish(
    binding: EvaluationBinding,
    plan: dict,
    *,
    key: Ed25519PrivateKey,
    publish: Callable[[str, dict[str, str]], None],
    outbox: ReportOutbox,
    run_trial: Callable[[TrialScope, dict], TrialResult],
    trial_manifest: dict[str, dict[str, str]] | None = None,
    scorer_expected: dict[str, str] | None = None,
) -> None:
    """Register before running. A publish failure must raise; no optimizer data is trusted.

    Only the protected evaluator owner supplies the signing key, authenticated
    native publisher, frozen holdout plan and exact deployment trial runner.
    """
    wire = binding.wire()
    frozen_json = _json(plan)
    frozen = json.loads(frozen_json)
    for field in ("plan_id", "task_family", "model_binding_key"):
        if not isinstance(frozen[field], str) or not frozen[field].strip():
            raise ValueError(f"invalid {field}")
    holdout = frozen["holdout_lineage_ids"]
    training = frozen["training_lineage_ids"]
    for ids in (holdout, training):
        if not isinstance(ids, list) or any(not isinstance(i, str) or not i.strip() for i in ids):
            raise ValueError("invalid causal lineage list")
    if not holdout or len(holdout) != len(set(holdout)) or set(holdout) & set(training):
        raise ValueError("holdout must contain unique independent causal lineages")
    frozen["holdout_lineage_ids"] = sorted(holdout)
    frozen["training_lineage_ids"] = sorted(set(training))
    frozen_json = _json(frozen)
    plan_payload = {**wire, "plan": frozen}
    if trial_manifest is not None:
        plan_payload["trial_manifest"] = trial_manifest
    slot = hashlib.sha256(_json({**wire, "plan_id": frozen["plan_id"]}).encode()).hexdigest()
    publish("plan", _seal(key, "plan", plan_payload))
    pending = outbox.read(slot)
    if pending is not None:
        raw = pending["payload_utf8"]
        key.public_key().verify(
            bytes.fromhex(pending["signature_hex"]),
            ("theorem.generations.evaluation-report/v1\n" + raw).encode(),
        )
        payload = json.loads(raw)
        if any(payload.get(field) != value for field, value in wire.items()) or (
            payload.get("plan_id") != frozen["plan_id"]
        ):
            raise ValueError("outbox report does not match the frozen plan scope")
        publish("report", pending)
        return
    outbox.claim(slot)
    observations = []
    trial_runs = {}
    for lineage in sorted(holdout):
        incumbent_scope = TrialScope(
            binding.deployment_id, binding.tenant_id, binding.harness_id, binding.incumbent,
            frozen["plan_id"], lineage, frozen["task_family"], frozen["model_binding_key"],
        )
        incumbent = run_trial(incumbent_scope, json.loads(frozen_json))
        incumbent.validate(incumbent_scope)
        if not incumbent.authority or not incumbent.correctness:
            raise ValueError("incumbent failed protected baseline checks")
        candidate_scope = replace(incumbent_scope, revision=binding.candidate)
        candidate = run_trial(candidate_scope, json.loads(frozen_json))
        candidate.validate(candidate_scope)
        observations.append(_observation(frozen, lineage, incumbent, candidate))
        if trial_manifest is not None:
            if not incumbent.run_id or not candidate.run_id or incumbent.run_id == candidate.run_id:
                raise ValueError("a protected pair requires two distinct native run receipts")
            trial_runs[lineage] = {"incumbent": incumbent.run_id, "candidate": candidate.run_id}
    report_payload = {**wire, "plan_id": frozen["plan_id"], "observations": observations}
    if trial_manifest is not None:
        report_payload["trial_runs"] = trial_runs
        report_payload["scorer_expected"] = scorer_expected
    report = _seal(key, "report", report_payload)
    outbox.write(slot, report)
    publish("report", report)


class NativeEvaluationPublisher:
    """Publish to one configured native origin with evaluator-owned authentication."""

    def __init__(self, client: httpx.Client, binding: EvaluationBinding) -> None:
        self.client = client
        binding.wire()
        self.path = (
            "/api/generations/v1/harnesses/"
            f"{quote(binding.harness_id, safe='')}/candidates/{quote(binding.candidate.digest, safe='')}"
        )

    def __call__(self, kind: str, envelope: dict[str, str]) -> None:
        route = {"plan": "evaluation-plan", "report": "evaluate"}[kind]
        digest = hashlib.sha256(envelope["payload_utf8"].encode()).hexdigest()
        response = self.client.post(
            f"{self.path}/{route}", json=envelope, follow_redirects=False,
            headers={"idempotency-key": f"eval-{kind}-{digest}"},
        )
        response.raise_for_status()
        if response.status_code not in {200, 201, 204}:
            raise ValueError("native evaluator registration/publication did not commit")
