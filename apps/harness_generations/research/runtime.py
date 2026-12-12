"""Shipped operator research runtimes. No plan can select or load Python code."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import quote, urlsplit

import httpx

from ..contract_values import HUGINN_MODEL_ID, HUGINN_MODEL_REVISION, canonical_json_bytes, sha256_prefixed
from .study import Run


def _digest(data):
    return sha256_prefixed(canonical_json_bytes(data))


def _records(directory, name, payload):
    # Publish a complete immutable receipt. A process loss cannot leave a partial final file.
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        staged = Path(staging) / "receipt"
        with staged.open("x", encoding="utf-8") as output:
            json.dump(payload, output, sort_keys=True, allow_nan=False)
            output.flush()
            os.fsync(output.fileno())
        os.link(staged, directory / f"{name}.json")
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _number(value, *, integer=False, lower=0, upper=float("inf")):
    if type(value) not in ((int,) if integer else (int, float)) or not lower <= value <= upper:
        raise ValueError("operator study has an invalid numeric bound")
    return value


def validate_continual(plan):
    seen = set()
    for name in ("batch_a", "batch_b", "prior", "new"):
        ids = plan[f"{name}_lineage_ids"]
        if not isinstance(ids, list) or not ids or any(type(x) is not str or not x.strip() for x in ids):
            raise ValueError("each restricted corpus requires causal lineage IDs")
        if set(ids) & seen or len(set(ids)) != len(ids):
            raise ValueError("duplicate or overlapping causal lineage")
        seen.update(ids)
    if (set(plan["training"]) != set(plan["batch_a_lineage_ids"] + plan["batch_b_lineage_ids"])
        or set(plan["tasks"]) != set(plan["prior_lineage_ids"] + plan["new_lineage_ids"])):
        raise ValueError("data must match the preregistered causal lineage splits")
    if any(type(text) is not str or not text.strip() or len(text.encode()) > 16384
           for text in plan["training"].values()):
        raise ValueError("missing or oversized approved training text")
    for task in plan["tasks"].values():
        if set(task) != {"prompt", "expected"} or any(
            type(text) is not str or not text.strip() or len(text.encode()) > 16384
            for text in task.values()
        ):
            raise ValueError("invalid protected exact-text task")
        if task["prompt"] in plan["training"].values():
            raise ValueError("assessment prompt duplicated in training")
    _number(plan["training_steps_per_batch"], integer=True, lower=1, upper=100)
    _number(plan["max_input_tokens"], integer=True, lower=2, upper=4096)
    _number(plan["max_new_tokens"], integer=True, lower=1, upper=256)
    _number(plan["recurrence_depth"], integer=True, lower=1, upper=32)
    _number(plan["budget_per_run"], lower=1, upper=8192)
    _number(plan["seed"], integer=True, lower=0, upper=2**32 - 1)
    _number(plan["minimum_useful_effect"], lower=1e-12, upper=1)
    _number(plan["max_prior_success_drop"], lower=0, upper=1)
    if plan["budget_per_run"] < plan["max_input_tokens"] + plan["max_new_tokens"]:
        raise ValueError("study budget cannot cover the approved token caps")


class NativeResearchRuntime:
    """Read authenticated ordinary native run journals; never launch or relabel a run."""

    def __init__(self, client, plan, output):
        self.client = client
        self.plan = deepcopy(plan)
        self.output = output
        ids = plan["holdout_lineage_ids"]
        training = plan["training_lineage_ids"]
        if (not isinstance(ids, list) or not isinstance(training, list)
                or any(type(x) is not str or not x.strip() for x in ids + training)
                or set(ids) & set(training)):
            raise ValueError("native study must use independent holdout causal lineages")
        arms = plan["arms"]
        if (not ids or len(ids) != len(set(ids)) or set(ids) != set(plan["tasks"])
                or set(ids) != set(plan["assignments"]) or len(arms) != len(set(arms))):
            raise ValueError("invalid native study assignment")
        run_ids = []
        for lineage, assignments in plan["assignments"].items():
            if set(assignments) != set(arms):
                raise ValueError("each lineage must have one run in every arm")
            for assignment in assignments.values():
                run_id = assignment["run_id"]
                if not re.fullmatch(r"[A-Za-z0-9:._-]{1,180}", run_id):
                    raise ValueError("invalid native run identity")
                run_ids.append(run_id)
            task = plan["tasks"][lineage]
            if any(not isinstance(task[field], str) or not task[field].strip()
                   for field in ("prompt", "expected", "task_family")):
                raise ValueError("invalid restricted native study task")
        if len(run_ids) != len(set(run_ids)):
            raise ValueError("a native run cannot satisfy multiple study cells")

    def _journal(self, run_id):
        events = []
        after = 0
        for _ in range(30):
            response = self.client.get(
                f"/api/chat/v1/runs/{quote(run_id, safe='')}",
                params={"after_seq": after}, follow_redirects=False, timeout=15,
            )
            response.raise_for_status()
            snapshot = response.json()
            if (snapshot["schema"], snapshot["runId"]) != ("theorem.chat.run-snapshot/v1", run_id):
                raise ValueError("invalid native journal receipt identity")
            if snapshot["terminal"] is not True:
                return []
            for event in snapshot["events"]:
                if event["runId"] != run_id or event["seq"] != after + 1 or not event["stateHashAfter"]:
                    raise ValueError("native journal is not contiguous")
                after += 1
                events.append(event)
            if snapshot["nextAfterSeq"] != after:
                raise ValueError("native journal returned an inconsistent cursor")
            if not snapshot["hasMore"]:
                return events
            if not snapshot["events"]:
                raise ValueError("native journal did not advance")
        raise ValueError("native journal exceeded bounded study read")

    def run(self, lineage, arm, budget):
        task = self.plan["tasks"][lineage]
        assignment = self.plan["assignments"][lineage][arm]
        run_id = assignment["run_id"]
        events = self._journal(run_id)
        if not events:
            return Run(None, None, False, {"run_id": run_id, "unavailable": "not_terminal"})
        by_kind = {}
        for event in events:
            by_kind.setdefault(event["sourceEventType"], []).append(event["payload"])
        created, = by_kind["RUN.CREATED"]
        _validate_native_scope(created, task, assignment)
        if not by_kind.get("RUN.CLOSED") or not by_kind.get("OUTCOME.RECORDED"):
            return Run(None, None, False, {"run_id": run_id, "unavailable": "no_completed_outcome"})
        outcome, = by_kind["OUTCOME.RECORDED"]
        if any(outcome.get(field) != assignment[field] for field in ("model_provider", "model_id")):
            raise ValueError("native foreground model does not match the approved trial")
        tokens = outcome["usage"].get("total_tokens")
        if tokens is not None:
            _number(tokens, integer=True, upper=2**53 - 1)
        audits = by_kind.get("COGNITION.SETTLED", [])
        if len(audits) > 1 or any(audit["tenant_id"] != assignment["tenant_id"] for audit in audits):
            raise ValueError("native cognition audit does not match the run tenant")
        audit = audits[0] if audits else {}
        findings = audit.get("admitted_findings", [])
        pinned_findings = {
            f["finding_id"]: f for f in findings
            if (f.get("model_id"), f.get("model_revision")) == (HUGINN_MODEL_ID, HUGINN_MODEL_REVISION)
        }
        dispositions = audit.get("findings", [])
        if any(f["run_id"] != run_id for f in dispositions):
            raise ValueError("cognition dispositions are outside the run")
        used = {f["finding_id"] for f in dispositions if f["disposition"] == "used_by_primary"}
        for finding in findings:
            if finding["run_id"] != run_id or finding["tenant_id"] != assignment["tenant_id"]:
                raise ValueError("cognition finding is outside the run")
        texts = _final_parts(by_kind.get("CHAT.MESSAGE.PART", []))
        return Run(
            (float(texts == task["expected"].strip()) if texts else None)
            if outcome["accepted"] is True else 0.0, tokens,
            # Native journals currently prove a mounted composition and sometimes
            # admitted findings, not the preconfigured treatment or equal budget.
            False,
            {"run_id": run_id, "journal_digest": _digest(events), "task_family": task["task_family"],
             "cognition_settled": bool(audits),
             "admitted_huginn_findings": len(pinned_findings) if audits else None,
             "observed_huginn_use": len(used & pinned_findings.keys()) if audits else None,
             "adapter_digests_seen": sorted({
                 f["adapter_digest"] for f in pinned_findings.values() if f.get("adapter_digest")
             }),
             "cognition_cost_units": audit.get("telemetry", {}).get("budget_spent_by_run", {}).get(run_id),
             "missing_arm_attestation": True},
        )

    def record(self, result):
        _records(self.output, "native-study", {"plan_digest": _digest(self.plan), "result": result})


def _validate_native_scope(created, task, assignment):
    if created["task"] != task["prompt"]:
        raise ValueError("native run prompt does not match the frozen workload")
    scope = created["scope"]
    pin = scope["harness_generation"]
    if (scope["tenant_slug"] != assignment["tenant_id"]
        or scope["deployment_id"] != assignment["deployment_id"]
        or any(pin[field] != assignment[field] for field in (
            "run_id", "harness_id", "generation_ordinal", "composition_digest",
        ))):
        raise ValueError("native run composition or deployment does not match the approved arm")


def _final_parts(payloads):
    parts = {}
    for payload in payloads:
        part = payload["part"]
        if part["type"] == "text" and part.get("purpose") in (None, "answer"):
            parts[part["partId"]] = part
    return "\n\n".join(part["text"] for part in parts.values() if part.get("status") == "complete").strip()


def load_operator_study(study_id):
    """Fixed implementations behind explicit operator-only live entrypoints."""
    gate = {"HG_R03": "THEOREM_RUN_HUGINN_LORA", "HG_R04": "THEOREM_RUN_RESEARCH_STUDY",
            "HG_R05": "THEOREM_RUN_RESEARCH_STUDY"}[study_id]
    if os.environ.get(gate) != "1":
        raise ValueError("operator study gate is closed")
    plan_path = Path(os.environ[f"THEOREM_{study_id}_PLAN_JSON"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    output = Path(os.environ["THEOREM_PROTECTED_RESEARCH_OUTPUT"])
    if not output.is_dir():
        raise ValueError("operator-private study output directory is required")
    if study_id == "HG_R03":
        from .huginn_training import HuginnContinualRuntime

        return plan, HuginnContinualRuntime(plan, output)
    origin = os.environ["THEOREM_PROTECTED_RESEARCH_NATIVE_ORIGIN"]
    address = urlsplit(origin)
    if (not address.hostname or address.username is not None or address.password is not None
        or address.path not in {"", "/"} or address.query or address.fragment
        or not (address.scheme == "https" or address.scheme == "http"
                and address.hostname in {"127.0.0.1", "::1"})):
        raise ValueError("research requires an operator-pinned HTTPS or loopback origin")
    credential = Path(os.environ["THEOREM_PROTECTED_RESEARCH_TOKEN_FILE"]).read_text().strip()
    if not credential or any(c.isspace() for c in credential):
        raise ValueError("invalid private operator token")
    client = httpx.Client(base_url=origin, headers={"Authorization": "Bearer " + credential}, trust_env=False)
    return plan, NativeResearchRuntime(client, plan, output)
