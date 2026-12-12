"""Private assessor using protected native execution, never optimizer code."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from types import MappingProxyType
from urllib.parse import quote

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .protected_report import (
    EvaluationBinding, NativeEvaluationPublisher, ReportOutbox, TrialResult,
    TrialScope, _seal, evaluate_and_publish,
)


@dataclass(frozen=True)
class ExactTextTask:
    family = "exact_text"
    prompt: str
    expected: str

    def commitment(self) -> dict[str, str]:
        return {
            "prompt_sha256": hashlib.sha256(self.prompt.encode()).hexdigest(),
            "scorer_sha256": hashlib.sha256(f"{self.family}/v1\n{self.expected}".encode()).hexdigest(),
        }

    def score(self, receipt: dict) -> bool:
        return receipt["answer_sha256"] == hashlib.sha256(self.expected.encode()).hexdigest()


def _canonical(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _nonempty(text: object) -> bool:
    return isinstance(text, str) and bool(text.strip())


def _corpus(prompt: str, documents: dict[str, str]) -> str:
    if not _nonempty(prompt) or not isinstance(documents, dict) or not 1 <= len(documents) <= 32:
        raise ValueError("invalid protected corpus")
    for name, content in documents.items():
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", name)
                or not _nonempty(content)):
            raise ValueError("invalid protected document")
    encoded = _canonical({"prompt": prompt, "documents": documents})
    if len(encoded.encode()) > 16 * 1024:
        raise ValueError("oversize protected corpus")
    return encoded


def _check_facts(facts: dict) -> None:
    if not isinstance(facts, dict) or not facts or not all(
        _nonempty(k) and _nonempty(v) for k, v in facts.items()
    ):
        raise ValueError("expected nonempty string facts")


def _rubric(expected: dict, documents: dict[str, str]) -> str:
    if not isinstance(expected, dict) or expected.keys() != {"sources", "facts"}:
        raise ValueError("expected facts and sources")
    facts, sources = expected["facts"], expected["sources"]
    _check_facts(facts)
    if not isinstance(sources, list) or not 1 <= len(sources) <= 3:
        raise ValueError("expected one to three sources")
    if not all(_nonempty(s) and s in documents for s in sources) or len(set(sources)) != len(sources):
        raise ValueError("expected distinct sources from the task corpus")
    encoded = _canonical({"facts": facts, "sources": sorted(sources)})
    if len(encoded.encode()) > 16 * 1024:
        raise ValueError("oversize protected rubric")
    return encoded


def _check_usage(steps: list[dict], total: int) -> None:
    costs = [step["total_tokens"] for step in steps]
    if any(type(c) is not int or c <= 0 for c in costs) or sum(costs) != total:
        raise ValueError("inconsistent protected evidence usage")


def _read_sources(receipt: dict) -> set[str]:
    steps = receipt.get("steps")
    if not isinstance(steps, list) or not 3 <= len(steps) <= 5:
        raise ValueError("invalid protected evidence steps")
    if (steps[0]["operation"], steps[-1]["operation"]) != ("search", "final"):
        raise ValueError("invalid protected evidence boundaries")
    if any(s["operation"] not in ("search", "read") for s in steps[:-1]):
        raise ValueError("invalid protected evidence operation")
    _check_usage(steps, receipt["usage"]["total_tokens"])
    reads = [s.get("source_sha256") for s in steps if s["operation"] == "read"]
    if not reads or not all(_nonempty(v) and re.fullmatch("[0-9a-f]{64}", v) for v in reads):
        raise ValueError("missing or invalid protected evidence read")
    return set(reads)


class EvidenceLookupTask(ExactTextTask):
    """Freeze private inputs separately from the structured answer and citations."""
    family = "evidence_lookup"

    def __init__(self, prompt: str, documents: dict[str, str], expected: dict) -> None:
        super().__init__(_corpus(prompt, documents), _rubric(expected, documents))

    def score(self, receipt: dict) -> bool:
        reads = _read_sources(receipt)
        sources = json.loads(self.expected)["sources"]
        return super().score(receipt) and all(
            hashlib.sha256(name.encode()).hexdigest() in reads for name in sources
        )


def _check_completion(receipt: dict) -> tuple[str, bool, int | None]:
    run_id = receipt["run_id"]
    if not re.fullmatch(r"harness-evaluation:trial:[0-9a-f]{64}", run_id):
        raise ValueError("invalid native run identity")
    completed = receipt["outcome"]
    output = receipt["answer_sha256"]
    if output is not None and not re.fullmatch(r"[0-9a-f]{64}", output):
        raise ValueError("invalid protected output digest")
    correctness = receipt["correctness"]
    if type(correctness) is not bool or (completed, correctness) not in (("success", True), ("failure", False)):
        raise ValueError("native trial completion did not match its protected gate")
    units = receipt["usage"].get("total_tokens")
    if units is not None and (type(units) is not int or not 0 <= units < 2**53):
        raise ValueError("invalid native trial token receipt")
    return run_id, correctness, units


class NativeTrials:
    """Private, manifest-bound task families. The model sees no rubric or answer."""

    def __init__(
        self, client: httpx.Client, binding: EvaluationBinding, key: Ed25519PrivateKey,
        tasks: dict[str, ExactTextTask],
    ) -> None:
        self.client = client
        self.binding = binding
        self.key = key
        self.tasks = MappingProxyType(dict(tasks))
        self.path = (
            "/api/generations/v1/harnesses/" + quote(binding.harness_id, safe="")
            + "/candidates/" + quote(binding.candidate.digest, safe="") + "/evaluation-trial"
        )

    def _side(self, scope: TrialScope, plan: dict, task: ExactTextTask) -> str:
        binding = self.binding
        if scope.task_family != task.family or any(
            getattr(scope, field) != plan[field]
            for field in ("plan_id", "task_family", "model_binding_key")
        ) or any(getattr(scope, field) != getattr(binding, field)
                 for field in ("tenant_id", "harness_id", "deployment_id")):
            raise ValueError("trial scope does not match protected configuration")
        if scope.revision == binding.incumbent:
            return "incumbent"
        if scope.revision == binding.candidate:
            return "candidate"
        raise ValueError("unregistered trial revision")

    def __call__(self, scope: TrialScope, plan: dict) -> TrialResult:
        binding = self.binding
        task = self.tasks[scope.causal_lineage_id]
        side = self._side(scope, plan, task)
        execution = {
            **binding.wire(), "plan_id": scope.plan_id, "lineage": scope.causal_lineage_id,
            "side": side, "task": task.prompt,
        }
        response = self.client.post(self.path, follow_redirects=False, timeout=45,
                                    json=_seal(self.key, "trial", execution))
        response.raise_for_status()
        receipt = response.json()
        expected_execution = {field: value for field, value in execution.items() if field != "task"}
        expected_execution["prompt_sha256"] = task.commitment()["prompt_sha256"]
        if (receipt["execution"] != expected_execution
                or receipt["composition_digest"] != scope.revision.digest):
            raise ValueError("native trial receipt scope mismatch")
        run_id, correctness, units = _check_completion(receipt)
        score = correctness and task.score(receipt)
        result = TrialResult(
            scope, "success" if score else "failure", receipt["authority"], correctness,
            units, receipt["latency_ms"], run_id,
        )
        result.validate(scope)
        return result


def assess_native(
    client: httpx.Client, binding: EvaluationBinding, plan: dict, *,
    key: Ed25519PrivateKey, tasks: dict[str, ExactTextTask], outbox: ReportOutbox,
) -> None:
    """Evaluate a frozen private corpus via the registered native producer."""
    runner = NativeTrials(client, binding, key, tasks)
    if (set(runner.tasks) != set(plan["holdout_lineage_ids"])
            or any(task.family != plan["task_family"] for task in runner.tasks.values())):
        raise ValueError("protected task corpus does not match the frozen holdout")
    evaluate_and_publish(
        binding, plan, key=key, publish=NativeEvaluationPublisher(client, binding),
        outbox=outbox, run_trial=runner,
        trial_manifest={lineage: task.commitment() for lineage, task in runner.tasks.items()},
        scorer_expected={lineage: task.expected for lineage, task in runner.tasks.items()},
    )


def assess_exact_text(
    client: httpx.Client, binding: EvaluationBinding, plan: dict, *,
    key: Ed25519PrivateKey, tasks: dict[str, ExactTextTask], outbox: ReportOutbox,
) -> None:
    if plan["task_family"] != "exact_text":
        raise ValueError("expected an exact-text plan")
    assess_native(client, binding, plan, key=key, tasks=tasks, outbox=outbox)
