"""Private exact-text assessor using protected native execution, never optimizer code."""
from __future__ import annotations

import hashlib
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
    prompt: str
    expected: str

    def commitment(self) -> dict[str, str]:
        return {
            "prompt_sha256": hashlib.sha256(self.prompt.encode()).hexdigest(),
            "scorer_sha256": hashlib.sha256(b"exact_text/v1\n" + self.expected.encode()).hexdigest(),
        }


class NativeTrials:
    """One private, manifest-bound task family. The model sees no rubric or answer."""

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

    def __call__(self, scope: TrialScope, plan: dict) -> TrialResult:
        binding = self.binding
        if scope.task_family != "exact_text" or any(
            getattr(scope, field) != plan[field]
            for field in ("plan_id", "task_family", "model_binding_key")
        ) or any(getattr(scope, field) != getattr(binding, field)
                 for field in ("tenant_id", "harness_id", "deployment_id")):
            raise ValueError("trial scope does not match protected configuration")
        if scope.revision == binding.incumbent:
            side = "incumbent"
        elif scope.revision == binding.candidate:
            side = "candidate"
        else:
            raise ValueError("unregistered trial revision")
        task = self.tasks[scope.causal_lineage_id]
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
        run_id = receipt["run_id"]
        if not re.fullmatch(r"harness-evaluation:trial:[0-9a-f]{64}", run_id):
            raise ValueError("invalid native run identity")
        completed = receipt["outcome"]
        output = receipt["answer_sha256"]
        if output is not None and not re.fullmatch(r"[0-9a-f]{64}", output):
            raise ValueError("invalid protected output digest")
        correctness = receipt["correctness"]
        if type(correctness) is not bool or completed != ("success" if correctness else "failure"):
            raise ValueError("native trial completion did not match its protected gate")
        score = correctness and output == hashlib.sha256(task.expected.encode()).hexdigest()
        units = receipt["usage"].get("total_tokens")
        if units is not None and (type(units) is not int or not 0 <= units < 2**53):
            raise ValueError("invalid native trial token receipt")
        result = TrialResult(
            scope, "success" if score else "failure", receipt["authority"], correctness,
            units, receipt["latency_ms"], run_id,
        )
        result.validate(scope)
        return result


def assess_exact_text(
    client: httpx.Client, binding: EvaluationBinding, plan: dict, *,
    key: Ed25519PrivateKey, tasks: dict[str, ExactTextTask], outbox: ReportOutbox,
) -> None:
    """Evaluate a frozen private corpus via the registered native producer."""
    runner = NativeTrials(client, binding, key, tasks)
    if plan["task_family"] != "exact_text" or set(runner.tasks) != set(plan["holdout_lineage_ids"]):
        raise ValueError("protected task corpus does not match the exact-text holdout")
    evaluate_and_publish(
        binding, plan, key=key, publish=NativeEvaluationPublisher(client, binding),
        outbox=outbox, run_trial=runner,
        trial_manifest={lineage: task.commitment() for lineage, task in runner.tasks.items()},
        scorer_expected={lineage: task.expected for lineage, task in runner.tasks.items()},
    )
