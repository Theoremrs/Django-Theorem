"""Pinned OpenEvolve (0.4.1) structural search adapter for Harness Generations 1.0 (HG-TR16, HG-A38).

Translates authorized mutable regions of a `HarnessComposition` into OpenEvolve
`# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` program targets, enforces immutable
surroundings, supports `no_op` / `replace` / `remove` mutations, checkpoint/restart,
and calls actual installed `openevolve==0.4.1` for live-optimizer runs.
"""

from __future__ import annotations

import importlib.metadata
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from apps.harness_generations.contract import OPENEVOLVE_PIN, sha256_prefixed
from apps.harness_generations.sandbox import SandboxEvaluationResult, run_sandboxed_evaluation

EVOLVE_START = "# EVOLVE-BLOCK-START"
EVOLVE_END = "# EVOLVE-BLOCK-END"


class LiveOptimizerUnavailableError(RuntimeError):
    """Raised when the pinned live optimizer library or authorized LLM endpoint is absent."""


class StructuralMutationOp(str, Enum):
    NO_OP = "no_op"
    REPLACE = "replace"
    REMOVE = "remove"


@dataclass(frozen=True)
class StructuralCandidate:
    candidate_id: str
    parent_id: str | None
    island: int
    mutation_op: StructuralMutationOp
    source: str
    content_digest: str
    evaluation: SandboxEvaluationResult | None = None


@dataclass
class OpenEvolveCheckpoint:
    experiment_id: str
    optimizer_pin: str = OPENEVOLVE_PIN
    generation: int = 0
    budget_spent_units: float = 0.0
    candidates: list[dict[str, Any]] = field(default_factory=list)

    def save(self, path: Path) -> str:
        raw = json.dumps(
            {
                "experiment_id": self.experiment_id,
                "optimizer_pin": self.optimizer_pin,
                "generation": self.generation,
                "budget_spent_units": self.budget_spent_units,
                "candidates": self.candidates,
            },
            sort_keys=True,
            indent=2,
        ).encode("utf-8")
        path.write_bytes(raw)
        return sha256_prefixed(raw)

    @classmethod
    def load(cls, path: Path) -> OpenEvolveCheckpoint:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            experiment_id=data["experiment_id"],
            optimizer_pin=data["optimizer_pin"],
            generation=int(data["generation"]),
            budget_spent_units=float(data["budget_spent_units"]),
            candidates=list(data["candidates"]),
        )


def apply_evolve_block_mutation(
    base_source: str,
    op: StructuralMutationOp,
    replacement_body: str = "",
) -> str:
    """Apply a bounded mutation strictly inside `# EVOLVE-BLOCK-START..END` leaving immutable code intact."""
    pattern = re.compile(
        rf"({re.escape(EVOLVE_START)}\n)(.*?)(\n[ \t]*{re.escape(EVOLVE_END)})",
        re.DOTALL,
    )
    match = pattern.search(base_source)
    if match is None:
        raise ValueError("source lacks explicit EVOLVE-BLOCK-START/END region")
    if op == StructuralMutationOp.NO_OP:
        return base_source
    if op == StructuralMutationOp.REMOVE:
        new_body = "    pass  # component step removed by structural search"
    elif op == StructuralMutationOp.REPLACE:
        new_body = replacement_body
    else:
        raise ValueError(f"unsupported mutation op: {op}")
    return base_source[: match.start(2)] + new_body + base_source[match.end(2) :]


def verify_immutable_regions_preserved(base_source: str, candidate_source: str) -> bool:
    """Confirm bytes outside the EVOLVE-BLOCK markers were not modified."""
    pattern = re.compile(
        rf"{re.escape(EVOLVE_START)}\n.*?\n[ \t]*{re.escape(EVOLVE_END)}",
        re.DOTALL,
    )
    base_outside = pattern.sub("<MUTABLE>", base_source)
    cand_outside = pattern.sub("<MUTABLE>", candidate_source)
    return base_outside == cand_outside


def verify_installed_openevolve_pin() -> str:
    """Verify actual pinned `openevolve==0.4.1` is installed before running a live HG-A38 trial."""
    expected_version = OPENEVOLVE_PIN.split("==", 1)[1]
    try:
        actual = importlib.metadata.version("openevolve")
    except importlib.metadata.PackageNotFoundError as exc:
        raise LiveOptimizerUnavailableError(
            f"pinned {OPENEVOLVE_PIN} is not installed in this environment"
        ) from exc
    if actual != expected_version:
        raise LiveOptimizerUnavailableError(
            f"installed openevolve=={actual} does not match required pin {OPENEVOLVE_PIN}"
        )
    return actual


def run_sandbox_mutation_trial(
    *,
    experiment_id: str,
    base_source: str,
    evaluator_source: str,
    holdout_payload: dict[str, Any],
    mutations: list[tuple[StructuralMutationOp, str]],
    checkpoint_path: Path,
    timeout_seconds: float = 2.0,
) -> tuple[list[StructuralCandidate], OpenEvolveCheckpoint]:
    """Evaluate bounded no-op/replace/remove structural candidates under the protected sandbox
    with durable checkpointing (never auto-activating any candidate)."""
    checkpoint = (
        OpenEvolveCheckpoint.load(checkpoint_path)
        if checkpoint_path.exists()
        else OpenEvolveCheckpoint(experiment_id=experiment_id)
    )
    results: list[StructuralCandidate] = []
    base_digest = sha256_prefixed(base_source.encode("utf-8"))

    for idx, (op, body) in enumerate(mutations):
        mutated = apply_evolve_block_mutation(base_source, op, body)
        if not verify_immutable_regions_preserved(base_source, mutated):
            raise ValueError("candidate mutated immutable region outside EVOLVE-BLOCK")
        eval_res = run_sandboxed_evaluation(
            mutated,
            evaluator_source,
            holdout_payload,
            timeout_seconds=timeout_seconds,
        )
        cand = StructuralCandidate(
            candidate_id=f"{experiment_id}-cand-{checkpoint.generation}-{idx}",
            parent_id=base_digest,
            island=idx % 2,
            mutation_op=op,
            source=mutated,
            content_digest=sha256_prefixed(mutated.encode("utf-8")),
            evaluation=eval_res,
        )
        results.append(cand)
        checkpoint.candidates.append(
            {
                "candidate_id": cand.candidate_id,
                "parent_id": cand.parent_id,
                "island": cand.island,
                "mutation_op": cand.mutation_op.value,
                "content_digest": cand.content_digest,
                "qualified": eval_res.qualified,
                "score": eval_res.score,
                "violations": [
                    {"code": v.code, "detail": v.detail} for v in eval_res.violations
                ],
                "auto_activated": False,
            }
        )

    checkpoint.generation += 1
    checkpoint.save(checkpoint_path)
    return results, checkpoint


async def run_live_openevolve(
    *,
    initial_program_path: Path,
    evaluator_path: Path,
    config_path: Path,
    iterations: int = 3,
) -> dict[str, Any]:
    """Invoke the actual pinned `openevolve==0.4.1` library (HG-A38 live-optimizer gate)."""
    version = verify_installed_openevolve_pin()
    from openevolve import OpenEvolve  # type: ignore[import-not-found]

    evo = OpenEvolve(
        initial_program_path=str(initial_program_path),
        evaluation_file=str(evaluator_path),
        config_path=str(config_path),
    )
    best = await evo.run(iterations=iterations)
    return {
        "optimizer_pin": f"openevolve=={version}",
        "best_program_id": getattr(best, "id", None),
        "best_metrics": getattr(best, "metrics", {}),
        "auto_activated": False,
    }
