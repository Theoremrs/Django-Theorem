"""Pinned OpenEvolve (0.4.1) structural search adapter for Harness Generations 1.0 (HG-TR16, HG-A38).

Translates authorized mutable regions of a `HarnessComposition` into OpenEvolve
`# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` program targets, enforces immutable
surroundings, supports `no_op` / `replace` / `remove` mutations, checkpoint/restart,
and calls actual installed `openevolve==0.4.1` for live-optimizer runs.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import re
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from apps.harness_generations.contract import OPENEVOLVE_PIN, canonical_json_bytes, sha256_prefixed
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
    if any(src.count(EVOLVE_START) != 1 or src.count(EVOLVE_END) != 1
           for src in (base_source, candidate_source)):
        return False
    base_outside, base_count = pattern.subn("<MUTABLE>", base_source)
    cand_outside, cand_count = pattern.subn("<MUTABLE>", candidate_source)
    return base_count == cand_count == 1 and base_outside == cand_outside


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


def score_search_candidate(
    path: str | Path,
    base_source: str,
    evaluator_source: str,
    search_payload: dict[str, Any],
    *,
    timeout_seconds: float,
) -> dict[str, float]:
    """Score search evidence only. Protected assessment never enters this process."""
    source = Path(path).read_text(encoding="utf-8")
    refusal = {"combined_score": 0.0, "accepted": 0.0}
    if not verify_immutable_regions_preserved(base_source, source):
        return refusal
    result = run_sandboxed_evaluation(source, evaluator_source, search_payload,
                                      timeout_seconds=timeout_seconds)
    if not result.qualified or result.score is None or not math.isfinite(result.score):
        return refusal
    return {"combined_score": result.score, "accepted": 1.0}


async def run_live_openevolve(
    *,
    initial_program_path: Path,
    evaluator_path: Path,
    search_payload: dict[str, Any],
    config_path: Path,
    output_dir: Path,
    iterations: int,
    read_provider_cost: Any,
    checkpoint_path: Path | None = None,
    timeout_seconds: float = 2.0,
) -> dict[str, Any]:
    """Invoke OpenEvolve with an operator-approved config and capped provider."""
    if iterations < 1 or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("positive iteration and sandbox time limits are required")
    version = verify_installed_openevolve_pin()
    from openevolve import OpenEvolve
    from openevolve.config import load_config

    base = initial_program_path.read_text(encoding="utf-8")
    evaluator = evaluator_path.read_text(encoding="utf-8")
    removed = apply_evolve_block_mutation(base, StructuralMutationOp.REMOVE)
    if not verify_immutable_regions_preserved(base, removed):
        raise ValueError("requires one authorized evolve block")
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "optimizer_pin": OPENEVOLVE_PIN,
        "initial_source_digest": sha256_prefixed(base.encode()),
        "search_evaluator_digest": sha256_prefixed(evaluator.encode()),
        "search_corpus_digest": sha256_prefixed(canonical_json_bytes(search_payload)),
        "config_digest": sha256_prefixed(config_path.read_bytes()),
    }
    pin_path = output_dir / "theorem-search-pins.json"
    if checkpoint_path is None:
        with pin_path.open("xb") as f:
            f.write(canonical_json_bytes(provenance))
    elif (
        not checkpoint_path.is_dir()
        or not checkpoint_path.resolve().is_relative_to((output_dir / "checkpoints").resolve())
        or pin_path.read_bytes() != canonical_json_bytes(provenance)
    ):
        raise ValueError("checkpoint does not match the pinned experiment output and provenance")

    with tempfile.TemporaryDirectory(prefix="theorem-search-evaluator-") as directory:
        bridge = Path(directory) / "bridge.py"
        bridge.write_text(
            "from apps.harness_generations.openevolve_adapter import score_search_candidate\n"
            "def evaluate(path):\n"
            f"    return score_search_candidate(path, {base!r}, {evaluator!r}, "
            f"{search_payload!r}, timeout_seconds={timeout_seconds!r})\n",
            encoding="utf-8",
        )
        # Include incumbent/no-op and removal even if not retained by the optimizer.
        alternatives = []
        for op, source in (("no_op", base), ("remove", removed)):
            alternative = Path(directory) / f"{op}.py"
            alternative.write_text(source, encoding="utf-8")
            alternatives.append({
                "id": op, "parent_id": sha256_prefixed(base.encode()), "source": source,
                "source_digest": sha256_prefixed(source.encode()),
                "search_metrics": score_search_candidate(
                    alternative, base, evaluator, search_payload, timeout_seconds=timeout_seconds,
                ),
            })
        if alternatives[0]["search_metrics"]["accepted"] != 1.0:
            raise LiveOptimizerUnavailableError("incumbent could not run in the protected search sandbox")

        evo = OpenEvolve(initial_program_path=str(initial_program_path), evaluation_file=str(bridge),
                         config=load_config(config_path), output_dir=str(output_dir))
        best = await evo.run(iterations=iterations,
                             checkpoint_path=str(checkpoint_path) if checkpoint_path else None)
    population = [
        {"id": program.id, "parent_id": program.parent_id, "source": program.code,
         "source_digest": sha256_prefixed(program.code.encode()), "search_metrics": program.metrics}
        for program in evo.database.programs.values()
        if program.metrics.get("accepted") == 1.0
        and verify_immutable_regions_preserved(base, program.code)
    ]
    return {
        **provenance,
        "optimizer_pin": f"openevolve=={version}",
        "best_program_id": best.id if best and any(p["id"] == best.id for p in population) else None,
        "population": population,
        "alternatives": alternatives,
        "external_cost_units": read_provider_cost(),
        "auto_activated": False,
    }
