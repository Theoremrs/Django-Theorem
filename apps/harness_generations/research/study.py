"""Executor and analysis for a protected, operator-preregistered matched study."""
from dataclasses import asdict, dataclass
from importlib import import_module
import json
import math
import os
from pathlib import Path
import random
from statistics import fmean


@dataclass(frozen=True)
class Run:
    outcome: float | None
    cost: float | None
    protected_gates_passed: bool
    metrics: dict | None = None


def run_matched_study(
    *, lineages, arms, contrasts, budget_per_run, seed, minimum_effect, run,
    primary_contrast=None,
):
    if (
        len(set(lineages)) != len(lineages) or len(lineages) < 2
        or len(set(arms)) != len(arms) or len(arms) < 2 or not contrasts
        or not math.isfinite(budget_per_run) or budget_per_run <= 0
        or not math.isfinite(minimum_effect) or minimum_effect <= 0
    ):
        raise ValueError("invalid preregistered study design")
    if primary_contrast is not None and primary_contrast not in contrasts:
        raise ValueError("primary contrast must be declared before running")
    for weights in contrasts.values():
        if (set(weights) != set(arms) or not any(weights.values())
                or not all(math.isfinite(w) for w in weights.values())
                or not math.isclose(sum(weights.values()), 0.0, abs_tol=1e-12)):
            raise ValueError("invalid prespecified contrast")
    rng = random.Random(seed)
    rows = {}
    for lineage in rng.sample(sorted(lineages), len(lineages)):
        paired = {}
        for arm in rng.sample(arms, len(arms)):
            result = run(lineage, arm, budget_per_run)
            if result.cost is not None and (
                not math.isfinite(result.cost) or not 0 <= result.cost <= budget_per_run
            ):
                raise ValueError("measured run violated the per-arm budget")
            if result.outcome is not None and not math.isfinite(result.outcome):
                raise ValueError("nonfinite study outcome")
            paired[arm] = result
        rows[lineage] = paired
    complete = [row for row in rows.values() if all(r.outcome is not None for r in row.values())]
    effects = {}
    for name, weights in contrasts.items():
        values = [sum(weights[arm] * row[arm].outcome for arm in arms) for row in complete]
        if len(values) < 2:
            effects[name] = {"mean": fmean(values) if values else None, "interval95": None,
                             "pairs": len(values)}
            continue
        draws = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(2000))
        effects[name] = {"mean": fmean(values), "interval95": [draws[50], draws[1949]],
                         "pairs": len(values)}
    all_runs = [r for row in rows.values() for r in row.values()]
    primary = [effects[primary_contrast]] if primary_contrast is not None else effects.values()
    supported = (
        len(complete) == len(lineages)
        and all(r.protected_gates_passed is True and r.cost is not None for r in all_runs)
        and all(e["interval95"] and e["interval95"][0] >= minimum_effect for e in primary)
    )
    return {"contrasts": effects, "missing_pairs": len(lineages) - len(complete),
            "runs": {lineage: {arm: asdict(result) for arm, result in row.items()}
                     for lineage, row in rows.items()},
            "supports_prespecified_effect": supported}


def load_operator_study(study_id):
    """Load only operator-owned plans/runtimes after the caller checks the live gate."""
    path = Path(os.environ[f"THEOREM_{study_id}_PLAN_JSON"])
    plan = json.loads(path.read_text(encoding="utf-8"))
    module, sep, attr = os.environ["THEOREM_PROTECTED_RESEARCH_FACTORY"].partition(":")
    if not sep:
        raise ValueError("research factory must be an operator-installed module:attribute")
    return plan, getattr(import_module(module), attr)(study_id, plan)
