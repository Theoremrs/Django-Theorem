"""HG-R03 — Sequential adaptation and immutable prior-adapter restoration."""
import os

import pytest

from apps.harness_generations.research.runtime import load_operator_study
from apps.harness_generations.research.study import run_matched_study


def test_hg_r03_continual_adaptation_forgetting_and_restore():
    if os.environ.get("THEOREM_RUN_HUGINN_LORA") != "1":
        pytest.skip("operator-authorized continual LoRA runtime and datasets required")
    plan, runtime = load_operator_study("HG_R03")
    a, b, prior, new = (set(plan[field]) for field in (
        "batch_a_lineage_ids", "batch_b_lineage_ids", "prior_lineage_ids", "new_lineage_ids",
    ))
    assert all((a, b, prior, new)) and len(a | b | prior | new) == sum(map(len, (a, b, prior, new)))
    assert len(prior) >= 2 and len(new) >= 2
    base = runtime.base_digest()
    first = runtime.train_immutable("batch_a", parent=None)
    second = runtime.train_immutable("batch_b", parent=first)
    assert first != second and runtime.base_digest() == base
    assert runtime.restore_and_identify(first) == first
    for family, holdout in (("prior", prior), ("new", new)):
        report = run_matched_study(
            lineages=sorted(holdout), arms=["base", "first", "second"],
            contrasts={"first_vs_base": {"base": -1, "first": 1, "second": 0},
                       "second_vs_first": {"base": 0, "first": -1, "second": 1}},
            budget_per_run=plan["budget_per_run"], seed=plan["seed"],
            minimum_effect=plan["minimum_useful_effect"],
            run=lambda lineage, arm, budget: runtime.run_adapter(
                lineage, {"base": None, "first": first, "second": second}[arm], budget,
            ),
        )
        if family == "prior":
            regression = report["contrasts"]["second_vs_first"]["interval95"]
            report["prior_retention_passed"] = (
                regression is not None and report["missing_pairs"] == 0
                and regression[0] >= -plan["max_prior_success_drop"]
            )
        runtime.record(family, report)
    assert runtime.restore_and_identify(first) == first
