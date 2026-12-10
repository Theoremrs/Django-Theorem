"""HG-R05 — Matched 2×2 structure × adapter study."""
import os

import pytest

from apps.harness_generations.research.study import load_operator_study, run_matched_study


def test_hg_r05_structure_x_adapter_factorial_coevolution_study():
    if os.environ.get("THEOREM_RUN_RESEARCH_STUDY") != "1":
        pytest.skip("operator-authorized protected factorial runtime and workload required")
    plan, runtime = load_operator_study("HG_R05")
    arms = ["neither", "structure", "adapter", "both"]
    result = run_matched_study(
        lineages=plan["holdout_lineage_ids"], arms=arms,
        contrasts={
            "structure": dict(zip(arms, [-0.5, 0.5, -0.5, 0.5])),
            "adapter": dict(zip(arms, [-0.5, -0.5, 0.5, 0.5])),
            "interaction": dict(zip(arms, [1, -1, -1, 1])),
            "combined_vs_neither": dict(zip(arms, [-1, 0, 0, 1])),
        },
        primary_contrast="combined_vs_neither",
        budget_per_run=plan["budget_per_run"], seed=plan["seed"],
        minimum_effect=plan["minimum_useful_effect"], run=runtime.run,
    )
    assert all(effect["pairs"] for effect in result["contrasts"].values())
    runtime.record(result)
