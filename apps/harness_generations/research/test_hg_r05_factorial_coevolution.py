"""HG-R05 — Matched 2×2 structure × adapter study."""
import os

import pytest

from apps.harness_generations.research.runtime import load_operator_study
from apps.harness_generations.research.study import run_matched_study


def test_hg_r05_structure_x_adapter_factorial_coevolution_study(request):
    if os.environ.get("THEOREM_RUN_RESEARCH_STUDY") != "1":
        pytest.skip("operator-authorized protected factorial runtime and workload required")
    plan, runtime = load_operator_study("HG_R05")
    request.addfinalizer(runtime.client.close)
    arms = ["neither", "structure", "adapter", "both"]
    assert set(plan["arms"]) == set(arms)
    for cells in plan["assignments"].values():
        pins = [cells[arm]["composition_digest"] for arm in arms]
        if not (pins[0] == pins[2] != pins[1] == pins[3]):
            raise ValueError("factorial arms do not cross exactly two pinned compositions")
        if len({(cell["model_provider"], cell["model_id"]) for cell in cells.values()}) != 1:
            raise ValueError("factorial arms must share the same foreground model binding")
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
    runtime.record(result)
    pytest.skip("exploratory native receipts recorded; independent mounted adapter arm attestation unavailable")
