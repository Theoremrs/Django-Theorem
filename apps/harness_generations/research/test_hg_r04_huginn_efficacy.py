"""HG-R04 — Preregistered, counterbalanced efficacy study of asynchronous Huginn."""
import os

import pytest

from apps.harness_generations.research.runtime import load_operator_study
from apps.harness_generations.research.study import run_matched_study


def test_hg_r04_preregistered_async_huginn_efficacy_study(request):
    if os.environ.get("THEOREM_RUN_RESEARCH_STUDY") != "1":
        pytest.skip("operator-authorized protected research runtime and workload required")
    plan, runtime = load_operator_study("HG_R04")
    request.addfinalizer(runtime.client.close)
    arms = plan["arms"]
    assert {"primary_only", "primary_huginn", "equal_budget_primary", "slow_huginn"} <= set(arms)
    assert {"coding", "research", "scene", "admin"} <= {task["task_family"] for task in plan["tasks"].values()}
    effects = run_matched_study(
        lineages=plan["holdout_lineage_ids"], arms=arms, contrasts=plan["contrasts"],
        primary_contrast=plan["primary_contrast"],
        budget_per_run=plan["budget_per_run"], seed=plan["seed"],
        minimum_effect=plan["minimum_useful_effect"], run=runtime.run,
    )
    runtime.record(effects)
    pytest.skip("exploratory native receipts recorded; controlled async arm/budget attestation unavailable")
