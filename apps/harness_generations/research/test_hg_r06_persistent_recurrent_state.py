"""HG-R06 — Optional persistent recurrent state checkpoint/restore study."""
import os

import pytest

from apps.harness_generations.research.study import load_operator_study, run_matched_study


def test_hg_r06_persistent_recurrent_state_optional_research():
    if os.environ.get("THEOREM_RUN_RESEARCH_STUDY") != "1":
        pytest.skip("operator-authorized protected research runtime and workload required")
    plan, runtime = load_operator_study("HG_R06")
    if not runtime.supports_scoped_checkpoint_restore():
        pytest.skip("approved runtime has no safe checkpoint/restore; stateless cognition unaffected")
    assert runtime.verify_restart_restore_and_revocation()
    result = run_matched_study(
        lineages=plan["holdout_lineage_ids"], arms=["fresh", "restored"],
        contrasts={"retained_state": {"fresh": -1, "restored": 1}},
        budget_per_run=plan["budget_per_run"], seed=plan["seed"],
        minimum_effect=plan["minimum_useful_effect"], run=runtime.run,
    )
    assert result["contrasts"]["retained_state"]["pairs"]
    runtime.record(result)
