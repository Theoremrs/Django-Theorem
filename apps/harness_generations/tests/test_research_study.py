import pytest

from apps.harness_generations.research.study import Run, run_matched_study


def test_factorial_runs_all_arms_per_lineage_and_estimates_interaction():
    observations = {"neither": 0.0, "structure": 0.0, "adapter": 0.0, "both": 1.0}
    calls = []

    def run(lineage, arm, budget):
        calls.append((lineage, arm, budget))
        return Run(observations[arm], budget, True)

    result = run_matched_study(
        lineages=["one", "two"], arms=list(observations),
        contrasts={"interaction": {"neither": 1, "structure": -1, "adapter": -1, "both": 1}},
        budget_per_run=2, seed=5, minimum_effect=0.1, run=run,
    )
    assert len(set(calls)) == 8
    assert result["contrasts"]["interaction"] == {"mean": 1, "interval95": [1, 1], "pairs": 2}
    assert result["supports_prespecified_effect"]

    with pytest.raises(ValueError, match="budget"):
        run_matched_study(
            lineages=["one", "two"], arms=["old", "new"],
            contrasts={"difference": {"old": -1, "new": 1}}, budget_per_run=2,
            seed=5, minimum_effect=0.1, run=lambda *_: Run(1, 3, True),
        )
