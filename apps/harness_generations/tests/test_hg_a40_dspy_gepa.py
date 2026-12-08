"""HG-A40 — Pinned DSPy (3.5.0) + GEPA (0.1.4) corpus isolation, provenance packaging,
and strictly env-gated live optimizer qualification.
"""

from __future__ import annotations

import os

import pytest

from apps.harness_generations.contract import DSPY_PIN, GEPA_PIN
from apps.harness_generations.gepa_worker import (
    CorpusLeakageError,
    SemanticCorpusSplit,
    build_gepa_inputs_strictly_withholding_assessment,
    package_semantic_candidate_receipt,
    verify_installed_dspy_gepa_pins,
)
from apps.harness_generations.openevolve_adapter import LiveOptimizerUnavailableError


def test_hg_a40_strict_train_val_assessment_separation_and_provenance_receipt():
    # Overlapping assessment lineage MUST refuse immediately.
    leaky = SemanticCorpusSplit(
        training_lineage_ids=frozenset({"ep-1", "ep-holdout-leak"}),
        validation_lineage_ids=frozenset({"ep-2"}),
        withheld_assessment_lineage_ids=frozenset({"ep-holdout-leak", "ep-3"}),
    )
    with pytest.raises(CorpusLeakageError):
        leaky.validate_disjoint()

    # Clean disjoint split strictly withholds assessment corpus from optimizer inputs!
    clean = SemanticCorpusSplit(
        training_lineage_ids=frozenset({"ep-train-1", "ep-train-2"}),
        validation_lineage_ids=frozenset({"ep-val-1"}),
        withheld_assessment_lineage_ids=frozenset({"ep-test-1", "ep-test-2"}),
    )
    examples = {
        "ep-train-1": {"causal_lineage_id": "ep-train-1", "diagnostic": "missed edge case"},
        "ep-train-2": {"causal_lineage_id": "ep-train-2", "diagnostic": "over-pruned context"},
        "ep-val-1": {"causal_lineage_id": "ep-val-1", "diagnostic": "citation dropped"},
        "ep-test-1": {"causal_lineage_id": "ep-test-1", "diagnostic": "SECRET_HOLDOUT_1"},
        "ep-test-2": {"causal_lineage_id": "ep-test-2", "diagnostic": "SECRET_HOLDOUT_2"},
    }
    trainset, valset = build_gepa_inputs_strictly_withholding_assessment(clean, examples)
    assert len(trainset) == 2
    assert len(valset) == 1
    assert all("SECRET_HOLDOUT" not in str(ex) for ex in trainset + valset)

    receipt = package_semantic_candidate_receipt(
        experiment_id="exp-a40-1",
        dspy_version="3.5.0",
        gepa_version="0.1.4",
        parent_program={"prompt": "v1"},
        candidate_program={"prompt": "v2 structured diagnostic fix"},
        split=clean,
        feedback_count=2,
        external_cost_units=0.42,
    )
    assert receipt.optimizer_pin == f"{DSPY_PIN}+{GEPA_PIN}"
    assert receipt.assessment_corpus_withheld is True
    assert receipt.auto_activated is False
    assert receipt.parent_program_digest != receipt.candidate_program_digest


def test_hg_a40_live_dspy_gepa_gate():
    """Live optimizer gate — requires pinned dspy==3.5.0, gepa==0.1.4, and authorized LLM spend."""
    if os.environ.get("THEOREM_RUN_LIVE_GEPA") != "1":
        pytest.skip(
            "Live DSPy/GEPA gate requires THEOREM_RUN_LIVE_GEPA=1, pinned dspy==3.5.0 and "
            "gepa==0.1.4 installed, and authorized proposer LLM credentials."
        )
    try:
        dspy_v, gepa_v = verify_installed_dspy_gepa_pins()
    except LiveOptimizerUnavailableError as exc:
        pytest.fail(str(exc))
    assert dspy_v == "3.5.0"
    assert gepa_v == "0.1.4"
