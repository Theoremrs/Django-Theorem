"""HG-A40 — Pinned DSPy (3.5.0) + GEPA (0.1.4) corpus isolation, provenance packaging,
and strictly env-gated live optimizer qualification.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from apps.harness_generations.contract import DSPY_PIN, GEPA_PIN
from apps.harness_generations.gepa_worker import (
    CorpusLeakageError,
    SemanticCorpusSplit,
    build_gepa_inputs_strictly_withholding_assessment,
    package_semantic_candidate_receipt,
    run_live_gepa,
    verify_installed_dspy_gepa_pins,
)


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
    verify_installed_dspy_gepa_pins()
    import dspy

    workload = json.loads(Path(os.environ["THEOREM_GEPA_SEARCH_JSON"]).read_text())
    split = SemanticCorpusSplit(*(frozenset(workload[name]) for name in (
        "training_lineage_ids", "validation_lineage_ids", "withheld_assessment_lineage_ids",
    )))
    task = dspy.LM(os.environ["THEOREM_GEPA_TASK_MODEL"], cache=False, num_retries=0)
    reflection = dspy.LM(os.environ["THEOREM_GEPA_REFLECTION_MODEL"], cache=False, num_retries=0)

    def measured_cost():
        calls = [*task.history, *reflection.history]
        values = [call.get("cost") for call in calls]
        return sum(values) if values and all(value is not None for value in values) else None

    receipt = run_live_gepa(
        experiment_id=workload["experiment_id"], instructions=workload["instructions"],
        split=split, examples_by_lineage=workload["examples_by_lineage"],
        task_lm=task, reflection_lm=reflection, read_provider_cost=measured_cost,
        max_metric_calls=workload["max_metric_calls"], seed=workload["seed"],
    )
    assert receipt.feedback_diagnostics_consumed > 0
    assert receipt.candidate_artifact["instructions"]
    assert receipt.parent_program_digest != receipt.candidate_program_digest, "no semantic revision"
    assert math.isfinite(receipt.external_cost_units) and receipt.external_cost_units >= 0
    assert not receipt.auto_activated


def test_gepa_refuses_missing_declared_training_lineage():
    split = SemanticCorpusSplit(frozenset({"missing"}), frozenset({"validation"}),
                                frozenset({"heldout"}))
    with pytest.raises(CorpusLeakageError, match="missing"):
        build_gepa_inputs_strictly_withholding_assessment(
            split, {"validation": {"causal_lineage_id": "validation"}}
        )


def test_pinned_gepa_compile_with_offline_lm_fixture(monkeypatch):
    """Real compile API smoke, not a live optimizer or improvement claim."""
    dspy = pytest.importorskip("dspy")
    pytest.importorskip("gepa")
    from dspy.utils import DummyLM

    # Partial metadata can arrive on scoring calls. Neither half alone
    # establishes that a predictor received a diagnostic for reflection.
    compile_gepa = dspy.GEPA

    def check_scoring(**options):
        assert options["num_threads"] == 1  # serial metric budget
        example = dspy.Example(answer="ok", diagnostic="fixture")
        score = options["metric"]
        score(example, example, pred_name="predict")
        score(example, example, pred_trace=[])
        return compile_gepa(**options)

    monkeypatch.setattr(dspy, "GEPA", check_scoring)
    split = SemanticCorpusSplit(frozenset({"train"}), frozenset({"val"}), frozenset({"holdout"}))
    rows = {
        i: {"causal_lineage_id": i, "question": i, "answer": "ok", "diagnostic": "fixture"}
        for i in ("train", "val")
    }
    receipt = run_live_gepa(
        experiment_id="offline-pinned", instructions="Answer.", split=split,
        examples_by_lineage=rows, task_lm=DummyLM([{"answer": "ok"}] * 20),
        reflection_lm=DummyLM([{}]), read_provider_cost=lambda: None,
        max_metric_calls=4, seed=1,
    )
    # Perfect smoke examples produce four metric scores without a reflection pass.
    assert receipt.feedback_diagnostics_consumed == 0
    assert receipt.external_cost_units is None
    assert receipt.assessment_corpus_withheld and not receipt.auto_activated
    provenance = receipt.search_provenance
    assert provenance["selection"] == 0
    assert provenance["population"] == [{
        "digest": receipt.parent_program_digest,
        "parents": [None],
        "validation_score": 1.0,
    }]
    assert provenance["metric_calls"] == 4


def test_pinned_gepa_counts_only_predictor_feedback_offline():
    """The same wrong output is evaluated before, during and after reflection."""
    pytest.importorskip("dspy")
    pytest.importorskip("gepa")
    from dspy.utils import DummyLM

    split = SemanticCorpusSplit(frozenset({"train"}), frozenset({"val"}), frozenset({"holdout"}))
    rows = {
        i: {"causal_lineage_id": i, "question": i, "answer": "ok", "diagnostic": "fixture"}
        for i in ("train", "val")
    }
    reflection = DummyLM([{"new_instruction": "Answer correctly."}])
    receipt = run_live_gepa(
        experiment_id="offline-reflection", instructions="Answer.", split=split,
        examples_by_lineage=rows, task_lm=DummyLM([{"answer": "wrong"}] * 10),
        reflection_lm=reflection, read_provider_cost=lambda: None,
        max_metric_calls=4, seed=1,
    )
    assert len(reflection.history) == 1
    assert receipt.feedback_diagnostics_consumed == 3
    assert receipt.search_provenance["population"][0]["validation_score"] == 0
