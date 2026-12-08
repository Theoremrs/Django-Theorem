"""Pinned DSPy (3.5.0) + GEPA (0.1.4) semantic optimizer worker (HG-TR17, HG-A40).

Enforces:
- Strict disjointness between training, optimizer validation, and withheld assessment corpora.
- Test/assessment corpus is NEVER passed into DSPy/GEPA prompt optimization.
- Emits immutable versioned `SemanticProgram` candidate artifacts with full provenance
  (`dspy_version`, `gepa_version`, `external_cost_units`, `selected_revision`).
- NEVER assumes gain or auto-adopts; live optimizer gate requires installed pinned packages
  plus authorized LLM provider credentials.
"""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass, field
from typing import Any

from apps.harness_generations.contract import (
    DSPY_PIN,
    GEPA_PIN,
    canonical_json_bytes,
    sha256_prefixed,
)
from apps.harness_generations.openevolve_adapter import LiveOptimizerUnavailableError


class CorpusLeakageError(ValueError):
    """Raised when training, validation, and withheld assessment causal lineages overlap."""


@dataclass(frozen=True)
class SemanticCorpusSplit:
    training_lineage_ids: frozenset[str]
    validation_lineage_ids: frozenset[str]
    withheld_assessment_lineage_ids: frozenset[str]

    def validate_disjoint(self) -> None:
        tv = self.training_lineage_ids & self.validation_lineage_ids
        ta = self.training_lineage_ids & self.withheld_assessment_lineage_ids
        va = self.validation_lineage_ids & self.withheld_assessment_lineage_ids
        if tv or ta or va:
            raise CorpusLeakageError(
                f"overlapping causal lineages across splits: tv={sorted(tv)} ta={sorted(ta)} va={sorted(va)}"
            )


@dataclass(frozen=True)
class SemanticOptimizationReceipt:
    experiment_id: str
    optimizer_pin: str
    dspy_version: str
    gepa_version: str
    parent_program_digest: str
    candidate_program_digest: str
    training_corpus_digest: str
    validation_corpus_digest: str
    assessment_corpus_withheld: bool
    external_cost_units: float | None
    feedback_diagnostics_consumed: int
    auto_activated: bool = False
    candidate_artifact: dict[str, Any] = field(default_factory=dict)


def verify_installed_dspy_gepa_pins() -> tuple[str, str]:
    """Verify actual pinned `dspy==3.5.0` and `gepa==0.1.4` packages are installed."""
    expected_dspy = DSPY_PIN.split("==", 1)[1]
    expected_gepa = GEPA_PIN.split("==", 1)[1]
    try:
        actual_dspy = importlib.metadata.version("dspy")
    except importlib.metadata.PackageNotFoundError as exc:
        raise LiveOptimizerUnavailableError(
            f"pinned {DSPY_PIN} is not installed in this environment"
        ) from exc
    try:
        actual_gepa = importlib.metadata.version("gepa")
    except importlib.metadata.PackageNotFoundError as exc:
        raise LiveOptimizerUnavailableError(
            f"pinned {GEPA_PIN} is not installed in this environment"
        ) from exc
    if actual_dspy != expected_dspy or actual_gepa != expected_gepa:
        raise LiveOptimizerUnavailableError(
            f"installed dspy=={actual_dspy}, gepa=={actual_gepa} do not match pins {DSPY_PIN}, {GEPA_PIN}"
        )
    return actual_dspy, actual_gepa


def build_gepa_inputs_strictly_withholding_assessment(
    split: SemanticCorpusSplit,
    examples_by_lineage: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct `(trainset, valset)` while guaranteeing ZERO withheld assessment examples leak."""
    split.validate_disjoint()
    trainset = [
        dict(examples_by_lineage[lid])
        for lid in sorted(split.training_lineage_ids)
        if lid in examples_by_lineage
    ]
    valset = [
        dict(examples_by_lineage[lid])
        for lid in sorted(split.validation_lineage_ids)
        if lid in examples_by_lineage
    ]
    # Defensive invariant check: no withheld lineage id may appear anywhere in trainset or valset.
    exposed = {ex.get("causal_lineage_id") for ex in trainset + valset}
    leaked = exposed & set(split.withheld_assessment_lineage_ids)
    if leaked:
        raise CorpusLeakageError(f"withheld assessment lineages leaked into optimizer input: {sorted(leaked)}")
    return trainset, valset


def package_semantic_candidate_receipt(
    *,
    experiment_id: str,
    dspy_version: str,
    gepa_version: str,
    parent_program: dict[str, Any],
    candidate_program: dict[str, Any],
    split: SemanticCorpusSplit,
    feedback_count: int,
    external_cost_units: float | None,
) -> SemanticOptimizationReceipt:
    """Package an immutable versioned candidate SemanticProgram & provenance receipt (no auto-adoption)."""
    split.validate_disjoint()
    parent_digest = sha256_prefixed(canonical_json_bytes(parent_program))
    cand_digest = sha256_prefixed(canonical_json_bytes(candidate_program))
    train_digest = sha256_prefixed(canonical_json_bytes(sorted(split.training_lineage_ids)))
    val_digest = sha256_prefixed(canonical_json_bytes(sorted(split.validation_lineage_ids)))
    return SemanticOptimizationReceipt(
        experiment_id=experiment_id,
        optimizer_pin=f"{DSPY_PIN}+{GEPA_PIN}",
        dspy_version=dspy_version,
        gepa_version=gepa_version,
        parent_program_digest=parent_digest,
        candidate_program_digest=cand_digest,
        training_corpus_digest=train_digest,
        validation_corpus_digest=val_digest,
        assessment_corpus_withheld=True,
        external_cost_units=external_cost_units,
        feedback_diagnostics_consumed=feedback_count,
        auto_activated=False,
        candidate_artifact=candidate_program,
    )
