"""HG-R03 — Continual LoRA adaptation, forgetting measurement, and prior adapter restore."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from apps.harness_generations.contract import HUGINN_MODEL_ID, HUGINN_MODEL_REVISION


def test_hg_r03_continual_adaptation_forgetting_and_restore(tmp_path: Path):
    if os.environ.get("THEOREM_RUN_HUGINN_LORA") != "1":
        pytest.skip(
            f"BLOCKED (owner-authorized continual GPU training required): set THEOREM_RUN_HUGINN_LORA=1 "
            f"with two disjoint episodic batches and prior competency holdout for "
            f"{HUGINN_MODEL_ID}@{HUGINN_MODEL_REVISION}."
        )
    batch_a = os.environ.get("THEOREM_CONTINUAL_BATCH_A")
    batch_b = os.environ.get("THEOREM_CONTINUAL_BATCH_B")
    prior_eval = os.environ.get("THEOREM_PRIOR_COMPETENCY_HOLDOUT")
    if not (batch_a and batch_b and prior_eval):
        pytest.skip(
            "BLOCKED: THEOREM_CONTINUAL_BATCH_A, THEOREM_CONTINUAL_BATCH_B, and "
            "THEOREM_PRIOR_COMPETENCY_HOLDOUT must be set to disjoint datasets."
        )
    assert Path(batch_a).exists() and Path(batch_b).exists() and Path(prior_eval).exists()
    # Full sequential training harness runs only when authorized GPU & datasets are provisioned.
    pytest.skip("BLOCKED: awaiting operator-provisioned GPU runner for sequential LoRA batch study.")
