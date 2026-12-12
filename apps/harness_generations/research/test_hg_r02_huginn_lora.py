"""HG-R02 live LoRA via the same bounded trainer used for continual adaptation."""

import os
from pathlib import Path

import pytest

from .huginn_pilot import run_gates, synthetic_plan


def test_hg_r02_huginn_lora_gradient_frozen_base_and_reload():
    if os.environ.get("THEOREM_RUN_HUGINN_LORA") != "1":
        pytest.skip("owner-authorized CUDA and the exact prepared Huginn snapshot are required")
    plan = synthetic_plan()
    train = os.environ.get("THEOREM_HUGINN_LORA_TRAIN_TEXT")
    assess = os.environ.get("THEOREM_HUGINN_LORA_ASSESS_TEXT")
    if bool(train) != bool(assess):
        raise ValueError("override training and independent assessment together")
    if train and assess:
        plan["training"][plan["batch_a_lineage_ids"][0]] = Path(train).read_text(encoding="utf-8")
        plan["tasks"][plan["prior_lineage_ids"][0]]["prompt"] = Path(assess).read_text(encoding="utf-8")
        limit = int(os.environ["THEOREM_HUGINN_LORA_MAX_TOKENS"])
        if not 2 <= limit <= 48:
            raise ValueError("pilot input token ceiling must be between 2 and 48")
        plan["max_input_tokens"] = limit
    output = Path(os.environ["THEOREM_PROTECTED_RESEARCH_OUTPUT"]) / "r02-pilot"
    output.mkdir(mode=0o700, exist_ok=False)
    run_gates(output, ("r02",), plan=plan)
