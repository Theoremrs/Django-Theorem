"""HG-R01 — Huginn-3.5B inference qualification (pinned tomg-group-umd/huginn-0125).

Requires `THEOREM_RUN_HUGINN_LIVE=1` and authorized GPU/compute hosting the pinned
HuggingFace commit `bb6621b65e90b6a4b9b29ef88dc83866d450470c`.
"""

from __future__ import annotations

import os
import time

import pytest

from apps.harness_generations.contract import HUGINN_MODEL_ID, HUGINN_MODEL_REVISION


def test_hg_r01_huginn_inference_qualification():
    if os.environ.get("THEOREM_RUN_HUGINN_LIVE") != "1":
        pytest.skip(
            f"BLOCKED (owner-authorized GPU/live model required): set THEOREM_RUN_HUGINN_LIVE=1 "
            f"to qualify pinned {HUGINN_MODEL_ID}@{HUGINN_MODEL_REVISION} at approved recurrence depths."
        )

    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    depths = [int(d) for d in os.environ.get("THEOREM_HUGINN_DEPTHS", "8,16").split(",") if d.strip()]
    tokenizer = AutoTokenizer.from_pretrained(
        HUGINN_MODEL_ID,
        revision=HUGINN_MODEL_REVISION,
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        HUGINN_MODEL_ID,
        revision=HUGINN_MODEL_REVISION,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()

    prompt = "Snapshot rev=1: unit test `test_parser_edge` failed on empty input. Suggest one focused check."
    records = []
    for depth in depths:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=64,
                num_steps=depth,
                do_sample=False,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        decoded = tokenizer.decode(output[0], skip_special_tokens=True)
        assert decoded.strip(), f"empty output at recurrence depth {depth}"
        records.append(
            {
                "model_id": HUGINN_MODEL_ID,
                "model_revision": HUGINN_MODEL_REVISION,
                "recurrence_depth": depth,
                "elapsed_ms": elapsed_ms,
                "persistent_cross_snapshot_state_inferred": False,
            }
        )
    assert len(records) == len(depths)
