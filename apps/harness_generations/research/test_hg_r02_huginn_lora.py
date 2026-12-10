"""HG-R02 — Huginn LoRA gradient, frozen base-hash verification, and reload qualification.

Requires `THEOREM_RUN_HUGINN_LORA=1`, compatible PEFT/PyTorch GPU runtime, and an
authorized small training corpus. Unsupported PEFT/runtime is an honest research blocker.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from apps.harness_generations.contract import HUGINN_MODEL_ID, HUGINN_MODEL_REVISION


def _parameter_digest(named_params) -> str:
    import torch

    h = hashlib.sha256()
    for name, tensor in sorted(named_params, key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return f"sha256:{h.hexdigest()}"


def test_hg_r02_huginn_lora_gradient_frozen_base_and_reload(tmp_path: Path):
    if os.environ.get("THEOREM_RUN_HUGINN_LORA") != "1":
        pytest.skip(
            f"BLOCKED (owner-authorized GPU LoRA training required): set THEOREM_RUN_HUGINN_LORA=1 "
            f"with PEFT/PyTorch GPU runtime for {HUGINN_MODEL_ID}@{HUGINN_MODEL_REVISION}."
        )

    import torch  # type: ignore[import-not-found]
    from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        pytest.skip("BLOCKED: CUDA GPU required for Huginn-3.5B LoRA training qualification.")

    training_path = Path(os.environ["THEOREM_HUGINN_LORA_TRAIN_TEXT"])
    independent_path = Path(os.environ["THEOREM_HUGINN_LORA_ASSESS_TEXT"])
    training = training_path.read_bytes()
    independent = independent_path.read_bytes()
    assert training and independent and training != independent
    max_length = int(os.environ["THEOREM_HUGINN_LORA_MAX_TOKENS"])
    assert max_length > 1
    tokenizer = AutoTokenizer.from_pretrained(
        HUGINN_MODEL_ID, revision=HUGINN_MODEL_REVISION, trust_remote_code=True
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        HUGINN_MODEL_ID,
        revision=HUGINN_MODEL_REVISION,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).cuda()
    pre_wrap_params = dict(base_model.named_parameters())
    base_before = _parameter_digest(pre_wrap_params.items())

    lora_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["Wqkv", "proj"], bias="none")
    peft_model = get_peft_model(base_model, lora_cfg)
    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad], lr=1e-4
    )
    def input_batch(payload):
        return tokenizer(payload.decode("utf-8"), return_tensors="pt", truncation=True,
                         max_length=max_length).to("cuda")

    batch = input_batch(training)
    loss = peft_model(**batch, labels=batch["input_ids"]).loss
    loss.backward()
    grad_norms = [
        float(p.grad.norm().item())
        for p in peft_model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert any(g > 0.0 for g in grad_norms), "LoRA parameters must receive non-zero gradients"
    optimizer.step()

    adapter_dir = tmp_path / "huginn_lora_v1"
    peft_model.save_pretrained(adapter_dir)

    assert _parameter_digest(pre_wrap_params.items()) == base_before
    assessment_batch = input_batch(independent)
    peft_model.eval()
    with torch.no_grad():
        before_reload = peft_model(**assessment_batch).logits.detach().cpu()
    del optimizer, peft_model, base_model, pre_wrap_params
    torch.cuda.empty_cache()

    # Verify the serialized adapter by loading onto a fresh exact base.
    reloaded_base = AutoModelForCausalLM.from_pretrained(
        HUGINN_MODEL_ID,
        revision=HUGINN_MODEL_REVISION,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).cuda()
    assert _parameter_digest(reloaded_base.named_parameters()) == base_before
    reloaded_peft = PeftModel.from_pretrained(reloaded_base, adapter_dir)
    reloaded_peft.eval()
    with torch.no_grad():
        after_reload = reloaded_peft(**assessment_batch).logits.detach().cpu()
    assert torch.isfinite(after_reload).all()
    torch.testing.assert_close(before_reload, after_reload, atol=0.02, rtol=0.02)
