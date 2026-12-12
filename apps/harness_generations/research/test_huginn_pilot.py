"""Offline contract evidence. These checks do not run a model or qualify a GPU."""

import pytest


def test_decode_requires_a_real_bounded_continuation():
    from .huginn_training import continuation_tokens

    assert continuation_tokens([1, 2], [1, 2, 3], 2) == [3]
    for output in ([1, 2], [9, 2, 3], [1, 2, 3, 4, 5]):
        with pytest.raises(RuntimeError):
            continuation_tokens([1, 2], output, 2)


def test_synthetic_pilot_plan_keeps_training_and_independent_probe_disjoint():
    from .huginn_pilot import synthetic_plan
    from .huginn_training import next_token_pairs

    plan = synthetic_plan()
    assert plan["training_steps_per_batch"] == 1
    assert plan["recurrence_depth"] == 2
    assert len(set(plan["training"]) | set(plan["tasks"])) == 4
    assert all(task["prompt"] not in plan["training"].values() for task in plan["tasks"].values())
    assert next_token_pairs([11, 12, 13]) == ([11, 12], [12, 13])


def test_reviewed_raven_code_cpu_compatibility(tmp_path, monkeypatch):
    """Tiny random weights exercise the exact vendor code, not the 3.5B checkpoint."""
    import importlib
    import os
    from pathlib import Path

    source = os.environ.get("THEOREM_HUGINN_REVIEWED_SOURCE")
    if not source:
        pytest.skip("operator-reviewed pinned Raven Python files and CPU torch are required")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    from ..contract_values import sha256_prefixed
    from .huginn_pilot import CODE_DIGESTS
    from .huginn_training import _parameter_digest, continuation_tokens, next_token_pairs

    module = tmp_path / "reviewed_raven"
    module.mkdir()
    (module / "__init__.py").touch()
    for filename, digest in CODE_DIGESTS.items():
        if not filename.endswith(".py"):
            continue
        raw = (Path(source) / filename).read_bytes()
        assert sha256_prefixed(raw) == f"sha256:{digest}"
        (module / filename).write_bytes(raw)
    monkeypatch.syspath_prepend(str(tmp_path))
    raven = importlib.import_module("reviewed_raven.raven_modeling_minimal")
    config = raven.RavenConfig(
        n_embd=32, n_heads=4, n_layers=3, block_size=32, vocab_size=64,
        padding_multiple=8, intermediate_size=64, n_layers_in_prelude=1,
        n_layers_in_recurrent_block=1, n_layers_in_coda=1, torch_dtype="float32",
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    torch.manual_seed(1)
    base = raven.RavenForCausalLM(config)
    ids = [1, 5, 9, 7]
    output = base.generate(input_ids=torch.tensor([ids]), num_steps=2, max_new_tokens=2,
                           do_sample=False, use_cache=False)
    assert continuation_tokens(ids, output[0].tolist(), 2)

    # Exercise the serving path against the actual reviewed generation
    # implementation on CPU. Cancel immediately after its first decode.
    from .huginn_worker import _decode

    class TinyTokenizer:
        def encode(self, prompt, **kwargs):
            assert kwargs["truncation"] and kwargs["max_length"] == 2048
            return ids

        def decode(self, suffix, **kwargs):
            assert len(suffix) == 1
            return "one bounded token"

    stops = iter([False, True])
    assert _decode(base, TinyTokenizer(), "Review this", 2, 5, lambda: next(stops)) == "one bounded token"

    base_path = tmp_path / "base"
    base.save_pretrained(base_path, safe_serialization=True)
    params = dict(base.named_parameters())
    digest = _parameter_digest(torch, params)
    adapter = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["Wqkv", "proj"]))
    inputs, labels = next_token_pairs(ids)
    loss = adapter(input_ids=torch.tensor([inputs]), labels=torch.tensor([labels]),
                   num_steps=torch.tensor([0, 2]), use_cache=False).loss
    assert torch.isfinite(loss)
    loss.backward()
    trainable = {name: p for name, p in adapter.named_parameters() if p.requires_grad}
    assert all("lora_" in name for name in trainable)
    assert any(p.grad is not None and p.grad.float().norm() > 0
               for name, p in trainable.items() if ".core_block." in name)
    torch.optim.AdamW(trainable.values(), lr=1e-3).step()
    assert _parameter_digest(torch, params) == digest
    adapter_path = tmp_path / "adapter"
    adapter.save_pretrained(adapter_path, safe_serialization=True)
    fresh = raven.RavenForCausalLM.from_pretrained(base_path, local_files_only=True)
    assert _parameter_digest(torch, dict(fresh.named_parameters())) == digest
    restored = PeftModel.from_pretrained(fresh, adapter_path, local_files_only=True)
    with torch.inference_mode():
        torch.manual_seed(11)
        original = adapter.eval()(input_ids=torch.tensor([[1, 19, 21]]), num_steps=2).logits
        torch.manual_seed(11)
        replay = restored.eval()(input_ids=torch.tensor([[1, 19, 21]]), num_steps=2).logits
    torch.testing.assert_close(original, replay)


def test_research_receipt_cannot_replace_a_completed_record(tmp_path):
    from .runtime import _records

    _records(tmp_path, "measurement", {"tokens": 3})
    with pytest.raises(FileExistsError):
        _records(tmp_path, "measurement", {"tokens": 999})
    assert (tmp_path / "measurement.json").read_text() == '{"tokens": 3}'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["measurement.json"]
