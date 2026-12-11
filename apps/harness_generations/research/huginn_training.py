"""Bounded sequential LoRA for the reviewed, pre-provisioned Huginn snapshot."""
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import tempfile
import time

from ..contract_values import HUGINN_MODEL_ID, HUGINN_MODEL_REVISION, sha256_prefixed
from .runtime import _digest, _number, _records, validate_continual
from .study import Run


def _parameter_digest(torch, params):
    digest = hashlib.sha256()
    for name, tensor in sorted(params.items()):
        digest.update(f"{name}\0{tensor.dtype}\0{list(tensor.shape)}\0".encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return "sha256:" + digest.hexdigest()


def next_token_pairs(tokens):
    """The pinned Raven forward computes CE directly, without shifting labels."""
    if len(tokens) < 2:
        raise ValueError("training text requires at least two tokens")
    return tokens[:-1], tokens[1:]


def continuation_tokens(prompt, sequence, max_new_tokens):
    if sequence[:len(prompt)] != prompt:
        raise RuntimeError("generated sequence did not preserve exact input tokens")
    suffix = sequence[len(prompt):]
    if not suffix or len(suffix) > max_new_tokens:
        raise RuntimeError("generation returned no continuation or exceeded its output ceiling")
    return suffix


def measure_continuation(torch, tokenizer, model, ids, *, depth, max_new_tokens, seed, require_text=True):
    inputs = torch.tensor([ids], device="cuda")
    device = inputs.device
    model.eval()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    with torch.random.fork_rng(devices=[device]), torch.inference_mode():
        torch.manual_seed(seed)
        output = model.generate(
            input_ids=inputs, max_new_tokens=max_new_tokens, do_sample=False,
            num_steps=depth, use_cache=False,
        )
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if output.ndim != 2 or output.shape[0] != 1:
        raise RuntimeError("generation did not return a single token sequence")
    suffix = continuation_tokens(ids, output[0].tolist(), max_new_tokens)
    text = tokenizer.decode(suffix, skip_special_tokens=True).strip()
    if not text and require_text:
        raise RuntimeError("generation has no non-special continuation text")
    return text, {
        "elapsed_ms": elapsed_ms,
        "input_tokens": len(ids),
        "new_tokens": len(suffix),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "recurrence_depth": depth,
    }


def _adapter_files(path):
    names = ["adapter_config.json", "adapter_model.safetensors"]
    if (path / "independent_probe.safetensors").exists():
        names.append("independent_probe.safetensors")
    return {name: sha256_prefixed((path / name).read_bytes()) for name in names}


class HuginnContinualRuntime:
    def __init__(self, plan, output):
        validate_continual(plan)
        self.plan = deepcopy(plan)
        self.output = output
        self.plan_digest = _digest(plan)
        self._loaded = None
        self._base = None
        self._active = None
        self._tokenizer = None
        self._torch = None

    def _libraries(self):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("approved Huginn runtime requires CUDA with bfloat16 support")
        return torch, LoraConfig, PeftModel, get_peft_model, AutoModelForCausalLM, AutoTokenizer

    def _open_base(self):
        torch, _, _, _, Model, Tokenizer = self._libraries()
        self._torch = torch
        self._loaded = None
        self._active = None
        torch.cuda.empty_cache()
        pinned = {"revision": HUGINN_MODEL_REVISION, "trust_remote_code": True, "local_files_only": True}
        if self._tokenizer is None:
            self._tokenizer = Tokenizer.from_pretrained(HUGINN_MODEL_ID, **pinned)
        base = Model.from_pretrained(
            HUGINN_MODEL_ID, **pinned, torch_dtype=torch.bfloat16, use_safetensors=True,
        ).cuda()
        params = dict(base.named_parameters())
        digest = _parameter_digest(torch, params)
        if self._base is not None and digest != self._base:
            raise RuntimeError("reopened pinned Huginn base differs from the original")
        self._base = digest
        return base, params

    def base_digest(self):
        if self._base is None:
            self._loaded, _ = self._open_base()
        return self._base

    def _adapter(self, digest):
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError("invalid adapter digest")
        path = self.output / digest.split(":")[1]
        manifest = json.loads((path / "manifest.json").read_text())
        if (_digest(manifest) != digest or manifest["files"] != _adapter_files(path)
                or manifest["base_digest"] != self._base
                or manifest["plan_digest"] != self.plan_digest
                or manifest["base_revision"] != HUGINN_MODEL_REVISION):
            raise ValueError("adapter differs from its approved immutable manifest")
        return path, manifest

    def _token_ids(self, text):
        tokens = self._tokenizer.encode(text, truncation=False, add_special_tokens=True)
        if not tokens or len(tokens) > self.plan["max_input_tokens"]:
            raise ValueError("approved text is empty or exceeds the token ceiling")
        return tokens

    def _generate(self, model, lineage):
        task = self.plan["tasks"][lineage]
        text, record = measure_continuation(
            self._torch, self._tokenizer, model, self._token_ids(task["prompt"]),
            depth=self.plan["recurrence_depth"], max_new_tokens=self.plan["max_new_tokens"],
            seed=self.plan["seed"], require_text=False,
        )
        return text, record["input_tokens"] + record["new_tokens"], int(record["elapsed_ms"])

    def _independent_logits(self, model, lineage):
        torch = self._torch
        ids = self._token_ids(self.plan["tasks"][lineage]["prompt"])
        inputs = torch.tensor([ids], device="cuda")
        model.eval()
        with torch.random.fork_rng(devices=[inputs.device]), torch.inference_mode():
            torch.manual_seed(self.plan["seed"])
            logits = model(input_ids=inputs, num_steps=self.plan["recurrence_depth"],
                           use_cache=False).logits[0, -1].float().cpu().contiguous()
        if not torch.isfinite(logits).all():
            raise RuntimeError("independent probe logits are nonfinite")
        return logits

    def train_immutable(self, batch, parent):
        if (batch, parent is None) not in {("batch_a", True), ("batch_b", False)}:
            raise ValueError("continual adaptation requires the approved sequential batches")
        base, params = self._open_base()
        torch, LoraConfig, PeftModel, wrap, _, _ = self._libraries()
        torch.manual_seed(self.plan["seed"] + int(batch == "batch_b"))
        if parent is None:
            model = wrap(base, LoraConfig(r=8, lora_alpha=16, target_modules=["Wqkv", "proj"], bias="none"))
        else:
            path, manifest = self._adapter(parent)
            if manifest["batch"] != "batch_a":
                raise ValueError("batch B must descend directly from the sealed batch A adapter")
            model = PeftModel.from_pretrained(base, path, is_trainable=True, local_files_only=True)
        trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if not trainable or any("lora_" not in name for name in trainable):
            raise RuntimeError("trainable parameters must be exactly LoRA parameters")
        before = _parameter_digest(torch, trainable)
        optimizer = torch.optim.AdamW(trainable.values(), lr=1e-4)
        lineages = self.plan[f"{batch}_lineage_ids"]
        examples = [next_token_pairs(self._token_ids(self.plan["training"][lid])) for lid in lineages]
        losses, gradients, recurrent_gradients = [], [], []
        model.train()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started_training = time.perf_counter()
        for step in range(self.plan["training_steps_per_batch"]):
            inputs, labels = examples[step % len(examples)]
            optimizer.zero_grad(set_to_none=True)
            loss = model(
                input_ids=torch.tensor([inputs], device="cuda"),
                labels=torch.tensor([labels], device="cuda"),
                # A scalar puts all recurrent steps under no_grad in this Raven revision.
                num_steps=torch.tensor([0, self.plan["recurrence_depth"]]),
                use_cache=False,
            ).loss
            value = float(loss.detach())
            if not math.isfinite(value):
                raise RuntimeError("Huginn reported nonfinite training loss")
            loss.backward()
            recurrent_norms = [
                float(param.grad.detach().float().norm())
                for name, param in trainable.items()
                if ".core_block." in name and param.grad is not None
            ]
            recurrent_gradients.append(max(recurrent_norms, default=0.0))
            norm = float(torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0,
                                                       error_if_nonfinite=True))
            optimizer.step()
            losses.append(value)
            gradients.append(norm)
        torch.cuda.synchronize()
        training_measurements = {
            "training_elapsed_ms": (time.perf_counter() - started_training) * 1000,
            "training_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "training_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        after = _parameter_digest(torch, trainable)
        if not any(norm > 0 for norm in gradients) or after == before:
            raise RuntimeError("LoRA gradients did not change any adapter weights")
        if not any(norm > 0 for norm in recurrent_gradients):
            raise RuntimeError("LoRA training did not backpropagate through a recurrent block")
        base_after = _parameter_digest(torch, params)
        if base_after != self._base:
            raise RuntimeError("frozen Huginn base changed during adaptation")

        probe_lineage = self.plan["prior_lineage_ids"][0]
        probe, _, _ = self._generate(model, probe_lineage)
        with tempfile.TemporaryDirectory(dir=self.output) as staging:
            artifact = Path(staging) / "artifact"
            model.save_pretrained(artifact, safe_serialization=True)
            from safetensors.torch import save_file

            save_file({"next_token_logits": self._independent_logits(model, probe_lineage)},
                      artifact / "independent_probe.safetensors")
            manifest = {
                "model_id": HUGINN_MODEL_ID, "base_revision": HUGINN_MODEL_REVISION,
                "base_digest": self._base, "batch": batch, "parent": parent,
                "plan_digest": self.plan_digest,
                "dataset_digest": _digest({lid: self.plan["training"][lid] for lid in lineages}),
                "runtime": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft")},
                **training_measurements,
                "loss": losses, "clipped_gradient_input_norms": gradients,
                "recurrent_lora_gradient_max_norms": recurrent_gradients,
                "gradient_recurrence_steps": [0, self.plan["recurrence_depth"]],
                "adapter_parameters_before": before, "adapter_parameters_after": after,
                "base_after_digest": base_after,
                "probe_digest": sha256_prefixed(probe.encode()),
                "files": _adapter_files(artifact),
            }
            digest = _digest(manifest)
            _records(artifact, "manifest", manifest)
            artifact.rename(self.output / digest.split(":")[1])
        return digest

    def restore_and_identify(self, adapter):
        base, _ = self._open_base()
        if adapter is not None:
            path, manifest = self._adapter(adapter)
            _, _, PeftModel, _, _, _ = self._libraries()
            base = PeftModel.from_pretrained(base, path, is_trainable=False, local_files_only=True)
            probe, _, _ = self._generate(base, self.plan["prior_lineage_ids"][0])
            if sha256_prefixed(probe.encode()) != manifest["probe_digest"]:
                raise RuntimeError("restored Huginn adapter did not reproduce its sealed probe")
            logits_path = path / "independent_probe.safetensors"
            if logits_path.exists():
                from safetensors.torch import load_file

                sealed_logits = load_file(logits_path)["next_token_logits"]
                logits = self._independent_logits(base, self.plan["prior_lineage_ids"][0])
                self._torch.testing.assert_close(logits, sealed_logits, atol=0.02, rtol=0.02)
        self._loaded = base
        self._active = adapter
        return adapter

    def run_adapter(self, lineage, adapter, budget):
        _number(budget, lower=self.plan["max_input_tokens"] + self.plan["max_new_tokens"],
                upper=self.plan["budget_per_run"])
        if self._loaded is None or self._active != adapter:
            self.restore_and_identify(adapter)
        text, tokens, latency = self._generate(self._loaded, lineage)
        return Run(float(text == self.plan["tasks"][lineage]["expected"].strip()), tokens, True,
                   {"adapter_digest": adapter, "latency_ms": latency,
                    "base_revision": HUGINN_MODEL_REVISION,
                    "recurrence_depth": self.plan["recurrence_depth"]})

    def measure_base(self, lineage, depth):
        if self._loaded is None or self._active is not None:
            self.restore_and_identify(None)
        return measure_continuation(
            self._torch, self._tokenizer, self._loaded, self._token_ids(self.plan["tasks"][lineage]["prompt"]),
            depth=depth, max_new_tokens=self.plan["max_new_tokens"], seed=self.plan["seed"],
        )

    def qualify_first_batch(self):
        digest = self.train_immutable("batch_a", None)
        self.restore_and_identify(digest)
        _, manifest = self._adapter(digest)
        if "independent_probe.safetensors" not in manifest["files"]:
            raise RuntimeError("adapter has no sealed numerical independent probe")
        return {
            "adapter_digest": digest, "base_digest": self.base_digest(), "manifest": manifest,
            "independent_case": self.plan["prior_lineage_ids"][0],
            "numeric_reload_rtol": 0.02, "numeric_reload_atol": 0.02,
            "fresh_base_reload_verified": True, "active_adapter_changed": False,
        }

    def record(self, family, result):
        _records(self.output, f"continual-{family}", {"plan_digest": self.plan_digest, "result": result})
