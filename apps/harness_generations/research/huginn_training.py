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

from ..contract import HUGINN_MODEL_ID, HUGINN_MODEL_REVISION, sha256_prefixed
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


def _adapter_files(path):
    names = ("adapter_config.json", "adapter_model.safetensors")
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
        torch = self._torch
        task = self.plan["tasks"][lineage]
        ids = self._token_ids(task["prompt"])
        inputs = torch.tensor([ids], device="cuda")
        model.eval()
        started = time.monotonic()
        with torch.random.fork_rng(devices=[inputs.device]), torch.inference_mode():
            # The pinned recurrent state initializer is stochastic even for greedy decoding.
            torch.manual_seed(self.plan["seed"])
            output = model.generate(
                input_ids=inputs, max_new_tokens=self.plan["max_new_tokens"],
                do_sample=False, num_steps=self.plan["recurrence_depth"],
            )
        if output.ndim != 2 or output.shape[0] != 1 or output.shape[-1] <= len(ids):
            raise RuntimeError("pinned Huginn runtime returned no continuation")
        count = int(output.shape[-1])
        if count - len(ids) > self.plan["max_new_tokens"]:
            raise RuntimeError("pinned Huginn generation exceeded the approved output ceiling")
        text = self._tokenizer.decode(output[0, len(ids):], skip_special_tokens=True).strip()
        return text, count, int((time.monotonic() - started) * 1000)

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
        losses, gradients = [], []
        model.train()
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
            norm = float(torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0,
                                                       error_if_nonfinite=True))
            optimizer.step()
            losses.append(value)
            gradients.append(norm)
        if not any(norm > 0 for norm in gradients) or _parameter_digest(torch, trainable) == before:
            raise RuntimeError("LoRA gradients did not change any adapter weights")
        if _parameter_digest(torch, params) != self._base:
            raise RuntimeError("frozen Huginn base changed during adaptation")

        probe_lineage = self.plan["prior_lineage_ids"][0]
        probe, _, _ = self._generate(model, probe_lineage)
        with tempfile.TemporaryDirectory(dir=self.output) as staging:
            artifact = Path(staging) / "artifact"
            model.save_pretrained(artifact, safe_serialization=True)
            manifest = {
                "model_id": HUGINN_MODEL_ID, "base_revision": HUGINN_MODEL_REVISION,
                "base_digest": self._base, "batch": batch, "parent": parent,
                "plan_digest": self.plan_digest,
                "dataset_digest": _digest({lid: self.plan["training"][lid] for lid in lineages}),
                "runtime": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft")},
                "loss": losses, "clipped_gradient_input_norms": gradients,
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

    def record(self, family, result):
        _records(self.output, f"continual-{family}", {"plan_digest": self.plan_digest, "result": result})
