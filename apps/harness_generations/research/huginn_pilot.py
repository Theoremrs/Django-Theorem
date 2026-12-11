"""Standalone, synthetic HG-R01/R02 pilot. Nothing in this module provisions compute."""

import argparse
import hashlib
import importlib.metadata
import platform
from pathlib import Path
import subprocess
import sys

from ..contract_values import HUGINN_MODEL_ID, HUGINN_MODEL_REVISION, sha256_prefixed
from .huginn_training import HuginnContinualRuntime
from .runtime import _digest, _records, validate_continual

VERSIONS = {
    "torch": "2.6.0+cu124", "transformers": "4.51.3", "peft": "0.15.2",
    "accelerate": "1.6.0", "huggingface_hub": "0.30.2", "safetensors": "0.5.3",
    "httpx": "0.28.1", "numpy": "1.26.4", "tokenizers": "0.21.1",
}
SNAPSHOT_FILES = {
    "model-00001-of-00004.safetensors": 4771970936,
    "model-00002-of-00004.safetensors": 4744780096,
    "model-00003-of-00004.safetensors": 4744737616,
    "model-00004-of-00004.safetensors": 1384120448,
    "model.safetensors.index.json": 6188,
    "tokenizer.json": 2726482,
    "tokenizer_config.json": 6624,
    "special_tokens_map.json": 435,
    "generation_config.json": 178,
    "config.json": 1447,
    "raven_config_minimal.py": 3913,
    "raven_modeling_minimal.py": 88021,
}
CODE_DIGESTS = {
    "config.json": "e9fe79df06a783ca33a76038c59a715b6a62f15c4a5b17b9681e697fea46c79c",
    "raven_config_minimal.py": "36a39939e76dc9e8f7563187c6498e012ca7f64a3d86b32ff1daa7f4c41a4278",
    "raven_modeling_minimal.py": "a1d447da93c605a6dc11fbc17cbc7185663f4a41ae12335b34b5847edf0f84aa",
}
TOKENIZER_AND_INDEX_DIGESTS = {
    "generation_config.json": "3ed2b71c39d566df6ab667a2b843322cbafd2dd7dace7a27bc39dc7c3c3627ee",
    "model.safetensors.index.json": "a28061573e97ba3645b482c11d82ba903b40942de0113472b30afb5a3cf4c1eb",
    "tokenizer.json": "9cc201a5061b70aba0d227ef9766fcfe21e0989e0c0ba442b4d7732c4de12308",
    "tokenizer_config.json": "ff9e171e16f200e7865c27fa38e661722848ab665af1610d5bb2b62502d6cdcf",
    "special_tokens_map.json": "1291ad5fcb7b7628c3885a2d973f165d006cb87530ca368db90374dc9942224e",
}
WEIGHT_DIGESTS = {
    "model-00001-of-00004.safetensors": "5b461584b74249e87eabec34b59a13e188791dd8a7ccf2c7be95bb7fa8383e43",
    "model-00002-of-00004.safetensors": "44bac332b204abb687b2820eb0fadcb5795fdb0cfc06b3b6f2ac5241eec5c591",
    "model-00003-of-00004.safetensors": "07160dce9da01918d0b0bf2159ffe11d007e1fbe661d687ad4a7b0e65bde4e84",
    "model-00004-of-00004.safetensors": "40ce4f159938857dbbfa1020962045e1b96303ff902cfa76051ce54d2d51dea4",
}
DEPTHS = (2, 4)


def synthetic_plan():
    plan = {
        "batch_a_lineage_ids": ["synthetic-train-a"],
        "batch_b_lineage_ids": ["synthetic-train-b"],
        "prior_lineage_ids": ["synthetic-parser-snapshot"],
        "new_lineage_ids": ["synthetic-arithmetic-snapshot"],
        "training": {
            "synthetic-train-a": "A chessboard alternates light and dark squares. Each row has eight squares.",
            "synthetic-train-b": "A week has seven days. Wednesday comes after Tuesday.",
        },
        "tasks": {
            "synthetic-parser-snapshot": {
                "prompt": "Snapshot 1: a parser test fails on an empty buffer. One useful next check is",
                "expected": "to inspect empty input handling",
            },
            "synthetic-arithmetic-snapshot": {
                "prompt": "Snapshot 2: a unit test checks 2 + 2. The expected result is",
                "expected": "4",
            },
        },
        "training_steps_per_batch": 1, "max_input_tokens": 48, "max_new_tokens": 8,
        "recurrence_depth": 2, "budget_per_run": 56, "seed": 173,
        "minimum_useful_effect": 1.0, "max_prior_success_drop": 0.0,
    }
    validate_continual(plan)
    return plan


def snapshot(*, prepare=False):
    from huggingface_hub import snapshot_download

    directory = Path(snapshot_download(
        HUGINN_MODEL_ID, revision=HUGINN_MODEL_REVISION, allow_patterns=list(SNAPSHOT_FILES),
        local_files_only=not prepare, max_workers=2,
    ))
    for name, size in SNAPSHOT_FILES.items():
        if (directory / name).stat().st_size != size:
            raise RuntimeError(f"pinned snapshot size mismatch for {name}")
    for name, expected in (CODE_DIGESTS | TOKENIZER_AND_INDEX_DIGESTS | WEIGHT_DIGESTS).items():
        with (directory / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise RuntimeError(f"pinned snapshot identity mismatch for {name}")
    return directory


def runtime_identity():
    import torch

    installed = {name: importlib.metadata.version(name) for name in VERSIONS}
    if (
        installed != VERSIONS or sys.version_info[:2] != (3, 11) or torch.version.cuda != "12.4"
        or sys.platform != "linux" or platform.machine() != "x86_64"
    ):
        raise RuntimeError(f"unexpected pilot runtime versions: {installed}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("pilot requires one visible NVIDIA GPU with native bfloat16")
    device = torch.cuda.get_device_properties(0)
    if device.major < 8 or device.total_memory < 22 * 1024**3:
        raise RuntimeError("pilot requires an Ampere-or-newer 24 GB-class GPU")
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True, timeout=10,
    ).splitlines()[0].strip()
    return {
        "python": sys.version.split()[0], "packages": installed, "cuda": torch.version.cuda,
        "device": device.name, "device_bytes": device.total_memory, "driver": driver,
    }


def run_gates(output, stages, *, plan=None):
    plan = synthetic_plan() if plan is None else plan
    validate_continual(plan)
    _records(output, "plan", plan)
    snapshot()
    _records(output, "runtime", {
        **runtime_identity(), "model_id": HUGINN_MODEL_ID, "revision": HUGINN_MODEL_REVISION,
        "plan_digest": _digest(plan), "provider_cost_usd": None,
        "provider_cost_status": "requires_provider_settlement",
    })
    runtime = HuginnContinualRuntime(plan, output)
    if "r01" in stages:
        for depth in DEPTHS:
            for lineage in plan["tasks"]:
                text, measured = runtime.measure_base(lineage, depth)
                _records(output, f"r01-{lineage}-depth{depth}", {
                    **measured, "lineage_id": lineage, "continuation": text,
                    "base_digest": runtime.base_digest(), "plan_digest": _digest(plan),
                    "continuation_sha256": sha256_prefixed(text.encode()),
                    "output_contract_valid": True, "persistent_cross_snapshot_state_inferred": False,
                })
    if "r02" in stages:
        _records(output, "r02-reload", runtime.qualify_first_batch())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "r01", "r02", "both"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, exist_ok=False)
    if args.stage == "prepare":
        snapshot(prepare=True)
        _records(args.output, "snapshot", {
            "model_id": HUGINN_MODEL_ID, "revision": HUGINN_MODEL_REVISION,
            "files": SNAPSHOT_FILES, "reviewed_code_sha256": CODE_DIGESTS,
            "weight_lfs_sha256": WEIGHT_DIGESTS,
            "tokenizer_and_index_sha256": TOKENIZER_AND_INDEX_DIGESTS,
        })
        return
    try:
        run_gates(args.output, ("r01", "r02") if args.stage == "both" else (args.stage,))
    except Exception as exc:
        _records(args.output, "disposition", {"status": "failed", "error_class": type(exc).__name__})
        raise
    _records(args.output, "disposition", {
        "status": "technical_checks_passed", "provider_cost_usd": None, "active_adapter_changed": False,
    })


if __name__ == "__main__":
    main()
