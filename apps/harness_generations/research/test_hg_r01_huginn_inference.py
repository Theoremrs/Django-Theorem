"""HG-R01 live pinned inference. The standalone pilot writes durable receipts."""

import os
from pathlib import Path

import pytest

from .huginn_pilot import run_gates


def test_hg_r01_huginn_inference_qualification():
    if os.environ.get("THEOREM_RUN_HUGINN_LIVE") != "1":
        pytest.skip("owner-authorized CUDA and the exact prepared Huginn snapshot are required")
    output = Path(os.environ["THEOREM_PROTECTED_RESEARCH_OUTPUT"]) / "r01-pilot"
    output.mkdir(mode=0o700, exist_ok=False)
    run_gates(output, ("r01",))
