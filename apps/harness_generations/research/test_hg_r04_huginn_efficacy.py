"""HG-R04 — Preregistered paired efficacy study: does asynchronous Huginn help the primary model?"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest


def test_hg_r04_preregistered_async_huginn_efficacy_study():
    if os.environ.get("THEOREM_RUN_RESEARCH_STUDY") != "1":
        pytest.skip(
            "BLOCKED (preregistered live empirical study required): set THEOREM_RUN_RESEARCH_STUDY=1 "
            "and THEOREM_PREREGISTRATION_JSON with agreed task families, minimum useful effect, "
            "equal-budget baselines, and stopping rules."
        )
    prereg_path = os.environ.get("THEOREM_PREREGISTRATION_JSON")
    if not prereg_path or not Path(prereg_path).exists():
        pytest.skip("BLOCKED: missing preregistration JSON specified by THEOREM_PREREGISTRATION_JSON.")
    prereg = json.loads(Path(prereg_path).read_text(encoding="utf-8"))
    for required in ("task_families", "minimum_useful_effect", "stopping_rule", "equal_budget_baseline"):
        assert required in prereg, f"preregistration missing required field `{required}`"
    pytest.skip("BLOCKED: live randomized paired study execution requires owner-approved compute budget.")
