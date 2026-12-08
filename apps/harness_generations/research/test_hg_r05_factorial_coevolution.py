"""HG-R05 — 2x2 structure x adapter factorial coevolution study."""

from __future__ import annotations

import os

import pytest


def test_hg_r05_structure_x_adapter_factorial_coevolution_study():
    if os.environ.get("THEOREM_RUN_RESEARCH_STUDY") != "1":
        pytest.skip(
            "BLOCKED (preregistered 2x2 factorial study required): set THEOREM_RUN_RESEARCH_STUDY=1 "
            "with qualified incumbent/candidate structural revisions and base/adapted Huginn weights."
        )
    pytest.skip(
        "BLOCKED: awaiting owner-authorized live 2x2 factorial compute run "
        "(neither, structure_only, adapter_only, both)."
    )
