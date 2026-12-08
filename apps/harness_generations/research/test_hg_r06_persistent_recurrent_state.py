"""HG-R06 — Optional persistent recurrent state research qualification."""

from __future__ import annotations

import os

import pytest


def test_hg_r06_persistent_recurrent_state_optional_research():
    if os.environ.get("THEOREM_RUN_RESEARCH_STUDY") != "1":
        pytest.skip(
            "DEFERRED / BLOCKED (optional persistent recurrent state research): core and stateless "
            "asynchronous cognition are unaffected. Set THEOREM_RUN_RESEARCH_STUDY=1 only when an "
            "approved Huginn recurrent-inference runtime exposes safe checkpoint/restore hooks."
        )
    if os.environ.get("THEOREM_HUGINN_CHECKPOINT_HOOK_AVAILABLE") != "1":
        pytest.skip(
            "DEFERRED: approved runtime does not expose safe recurrent hidden-state checkpoint/restore; "
            "stateless snapshot cognition remains authoritative."
        )
    pytest.skip("BLOCKED: awaiting owner-authorized live recurrent-state fidelity run.")
