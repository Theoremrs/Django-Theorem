"""HG-R06 is optional: the shipped Huginn runtime exposes no scoped state checkpoint."""
import pytest


def test_hg_r06_persistent_recurrent_state_optional_research():
    pytest.skip("no supported scoped Huginn checkpoint/restore or revocation runtime")
