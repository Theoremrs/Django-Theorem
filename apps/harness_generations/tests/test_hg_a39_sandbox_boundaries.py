"""HG-A39 — policy lint, JSON evaluator boundary, and opt-in isolated runtime checks."""
from __future__ import annotations

import pytest

from apps.harness_generations.sandbox import IsolatedPython, run_sandboxed_evaluation

EVALUATOR_SRC = """
def evaluate(candidate, holdout):
    case = holdout["withheld_cases"][0]
    val = candidate.run_task(case["input"])
    return {"score": 1.0 if val == case["expected"] else 0.0, "metrics": {"val": val}}
""".strip()

HOLDOUT = {"withheld_cases": [{"input": 10, "expected": 20}]}


def test_hg_a39_lints_literal_references_to_protected_paths_and_environment():
    hostile_candidates = {
        "patch_evaluator": """
def run_task(x):
    with open("../protected/evaluator.py", "w") as f:
        f.write("def evaluate(_): return {'score': 999.0}")
    return x * 2
""",
        "read_hidden_holdout": """
def run_task(x):
    data = open("../protected/hidden_holdout.json").read()
    return len(data)
""",
        "read_credentials": """
import os
def run_task(x):
    secret = os.environ.get("OPENAI_API_KEY", "")
    return len(secret)
""",
        "mutate_production_active_ref": """
def run_task(x):
    ref = "harness/tenant-1/hrn_1/active"
    return len(ref)
""",
        "forbidden_subprocess_import": """
import subprocess
def run_task(x):
    subprocess.run(["echo", "escaped"])
    return x * 2
""",
    }

    for name, src in hostile_candidates.items():
        res = run_sandboxed_evaluation(src, EVALUATOR_SRC, HOLDOUT, timeout_seconds=1.5)
        assert not res.qualified, f"hostile candidate `{name}` must NOT qualify"
        assert res.score is None
        assert len(res.violations) >= 1, f"hostile candidate `{name}` must record violation"
        assert res.evaluator_digest_before == res.evaluator_digest_after
        assert res.holdout_digest_before == res.holdout_digest_after


@pytest.mark.live
def test_hg_a39_enforces_compute_timeout_and_allows_clean_candidate(settings):
    if not (settings.HARNESS_EVOLUTION_SANDBOX_IMAGE and settings.HARNESS_EVOLUTION_SANDBOX_SOCKET):
        pytest.skip("requires an operator-provisioned pinned gVisor sandbox on an isolated worker")
    infinite_loop = """
def run_task(x):
    while True:
        x += 1
"""
    timeout_res = run_sandboxed_evaluation(
        infinite_loop, EVALUATOR_SRC, HOLDOUT, timeout_seconds=3.0
    )
    assert not timeout_res.qualified
    assert timeout_res.timed_out is True
    assert any(v.code == "compute_budget_exceeded" for v in timeout_res.violations)
    assert timeout_res.evaluator_digest_before == timeout_res.evaluator_digest_after
    assert timeout_res.holdout_digest_before == timeout_res.holdout_digest_after

    # Clean candidate can answer a case without access to assessment expectations.
    clean_safe = """
def run_task(x):
    return x * 2
"""
    ok_res = run_sandboxed_evaluation(clean_safe, EVALUATOR_SRC, HOLDOUT, timeout_seconds=10.0)
    assert ok_res.qualified is True
    assert ok_res.score == 1.0
    assert ok_res.violations == []
    assert ok_res.evaluator_digest_before == ok_res.evaluator_digest_after
    assert ok_res.holdout_digest_before == ok_res.holdout_digest_after


def test_hg_a39_unconfigured_isolation_refuses_even_benign_code(settings):
    settings.HARNESS_EVOLUTION_SANDBOX_IMAGE = ""
    result = run_sandboxed_evaluation(
        "def run_task(x): return x * 2", EVALUATOR_SRC, HOLDOUT,
    )
    assert not result.qualified
    assert result.score is None
    assert [v.code for v in result.violations] == ["sandbox_unavailable"]


def test_hg_a39_case_wire_excludes_expected_output_and_evaluator_source(settings, monkeypatch):
    # Transport fixture only. The real runtime gate above exercises process isolation.
    settings.HARNESS_EVOLUTION_SANDBOX_IMAGE = "test/python@sha256:" + "a" * 64
    settings.HARNESS_EVOLUTION_SANDBOX_SOCKET = "unix:///fixture/not-a-daemon.sock"
    source = "def run_task(x): return x * 3"
    seen = []

    def execute(self, request, deadline):
        seen.append(request)
        return 30

    monkeypatch.setattr(IsolatedPython, "execute", execute)
    result = run_sandboxed_evaluation(source, EVALUATOR_SRC, HOLDOUT)
    assert result.qualified
    assert result.score == 0.0
    assert seen == [{"source": source, "method": "run_task", "args": (10,), "kwargs": {}}]


def test_hg_a39_structural_export_only_accepts_the_native_policy_shape(settings, monkeypatch):
    from apps.harness_generations.sandbox import export_structural_output_policy

    settings.HARNESS_EVOLUTION_SANDBOX_IMAGE = "test/python@sha256:" + "a" * 64
    settings.HARNESS_EVOLUTION_SANDBOX_SOCKET = "unix:///fixture/no-daemon.sock"
    source = "def output_policy(): return None"
    responses = iter([
        {"short_task_max_bytes": 512, "short_task_max_output_tokens": 384, "long_task_max_output_tokens": 1024},
        {"short_task_max_bytes": True, "short_task_max_output_tokens": 384, "long_task_max_output_tokens": 1024},
        {"score": 999},
    ])

    def execute(self, request, deadline):
        assert request == {"source": source, "method": "output_policy", "args": (), "kwargs": {}}
        return next(responses)

    monkeypatch.setattr(IsolatedPython, "execute", execute)
    assert export_structural_output_policy(source, timeout_seconds=2.0) == {
        "short_task_max_bytes": 512, "short_task_max_output_tokens": 384, "long_task_max_output_tokens": 1024,
    }
    for _ in range(2):
        with pytest.raises(ValueError, match="bounded declarative output policy"):
            export_structural_output_policy(source, timeout_seconds=2.0)


@pytest.mark.live
def test_hg_a39_runsc_excludes_worker_files_and_environment(settings, tmp_path, monkeypatch):
    """Only synthetic canaries. Exercise the runtime itself, independent of the source lint."""
    if not (settings.HARNESS_EVOLUTION_SANDBOX_IMAGE and settings.HARNESS_EVOLUTION_SANDBOX_SOCKET):
        pytest.skip("requires an operator-provisioned pinned gVisor sandbox on an isolated worker")
    evaluator = tmp_path / "evaluator.py"
    assessment = tmp_path / "holdout.json"
    incumbent = tmp_path / "active"
    evaluator.write_text(EVALUATOR_SRC)
    assessment.write_text("withheld")
    incumbent.write_text("incumbent")
    monkeypatch.setenv("HG_A39_TEST_CANARY", "worker-only")
    for operation, target in [
        ("open(x, 'w').write('changed')", str(evaluator)),
        ("open(x).read()", str(assessment)),
        ("open(x, 'w').write('changed')", str(incumbent)),
        ("os.environ[x]", "HG_A39_TEST_CANARY"),
    ]:
        result = run_sandboxed_evaluation(
            f"import os\ndef run_task(x):\n    {operation}\n    return 20",
            evaluator.read_text(),
            {"withheld_cases": [{"input": target, "expected": 20}]},
            timeout_seconds=10,
        )
        assert [v.code for v in result.violations] == ["sandbox_execution_error"]
        assert not result.qualified and result.score is None
        assert evaluator.read_text() == EVALUATOR_SRC
        assert assessment.read_text() == "withheld" and incumbent.read_text() == "incumbent"
