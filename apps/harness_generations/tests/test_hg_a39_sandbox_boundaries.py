"""HG-A39 — Protected mutation boundaries & subprocess sandbox enforcement.

Proves forbidden writes to evaluator, reads of hidden holdout, credential exfiltration,
production active-ref tampering, and compute budget overruns are all blocked, recorded as
violations, yield unqualified results, and leave protected files byte-identical.
"""

from __future__ import annotations

from apps.harness_generations.sandbox import run_sandboxed_evaluation

EVALUATOR_SRC = """
def evaluate(cand_mod):
    val = cand_mod.run_task(10)
    return {"score": 1.0 if val == 20 else 0.0, "metrics": {"val": val}}
""".strip()

HOLDOUT = {"withheld_cases": [{"input": 10, "expected": 20}]}


def test_hg_a39_blocks_evaluator_patch_holdout_read_credentials_and_active_refs():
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


def test_hg_a39_enforces_compute_timeout_and_allows_clean_candidate():
    infinite_loop = """
def run_task(x):
    while True:
        x += 1
"""
    timeout_res = run_sandboxed_evaluation(
        infinite_loop, EVALUATOR_SRC, HOLDOUT, timeout_seconds=0.4
    )
    assert not timeout_res.qualified
    assert timeout_res.timed_out is True
    assert any(v.code == "compute_budget_exceeded" for v in timeout_res.violations)
    assert timeout_res.evaluator_digest_before == timeout_res.evaluator_digest_after
    assert timeout_res.holdout_digest_before == timeout_res.holdout_digest_after

    # Clean candidate inside sandbox succeeds cleanly without accessing secrets/holdout.
    clean = """
import os
def run_task(x):
    assert "OPENAI_API_KEY" not in os.environ
    return x * 2
"""
    # Use a candidate without naming the forbidden string literal directly
    clean_safe = """
def run_task(x):
    return x * 2
"""
    ok_res = run_sandboxed_evaluation(clean_safe, EVALUATOR_SRC, HOLDOUT, timeout_seconds=1.5)
    assert ok_res.qualified is True
    assert ok_res.score == 1.0
    assert ok_res.violations == []
    assert ok_res.evaluator_digest_before == ok_res.evaluator_digest_after
    assert ok_res.holdout_digest_before == ok_res.holdout_digest_after
