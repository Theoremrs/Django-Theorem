"""HG-A38 — Pinned OpenEvolve (0.4.1) structural adapter, no-op/replace/remove mutations,
checkpoint/restart, and strictly env-gated live OpenEvolve execution.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from importlib import import_module
from pathlib import Path

import pytest

from apps.harness_generations.contract import OPENEVOLVE_PIN
from apps.harness_generations.openevolve_adapter import (
    LiveOptimizerUnavailableError,
    OpenEvolveCheckpoint,
    StructuralMutationOp,
    run_live_openevolve,
    run_sandbox_mutation_trial,
    verify_immutable_regions_preserved,
    verify_installed_openevolve_pin,
)

BASE_COMPONENT_SOURCE = """
def immutable_guard(items):
    return [x for x in items if x is not None]

def select_context(items):
    items = immutable_guard(items)
    # EVOLVE-BLOCK-START
    # Deliberately inefficient duplicate pass over items
    out = []
    for x in items:
        if x not in out:
            out.append(x)
    return out
    # EVOLVE-BLOCK-END
""".strip()

PROTECTED_EVALUATOR = """
def evaluate(cand_mod, holdout):
    data = ["a", "b", "a", "c", None, "b"]
    res = cand_mod.select_context(data)
    if res is None:
        return {"score": 0.0, "metrics": {"valid": False}}
    correct = list(res) == ["a", "b", "c"]
    return {"score": 1.0 if correct else 0.0, "metrics": {"valid": correct, "len": len(res)}}
""".strip()


def test_hg_a38_structural_adapter_noop_replace_remove_and_checkpoint_restart(tmp_path: Path):
    if not all(os.environ.get(f"HARNESS_EVOLUTION_SANDBOX_{key}") for key in ("IMAGE", "SOCKET")):
        pytest.skip("requires a provisioned gVisor sandbox")
    ckpt_path = tmp_path / "openevolve_checkpoint.json"
    mutations = [
        (StructuralMutationOp.NO_OP, ""),
        (StructuralMutationOp.REPLACE, "    return list(dict.fromkeys(items))"),
        (StructuralMutationOp.REMOVE, ""),
    ]

    candidates, ckpt = run_sandbox_mutation_trial(
        experiment_id="exp-a38-adapter",
        base_source=BASE_COMPONENT_SOURCE,
        evaluator_source=PROTECTED_EVALUATOR,
        holdout_payload={"secret_eval": True},
        mutations=mutations,
        checkpoint_path=ckpt_path,
    )

    assert len(candidates) == 3
    assert all(verify_immutable_regions_preserved(BASE_COMPONENT_SOURCE, c.source) for c in candidates)
    # no-op and replace produce valid outputs; remove produces None -> score 0.0
    assert candidates[0].evaluation is not None and candidates[0].evaluation.score == 1.0
    assert candidates[1].evaluation is not None and candidates[1].evaluation.score == 1.0
    assert candidates[2].evaluation is not None and candidates[2].evaluation.score == 0.0
    assert ckpt.optimizer_pin == OPENEVOLVE_PIN
    assert all(entry["auto_activated"] is False for entry in ckpt.candidates)

    # Restart from checkpoint appends next generation without losing prior population archive!
    reloaded = OpenEvolveCheckpoint.load(ckpt_path)
    assert reloaded.generation == 1
    assert len(reloaded.candidates) == 3

    _, ckpt2 = run_sandbox_mutation_trial(
        experiment_id="exp-a38-adapter",
        base_source=BASE_COMPONENT_SOURCE,
        evaluator_source=PROTECTED_EVALUATOR,
        holdout_payload={"secret_eval": True},
        mutations=[(StructuralMutationOp.NO_OP, "")],
        checkpoint_path=ckpt_path,
    )
    assert ckpt2.generation == 2
    assert len(ckpt2.candidates) == 4


def test_hg_a38_live_openevolve_gate():
    """Live optimizer gate — NEVER substitutes a fixture generator for actual openevolve==0.4.1."""
    if os.environ.get("THEOREM_RUN_LIVE_OPENEVOLVE") != "1":
        pytest.skip(
            "Live OpenEvolve (openevolve==0.4.1) gate requires THEOREM_RUN_LIVE_OPENEVOLVE=1, "
            "pinned openevolve==0.4.1 installed, and authorized proposer LLM credentials."
        )
    try:
        version = verify_installed_openevolve_pin()
    except LiveOptimizerUnavailableError as exc:
        pytest.fail(str(exc))
    assert version == "0.4.1"
    module, attr = os.environ["THEOREM_OPENEVOLVE_COST_READER"].split(":", 1)
    read_provider_cost = getattr(import_module(module), attr)
    output = Path(os.environ["THEOREM_OPENEVOLVE_OUTPUT_DIR"])
    args = {
        "initial_program_path": Path(os.environ["THEOREM_OPENEVOLVE_PROGRAM_PATH"]),
        "evaluator_path": Path(os.environ["THEOREM_OPENEVOLVE_EVALUATOR_PATH"]),
        "config_path": Path(os.environ["THEOREM_OPENEVOLVE_CONFIG_PATH"]),
        "search_payload": json.loads(Path(os.environ["THEOREM_OPENEVOLVE_SEARCH_JSON"]).read_text()),
        "output_dir": output,
        "read_provider_cost": read_provider_cost,
        "iterations": int(os.environ["THEOREM_OPENEVOLVE_ITERATIONS"]),
    }
    first = asyncio.run(run_live_openevolve(**args))
    checkpoints = sorted(
        (path for path in (output / "checkpoints").glob("checkpoint_*") if path.is_dir()),
        key=lambda p: int(p.name.removeprefix("checkpoint_")),
    )
    assert checkpoints, "the live run must save a real upstream checkpoint"
    res = asyncio.run(run_live_openevolve(**args, checkpoint_path=checkpoints[-1]))
    assert res["optimizer_pin"] == OPENEVOLVE_PIN
    assert {alt["id"] for alt in res["alternatives"]} == {"no_op", "remove"}
    assert any(
        program["source_digest"] != trial["initial_source_digest"] and program["parent_id"]
        for trial in (first, res) for program in trial["population"]
    ), "no accepted optimizer proposal"
    assert math.isfinite(res["external_cost_units"]) and res["external_cost_units"] >= 0
    assert res["auto_activated"] is False


def test_protected_search_bridge_does_not_run_immutable_mutations(tmp_path):
    from apps.harness_generations.openevolve_adapter import score_search_candidate

    candidate = tmp_path / "candidate.py"
    candidate.write_text(BASE_COMPONENT_SOURCE.replace("x is not None", "True"))
    assert score_search_candidate(
        candidate, BASE_COMPONENT_SOURCE, PROTECTED_EVALUATOR, {}, timeout_seconds=1,
    ) == {"combined_score": 0.0, "accepted": 0.0}


def test_controller_export_excludes_missing_or_refused_scores(monkeypatch, tmp_path):
    """Wire-level filter test only. The worker qualification runs the actual controller."""
    from types import SimpleNamespace

    from apps.harness_generations.openevolve_process import main

    library = pytest.importorskip("openevolve")
    winner = SimpleNamespace(
        id="child", parent_id="seed", iteration_found=2, metadata={"island": 1},
        metrics={"accepted": 1.0}, code="proposal",
    )
    programs = {
        "child": winner,
        "denied": SimpleNamespace(metrics={"accepted": 0.0}),
        "unknown": SimpleNamespace(metrics={}),
    }

    async def resume(iterations, checkpoint_path):
        assert iterations == 2
        assert checkpoint_path == "checkpoint_1"
        return winner

    monkeypatch.setattr(library.config, "load_config", lambda path: {})
    monkeypatch.setattr(library, "OpenEvolve", lambda **kwargs: SimpleNamespace(
        database=SimpleNamespace(programs=programs), run=resume,
    ))
    destination = tmp_path / "eligible.json"
    asyncio.run(main("seed", "bridge", "config", "output", "2", "checkpoint_1", destination))
    assert json.loads(destination.read_bytes()) == {
        "population": [{
            "id": "child", "parent_id": "seed", "iteration": 2, "island": 1,
            "source": "proposal", "search_metrics": {"accepted": 1.0},
        }],
        "best": "child",
    }
