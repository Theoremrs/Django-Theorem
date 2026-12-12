"""Synthetic, private GPU evaluation. The oracle never enters this module."""

import json
import random
import time

from ..huginn_worker import _load
from ..investigation import Check, Investigator, Source, action_selector
from .cases import CASES, INPUTS


def run_case(k, select):
    case = CASES[k]
    trace, tried = [], {}

    def probe(n):
        def compute(text):
            if text != case.source:
                raise ValueError("source mismatch")
            tried[n] = case.run(n)
            return f"check({n}) returned {tried[n]}"

        return Check(f"probe check({n})", compute)

    inputs = random.Random("inputs-" + k).sample(INPUTS, len(INPUTS))

    def choose(view, labels, depth):
        # Position effects are possible with a base model. Permute the menu,
        # including the wait option, without changing which calls are available.
        order = random.Random(f"actions-{k}-{len(trace)}").sample(
            range(len(labels)), len(labels)
        )
        start = time.monotonic()
        index = order[select(view, [labels[i] for i in order], depth)]
        trace.append(
            {
                "depth": depth,
                "action": labels[index],
                "ms": round((time.monotonic() - start) * 1000),
            }
        )
        return index

    digest = Source("src", case.source).digest
    worker = Investigator(choose, {digest: tuple(map(probe, inputs))})
    task = (
        case.contract
        + " Find a counterexample for check(n) on 0..9. Share only a result violating the contract."
    )
    evidence = []
    deadline = time.monotonic() + 120
    for step, depth in enumerate([4, 8, 16], 1):
        data = [
            case.source,
            f"Smoke check(1) returned {case.run(1)}",
            f"Smoke check(9) returned {case.run(9)}",
        ]
        evidence.append(
            {
                "reference": f"tool-result:{step}",
                "field": "test",
                "text": data[step - 1],
            }
        )
        obs = {
            "tenant_id": "synthetic",
            "run_id": k,
            "fence_epoch": 1,
            "state_revision": 1,
            "event_seq": step,
            "evidence_refs": [e["reference"] for e in evidence],
        }
        result = worker.investigate(
            obs,
            {"task": task, "recent": evidence},
            depth,
            4,
            lambda: time.monotonic() >= deadline,
        )
        if time.monotonic() >= deadline:
            raise TimeoutError
        if result:
            n = next(
                (n for n in tried if result.operation == f"probe check({n})"), None
            )
            return {
                "case": k,
                "actions": trace,
                "reported": True,
                "source": result.source.digest,
                "witness": n,
                "value": tried.get(n),
                "fact": result.fact,
            }
    return {"case": k, "actions": trace, "reported": False, "witness": None}


if __name__ == "__main__":
    import torch

    torch.manual_seed(7103)
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expected an isolated GPU")
    generate = _load()
    selector = action_selector(*generate.args)
    for name in random.Random(410929).sample(sorted(CASES), 8):
        result = run_case(name, selector)
        result["peak_bytes"] = torch.cuda.max_memory_allocated()
        print("CASE", json.dumps(result), flush=True)
