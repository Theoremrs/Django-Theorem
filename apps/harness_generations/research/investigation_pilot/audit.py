"""Post-run paired recount and first-position diagnostic. No model requests."""

import json
from collections import Counter
from pathlib import Path

from .cases import CASES
from .control import schedule
from .experiment import run_case
from .scoring import assess, failures, score


def positions(row):
    """Recover index choices from the exact, case-seeded action permutations."""
    moves = iter(row["actions"])
    indices = []

    def replay(view, labels, depth):
        choice = next(moves)["action"]
        if labels.count(choice) != 1:
            raise ValueError("ambiguous action replay")
        indices.append(labels.index(choice))
        return indices[-1]

    run_case(row["case"], replay)
    return indices


def primary_totals(rows):
    if len(rows) != len(schedule()):
        raise ValueError("incomplete control")
    totals = Counter()
    for row, (case, assisted) in zip(rows, schedule(), strict=True):
        arm = "advice" if assisted else "alone"
        if row["case"] != case or row["arm"] != arm:
            raise ValueError("unmatched control")
        totals[arm] += score(case, row["witness"])
    return totals


def audit():
    original = json.loads(Path(__file__).with_name("RECEIPTS.json").read_text())
    observations = original["runpod"]["cases"]
    if sorted(row["case"] for row in observations) != sorted(CASES):
        raise ValueError("incomplete or repeated cases")
    counts, baseline, locations = Counter(), Counter(), Counter()
    probes = exposed = 0
    for row in observations:
        k = row["case"]
        counts[assess(row)] += 1
        locations.update(positions(row))
        first = run_case(k, lambda *_: 0)
        baseline[assess(first)] += 1
        inputs = [
            int(item["action"].removeprefix("probe check(")[:-1])
            for item in row["actions"]
            if item["action"].startswith("probe check(")
        ]
        probes += len(inputs)
        exposed += bool(set(inputs).intersection(failures(k)))
    return {
        "primary": primary_totals(original["openrouter"]["arms"]),
        "huginn": counts,
        "first_policy": baseline,
        "actions": sum(locations.values()),
        "first": locations[0],
        "probes": probes,
        "exposed": exposed,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
