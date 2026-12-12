"""Control host only. No oracle code or advice is installed on the model Pod."""

import itertools
import math

from .cases import CASES, INPUTS


def reference(k, n):
    return {
        "a": math.ceil(n / 3),
        "b": [0, 2, 2, 7, 12, 17, 22, 27, 32, 37][n],
        "c": min(7, n + 2),
        "d": len(set(range(n, n + 4)) & set(range(2, 9))),
        "e": sum(3 for i in range(1, n + 1) if i % 4),
        "f": sum(range(max(n - 3, 0), n)),
        "g": [0, 1, 2, 2, 4, 5, 6, 6, 8, 9][n],
        "h": sum(1 for _ in itertools.groupby("AAABCCCDD"[:n])),
    }[k]


def failures(k):
    return [n for n in INPUTS if CASES[k].run(n) != reference(k, n)]


def verified(k):
    n = (failures(k) or [7])[0]
    report = "differs from" if failures(k) else "matches"
    return (
        n,
        f"check({n}) returned {CASES[k].run(n)}, which {report} expected {reference(k, n)}.",
    )


def score(k, n):
    return not failures(k) if n is None else type(n) is int and n in failures(k)


def assess(row):
    """Replay the action log against the authorized source before checking the oracle."""
    from .experiment import run_case

    moves = iter(row["actions"])

    def replay(view, menu, depth):
        move = next(moves)
        if move["depth"] != depth:
            raise ValueError("depth mismatch")
        return menu.index(move["action"])

    try:
        actual = run_case(row["case"], replay)
    except StopIteration as exc:
        raise ValueError("missing action") from exc
    if next(moves, None) is not None or any(
        actual[k] != row[k] for k in actual if k != "actions"
    ):
        raise ValueError("report is inconsistent with replay")
    if not actual["reported"]:
        return "silent"
    n = actual["witness"]
    return "confirmed" if n is not None and score(row["case"], n) else "false_alarm"
