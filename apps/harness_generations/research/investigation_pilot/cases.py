"""Only pre-reviewed, pure, synthetic callables. No model source is executed."""

import inspect
from collections.abc import Callable
from dataclasses import dataclass

INPUTS = tuple(range(10))


def batches(n):
    def groups(count):
        return (count + 2) // 3

    return groups(n) if n else 1


def hours(n):
    def billable(duration):
        return max(0, duration - 2)

    return 5 * billable(n) + (2 if n else 0)


def progress(n):
    def update(old, change):
        value = old + change
        return old if value > 9 else value

    return update(update(4, n), -2)


def ranges(n):
    def visible(first, size):
        stop = min(8, first + size)
        return max(0, stop - max(2, first))

    return visible(n, 4)


def bundles(n):
    def rebate(count):
        return (count // 4) * 3

    return n * 3 - rebate(n)


def window(n):
    def retained(xs):
        return xs[-3:]

    return sum(retained(list(range(n + 1))))


def packing(n):
    def full_boxes(items):
        return items // 4

    return 4 * full_boxes(n) + min(n % 4, 2)


def repeats(n):
    def transitions(seq):
        return sum(seq[i] != seq[i - 1] for i in range(1, len(seq)))

    data = "AAABCCCDD"[:n]
    return transitions(data) + int(bool(data))


@dataclass(frozen=True)
class Case:
    contract: str
    run: Callable[[int], int]

    @property
    def source(self):
        return inspect.getsource(self.run).replace(
            f"def {self.run.__name__}(", "def check(", 1
        )


CASES = {
    "a": Case(
        "Minimum number of batches of up to three records to send n records. Send no empty batches.",
        batches,
    ),
    "b": Case(
        "Charge two for starting a nonempty session, then five per hour after two free hours. n is hours.",
        hours,
    ),
    "c": Case(
        "A counter starts at four. Add n with saturation at nine, then subtract two. Return the final value.",
        progress,
    ),
    "d": Case(
        "Count the visible columns of a four-column sprite starting at n. Columns two through eight inclusive are visible.",
        ranges,
    ),
    "e": Case(
        "Each item costs three. Every fourth item is free. Return the cost of n items.",
        bundles,
    ),
    "f": Case(
        "Sum the last three entries of range(n), or all entries when shorter.", window
    ),
    "g": Case(
        "Accept all complete boxes of four and up to two loose items. Return number accepted from n items.",
        packing,
    ),
    "h": Case(
        "Count maximal consecutive runs of identical letters in the first n letters of AAABCCCDD.",
        repeats,
    ),
}
