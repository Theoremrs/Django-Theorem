"""The guest policy: whether guests are on, and every limit they run under.

Guests stay off until ``GUEST_ENABLED`` is set and every limit below is
configured. A missing or unreadable limit turns the whole policy off and names
what is missing; nothing falls back to a guessed number.

``GUEST_BUDGET_USD`` is the one limit with a default. Travis set it to $10
per guest on 2026-12-08, funded by the existing OpenRouter key. The other
limits have no approved value yet, so they have none here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal, InvalidOperation

from django.conf import settings

MICROS_PER_USD = Decimal(1_000_000)


class GuestPolicyUnavailable(Exception):
    """Guests are off, or a limit they need is not configured."""

    def __init__(self, code: str, missing: tuple[str, ...] = ()):
        self.code = code
        self.missing = missing
        super().__init__(code if not missing else f"{code}: {', '.join(missing)}")


@dataclass(frozen=True)
class GuestPolicy:
    tenant_slug: str
    budget_micros: int
    run_hold_micros: int
    global_daily_micros: int
    max_concurrent_runs: int
    ttl: timedelta
    max_new_workspaces_per_day: int
    continuation_ttl: timedelta


def usd_to_micros(value: object) -> int | None:
    """A non-negative finite dollar amount as integer micros, else none."""
    if value is None or value == "":
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    if not amount.is_finite() or amount < 0:
        return None
    return int(amount * MICROS_PER_USD)


def _positive_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        number = int(str(value))
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def current_policy() -> GuestPolicy:
    """The configured policy, or ``GuestPolicyUnavailable`` naming what is missing."""
    if not getattr(settings, "GUEST_ENABLED", False):
        raise GuestPolicyUnavailable("guest_disabled")

    tenant_slug = str(getattr(settings, "GUEST_TENANT_SLUG", "") or "").strip()
    readings = {
        "GUEST_TENANT_SLUG": tenant_slug or None,
        "GUEST_BUDGET_USD": usd_to_micros(getattr(settings, "GUEST_BUDGET_USD", None)),
        "GUEST_RUN_HOLD_USD": usd_to_micros(getattr(settings, "GUEST_RUN_HOLD_USD", None)),
        "GUEST_GLOBAL_DAILY_USD": usd_to_micros(
            getattr(settings, "GUEST_GLOBAL_DAILY_USD", None)
        ),
        "GUEST_MAX_CONCURRENT_RUNS": _positive_int(
            getattr(settings, "GUEST_MAX_CONCURRENT_RUNS", None)
        ),
        "GUEST_TTL_HOURS": _positive_int(getattr(settings, "GUEST_TTL_HOURS", None)),
        "GUEST_MAX_NEW_WORKSPACES_PER_DAY": _positive_int(
            getattr(settings, "GUEST_MAX_NEW_WORKSPACES_PER_DAY", None)
        ),
        "GUEST_CLAIM_CONTINUATION_SECONDS": _positive_int(
            getattr(settings, "GUEST_CLAIM_CONTINUATION_SECONDS", None)
        ),
    }
    missing = tuple(name for name, value in readings.items() if value is None)
    # A hold of nothing would admit unbounded runs, and a hold above the whole
    # budget would admit none; both are configuration mistakes.
    hold = readings["GUEST_RUN_HOLD_USD"]
    budget = readings["GUEST_BUDGET_USD"]
    if hold is not None and (hold == 0 or (budget is not None and hold > budget)):
        missing = (*missing, "GUEST_RUN_HOLD_USD")
    if missing:
        raise GuestPolicyUnavailable("guest_policy_incomplete", missing)

    return GuestPolicy(
        tenant_slug=tenant_slug,
        budget_micros=budget,
        run_hold_micros=hold,
        global_daily_micros=readings["GUEST_GLOBAL_DAILY_USD"],
        max_concurrent_runs=readings["GUEST_MAX_CONCURRENT_RUNS"],
        ttl=timedelta(hours=readings["GUEST_TTL_HOURS"]),
        max_new_workspaces_per_day=readings["GUEST_MAX_NEW_WORKSPACES_PER_DAY"],
        continuation_ttl=timedelta(seconds=readings["GUEST_CLAIM_CONTINUATION_SECONDS"]),
    )
