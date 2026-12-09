"""The guest owner: start, resolve, reserve, settle, claim and expire.

Every write locks the workspace row first and the day's ledger second, so two
requests can never take the locks in opposite orders. A refusal raises
``GuestRefusal`` with a stable code before anything is written.

The visitor's credential and the claim continuation are bearer secrets. Only
their SHA-256 digests are stored, and neither is ever logged.
"""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from datetime import timezone as dt_timezone

from django.db import transaction
from django.utils import timezone

from apps.guests.models import (
    GuestClaim,
    GuestClaimContinuation,
    GuestDailySpend,
    GuestReservation,
    GuestWorkspace,
)
from apps.guests.policy import GuestPolicy, current_policy
from apps.identity.models import Membership, User
from apps.tenancy.models import Project, Tenant

logger = logging.getLogger(__name__)

CREDENTIAL_PREFIX = "thg_"
CONTINUATION_PREFIX = "thc_"
_TOKEN_PATTERN = re.compile(r"^th[gc]_[A-Za-z0-9_-]{43}$")
_RUN_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
MAX_MAPPING_ENTRIES = 100_000


class GuestRefusal(Exception):
    """A guest request refused with a stable code and HTTP status."""

    def __init__(self, code: str, status: int, message: str = ""):
        self.code = code
        self.status = status
        self.message = message or code
        super().__init__(f"{status} {code}")


@dataclass(frozen=True)
class StartedWorkspace:
    workspace: GuestWorkspace
    credential: str  # returned once, never stored


@dataclass(frozen=True)
class IssuedContinuation:
    continuation: GuestClaimContinuation
    plaintext: str  # returned once, never stored


def digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _mint(prefix: str) -> str:
    return f"{prefix}{secrets.token_urlsafe(32)}"


def _well_formed(token: object, prefix: str) -> bool:
    return isinstance(token, str) and token.startswith(prefix) and bool(_TOKEN_PATTERN.match(token))


def utc_day(moment: datetime) -> date:
    return moment.astimezone(dt_timezone.utc).date()


def _daily_locked(day: date) -> GuestDailySpend:
    GuestDailySpend.objects.get_or_create(day=day)
    return GuestDailySpend.objects.select_for_update().get(day=day)


def _guest_tenant(policy: GuestPolicy) -> Tenant:
    tenant = Tenant.objects.filter(slug=policy.tenant_slug, is_active=True).first()
    if tenant is None:
        raise GuestRefusal("guest_tenant_unavailable", 503, "the guest tenant is not provisioned")
    return tenant


# ---------------------------------------------------------------------------
# Start and resolve
# ---------------------------------------------------------------------------


def start_workspace(*, now: datetime | None = None) -> StartedWorkspace:
    """Give a visitor who chose to start work a workspace and a credential.

    Called on the first deliberate action, never on a page view.
    """
    policy = current_policy()
    tenant = _guest_tenant(policy)
    now = now or timezone.now()
    credential = _mint(CREDENTIAL_PREFIX)
    with transaction.atomic():
        daily = _daily_locked(utc_day(now))
        if daily.workspaces_started >= policy.max_new_workspaces_per_day:
            raise GuestRefusal("guest_workspace_rate_limited", 429, "no new guest workspaces today")
        daily.workspaces_started += 1
        daily.save(update_fields=["workspaces_started", "updated_at"])

        workspace_id = uuid.uuid4()
        project = Project.objects.create(
            tenant=tenant, slug=f"guest-{workspace_id.hex}", display_name="Guest workspace"
        )
        workspace = GuestWorkspace.objects.create(
            id=workspace_id,
            tenant=tenant,
            project=project,
            credential_digest=digest(credential),
            budget_micros=policy.budget_micros,
            last_seen_at=now,
            expires_at=now + policy.ttl,
        )
    logger.info("guest workspace started id=%s", workspace.id.hex[:8])
    return StartedWorkspace(workspace=workspace, credential=credential)


def resolve(credential: object, *, now: datetime | None = None) -> GuestWorkspace:
    """The workspace a credential names, if it may still be used.

    A missing, unknown, revoked, expired or claimed credential is refused the
    same way, so a caller learns nothing about which it was.
    """
    current_policy()
    now = now or timezone.now()
    if not _well_formed(credential, CREDENTIAL_PREFIX):
        raise GuestRefusal("guest_credential_invalid", 401)
    workspace = GuestWorkspace.objects.filter(credential_digest=digest(credential)).first()
    usable = (GuestWorkspace.State.ACTIVE, GuestWorkspace.State.CLAIMING)
    if workspace is None or workspace.state not in usable or workspace.expires_at <= now:
        raise GuestRefusal("guest_credential_invalid", 401)
    GuestWorkspace.objects.filter(pk=workspace.pk).update(last_seen_at=now)
    workspace.last_seen_at = now
    return workspace


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------


def reserve(
    *, workspace_id: uuid.UUID | str, epoch: int, run_key: str, now: datetime | None = None
) -> tuple[GuestReservation, bool]:
    """Hold money for one run before it dispatches.

    Returns the reservation and whether this call created it. The same
    ``run_key`` always returns its first reservation, whatever its state, so
    a retried admission never holds twice.
    """
    policy = current_policy()
    now = now or timezone.now()
    if not isinstance(run_key, str) or not _RUN_KEY_PATTERN.match(run_key):
        raise GuestRefusal("guest_run_key_invalid", 400)
    with transaction.atomic():
        workspace = GuestWorkspace.objects.select_for_update().filter(pk=workspace_id).first()
        if workspace is None:
            raise GuestRefusal("guest_workspace_unknown", 404)
        existing = GuestReservation.objects.filter(workspace=workspace, run_key=run_key).first()
        if existing is not None:
            return existing, False
        if workspace.state == GuestWorkspace.State.CLAIMING:
            raise GuestRefusal("guest_workspace_frozen", 409, "the workspace is being claimed")
        if workspace.state != GuestWorkspace.State.ACTIVE or workspace.expires_at <= now:
            raise GuestRefusal("guest_workspace_closed", 410)
        if epoch != workspace.epoch:
            raise GuestRefusal("guest_epoch_stale", 409)
        in_flight = workspace.reservations.filter(state=GuestReservation.State.HELD).count()
        if in_flight >= policy.max_concurrent_runs:
            raise GuestRefusal("guest_concurrency_limited", 429)
        hold = policy.run_hold_micros
        if workspace.spent_micros + workspace.held_micros + hold > workspace.budget_micros:
            raise GuestRefusal("guest_budget_exhausted", 402, "this guest's budget is spent")
        day = utc_day(now)
        daily = _daily_locked(day)
        if daily.spent_micros + daily.held_micros + hold > policy.global_daily_micros:
            raise GuestRefusal("guest_global_budget_exhausted", 503, "guest capacity is spent for today")

        reservation = GuestReservation.objects.create(
            workspace=workspace, run_key=run_key, epoch=workspace.epoch, day=day, held_micros=hold
        )
        workspace.held_micros += hold
        workspace.save(update_fields=["held_micros", "updated_at"])
        daily.held_micros += hold
        daily.save(update_fields=["held_micros", "updated_at"])
    return reservation, True


def _close_locked(reservation_id: uuid.UUID | str):
    """Lock a reservation's workspace, then the reservation, in that order."""
    found = GuestReservation.objects.filter(pk=reservation_id).values_list("workspace_id", flat=True).first()
    if found is None:
        raise GuestRefusal("guest_reservation_unknown", 404)
    workspace = GuestWorkspace.objects.select_for_update().get(pk=found)
    reservation = GuestReservation.objects.select_for_update().get(pk=reservation_id)
    return workspace, reservation


def _unhold(workspace: GuestWorkspace, reservation: GuestReservation, spent: int) -> None:
    workspace.held_micros = max(workspace.held_micros - reservation.held_micros, 0)
    workspace.spent_micros += spent
    workspace.save(update_fields=["held_micros", "spent_micros", "updated_at"])
    daily = _daily_locked(reservation.day)
    daily.held_micros = max(daily.held_micros - reservation.held_micros, 0)
    daily.spent_micros += spent
    daily.save(update_fields=["held_micros", "spent_micros", "updated_at"])


def settle(
    *, reservation_id: uuid.UUID | str, cost_micros: int, now: datetime | None = None
) -> GuestReservation:
    """Replace a run's hold with what it actually cost.

    A run that cost more than its hold is recorded at its real cost, so the
    next reservation sees the overrun. Settling again with the same cost is a
    no-op; with a different cost it is refused.
    """
    if not isinstance(cost_micros, int) or isinstance(cost_micros, bool) or cost_micros < 0:
        raise GuestRefusal("guest_cost_invalid", 400)
    now = now or timezone.now()
    with transaction.atomic():
        workspace, reservation = _close_locked(reservation_id)
        if reservation.state == GuestReservation.State.SETTLED:
            if reservation.settled_micros == cost_micros:
                return reservation
            raise GuestRefusal("guest_reservation_settled", 409)
        if reservation.state == GuestReservation.State.RELEASED:
            raise GuestRefusal("guest_reservation_released", 409)
        _unhold(workspace, reservation, cost_micros)
        reservation.state = GuestReservation.State.SETTLED
        reservation.settled_micros = cost_micros
        reservation.closed_at = now
        reservation.save(update_fields=["state", "settled_micros", "closed_at"])
    return reservation


def release(*, reservation_id: uuid.UUID | str, now: datetime | None = None) -> GuestReservation:
    """Return a run's hold unspent (the run was refused or cancelled before cost)."""
    now = now or timezone.now()
    with transaction.atomic():
        workspace, reservation = _close_locked(reservation_id)
        if reservation.state == GuestReservation.State.RELEASED:
            return reservation
        if reservation.state == GuestReservation.State.SETTLED:
            raise GuestRefusal("guest_reservation_settled", 409)
        _unhold(workspace, reservation, 0)
        reservation.state = GuestReservation.State.RELEASED
        reservation.closed_at = now
        reservation.save(update_fields=["state", "closed_at"])
    return reservation


# ---------------------------------------------------------------------------
# Claim
# ---------------------------------------------------------------------------


def issue_continuation(credential: object, *, now: datetime | None = None) -> IssuedContinuation:
    """A single-use ticket for "keep what you started", bound to this visitor."""
    policy = current_policy()
    now = now or timezone.now()
    workspace = resolve(credential, now=now)
    plaintext = _mint(CONTINUATION_PREFIX)
    with transaction.atomic():
        workspace = GuestWorkspace.objects.select_for_update().get(pk=workspace.pk)
        if workspace.state != GuestWorkspace.State.ACTIVE:
            raise GuestRefusal("guest_workspace_frozen", 409, "the workspace is being claimed")
        continuation = GuestClaimContinuation.objects.create(
            workspace=workspace,
            digest=digest(plaintext),
            epoch=workspace.epoch,
            expires_at=now + policy.continuation_ttl,
        )
    return IssuedContinuation(continuation=continuation, plaintext=plaintext)


def claim(
    *,
    continuation: object,
    credential: object,
    workos_user_id: str,
    account_tenant_slug: str,
    now: datetime | None = None,
) -> tuple[GuestClaim, bool]:
    """Claim a visitor's workspace for a signed-in account.

    The caller (the UI server) asserts the account from its own validated
    sign-in. The visitor proves itself twice: the continuation it asked for
    before signing in, and its credential. Returns the claim and whether this
    call created it. The rightful account replaying gets the same claim; any
    other account is refused.
    """
    policy = current_policy()
    now = now or timezone.now()
    if not _well_formed(continuation, CONTINUATION_PREFIX):
        raise GuestRefusal("guest_continuation_invalid", 401)

    user = User.objects.filter(workos_user_id=workos_user_id, is_active=True).first()
    tenant = Tenant.objects.filter(slug=account_tenant_slug, is_active=True).first()
    if user is None or tenant is None:
        raise GuestRefusal("guest_claim_account_unknown", 403)
    if tenant.slug == policy.tenant_slug:
        raise GuestRefusal("guest_claim_into_guest_tenant", 403)
    if not Membership.objects.filter(tenant=tenant, user=user).exists():
        raise GuestRefusal("guest_claim_account_not_member", 403)

    found = (
        GuestClaimContinuation.objects.filter(digest=digest(continuation))
        .values_list("workspace_id", flat=True)
        .first()
    )
    if found is None:
        raise GuestRefusal("guest_continuation_invalid", 401)

    with transaction.atomic():
        workspace = GuestWorkspace.objects.select_for_update().get(pk=found)
        ticket = GuestClaimContinuation.objects.select_for_update().get(digest=digest(continuation))
        existing = GuestClaim.objects.select_for_update().filter(workspace=workspace).first()
        if existing is not None and existing.state != GuestClaim.State.ABANDONED:
            if existing.user_id == user.id and existing.account_tenant_id == tenant.id:
                return existing, False
            raise GuestRefusal("guest_claim_taken", 409, "another account holds this work")

        if ticket.used_at is not None:
            raise GuestRefusal("guest_continuation_used", 401)
        if ticket.expires_at <= now:
            raise GuestRefusal("guest_continuation_expired", 401)
        if ticket.epoch != workspace.epoch:
            raise GuestRefusal("guest_epoch_stale", 409)
        if not _well_formed(credential, CREDENTIAL_PREFIX) or (
            workspace.credential_digest != digest(credential)
        ):
            raise GuestRefusal("guest_credential_invalid", 401)
        if workspace.state != GuestWorkspace.State.ACTIVE or workspace.expires_at <= now:
            raise GuestRefusal("guest_workspace_closed", 410)

        ticket.used_at = now
        ticket.save(update_fields=["used_at"])
        if existing is not None:
            existing.user = user
            existing.account_tenant = tenant
            existing.state = GuestClaim.State.COMMITTING
            existing.mapping = {}
            existing.receipt = {}
            existing.completed_at = None
            existing.save()
            record = existing
        else:
            record = GuestClaim.objects.create(workspace=workspace, user=user, account_tenant=tenant)
        workspace.state = GuestWorkspace.State.CLAIMING
        workspace.save(update_fields=["state", "updated_at"])
    logger.info("guest claim started workspace=%s", workspace.id.hex[:8])
    return record, True


def _claim_locked(claim_id: uuid.UUID | str):
    found = GuestClaim.objects.filter(pk=claim_id).values_list("workspace_id", flat=True).first()
    if found is None:
        raise GuestRefusal("guest_claim_unknown", 404)
    workspace = GuestWorkspace.objects.select_for_update().get(pk=found)
    record = GuestClaim.objects.select_for_update().get(pk=claim_id)
    return workspace, record


def _valid_mapping(mapping: object) -> bool:
    if not isinstance(mapping, dict) or not mapping or len(mapping) > MAX_MAPPING_ENTRIES:
        return False
    if not all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in mapping.items()):
        return False
    # A bijection: no two guest objects may land on one account object.
    return len(set(mapping.values())) == len(mapping)


def complete_claim(
    *, claim_id: uuid.UUID | str, mapping: object, receipt: object, now: datetime | None = None
) -> GuestClaim:
    """Record the finished copy and revoke the guest credential.

    Refused while a run still holds money: in-flight runs settle or are
    released first, so no sponsored run continues under the account.
    """
    now = now or timezone.now()
    if not _valid_mapping(mapping):
        raise GuestRefusal("guest_claim_mapping_invalid", 400)
    if not isinstance(receipt, dict):
        raise GuestRefusal("guest_claim_receipt_invalid", 400)
    with transaction.atomic():
        workspace, record = _claim_locked(claim_id)
        if record.state == GuestClaim.State.COMPLETE:
            if record.mapping == mapping:
                return record
            raise GuestRefusal("guest_claim_complete", 409)
        if record.state == GuestClaim.State.ABANDONED:
            raise GuestRefusal("guest_claim_abandoned", 409)
        if workspace.reservations.filter(state=GuestReservation.State.HELD).exists():
            raise GuestRefusal("guest_claim_runs_in_flight", 409, "settle or release in-flight runs first")
        record.state = GuestClaim.State.COMPLETE
        record.mapping = mapping
        record.receipt = receipt
        record.completed_at = now
        record.save(update_fields=["state", "mapping", "receipt", "completed_at", "updated_at"])
        workspace.state = GuestWorkspace.State.CLAIMED
        workspace.credential_digest = None
        workspace.epoch += 1
        workspace.save(update_fields=["state", "credential_digest", "epoch", "updated_at"])
        workspace.continuations.filter(used_at__isnull=True).delete()
    logger.info("guest claim complete workspace=%s", workspace.id.hex[:8])
    return record


def abandon_claim(*, claim_id: uuid.UUID | str) -> GuestClaim:
    """Cancel a claim; the visitor keeps working as a guest."""
    with transaction.atomic():
        workspace, record = _claim_locked(claim_id)
        if record.state == GuestClaim.State.ABANDONED:
            return record
        if record.state == GuestClaim.State.COMPLETE:
            raise GuestRefusal("guest_claim_complete", 409)
        record.state = GuestClaim.State.ABANDONED
        record.save(update_fields=["state", "updated_at"])
        if workspace.state == GuestWorkspace.State.CLAIMING:
            workspace.state = GuestWorkspace.State.ACTIVE
            workspace.save(update_fields=["state", "updated_at"])
    return record


# ---------------------------------------------------------------------------
# Expiry
# ---------------------------------------------------------------------------


def expire_due(*, now: datetime | None = None, limit: int = 500) -> int:
    """Expire active workspaces past their TTL: revoke, release holds.

    A workspace mid-claim is left alone; the claim finishes or is abandoned
    first. The store's copy of an expired workspace is purged by its owner,
    which then records ``purged_at`` (see ``mark_purged``).
    """
    now = now or timezone.now()
    due = list(
        GuestWorkspace.objects.filter(
            state=GuestWorkspace.State.ACTIVE, expires_at__lte=now
        ).values_list("pk", flat=True)[:limit]
    )
    expired = 0
    for pk in due:
        with transaction.atomic():
            workspace = GuestWorkspace.objects.select_for_update().get(pk=pk)
            if workspace.state != GuestWorkspace.State.ACTIVE or workspace.expires_at > now:
                continue
            for reservation in workspace.reservations.select_for_update().filter(
                state=GuestReservation.State.HELD
            ):
                _unhold(workspace, reservation, 0)
                reservation.state = GuestReservation.State.RELEASED
                reservation.closed_at = now
                reservation.save(update_fields=["state", "closed_at"])
            workspace.state = GuestWorkspace.State.EXPIRED
            workspace.credential_digest = None
            workspace.epoch += 1
            workspace.save(update_fields=["state", "credential_digest", "epoch", "updated_at"])
            workspace.continuations.all().delete()
            expired += 1
    if expired:
        logger.info("guest workspaces expired count=%s", expired)
    return expired


def mark_purged(*, workspace_id: uuid.UUID | str, now: datetime | None = None) -> GuestWorkspace:
    """Record that the store removed an expired workspace's data."""
    now = now or timezone.now()
    with transaction.atomic():
        workspace = GuestWorkspace.objects.select_for_update().filter(pk=workspace_id).first()
        if workspace is None:
            raise GuestRefusal("guest_workspace_unknown", 404)
        if workspace.state not in (GuestWorkspace.State.EXPIRED, GuestWorkspace.State.REVOKED):
            raise GuestRefusal("guest_workspace_not_purgeable", 409)
        if workspace.purged_at is None:
            workspace.purged_at = now
            workspace.save(update_fields=["purged_at", "updated_at"])
    return workspace
