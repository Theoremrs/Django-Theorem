"""Guest workspaces, their budget ledger and the claim journal.

A guest is an anonymous visitor who chose to start work. Each one gets a
workspace: a project in the one dedicated guest tenant, never a tenant or a
machine of its own. The visitor holds an opaque credential; only its SHA-256
digest is stored, and only the UI server ever sees the plaintext, once.

Money is kept in integer micros (millionths of a dollar), like the billing
meters. Guest spend is recorded here and nowhere else: claiming a workspace
never moves it onto the account's ``credit_usd_micros`` meter.
"""

from __future__ import annotations

import uuid

from django.db import models

from apps.identity.models import User
from apps.tenancy.models import Project, Tenant


class GuestWorkspace(models.Model):
    """control_guestworkspace — one visitor's work in the guest tenant.

    - ``active``: the visitor may start runs within the budget.
    - ``claiming``: an account is claiming it; new runs are refused (frozen).
    - ``claimed``: the claim completed; the guest credential no longer works.
    - ``expired``: unclaimed past ``expires_at``; awaiting purge of its data.
    - ``revoked``: an operator stopped it.
    """

    class State(models.TextChoices):
        ACTIVE = "active", "Active"
        CLAIMING = "claiming", "Claiming"
        CLAIMED = "claimed", "Claimed"
        EXPIRED = "expired", "Expired"
        REVOKED = "revoked", "Revoked"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    tenant = models.ForeignKey(
        Tenant, on_delete=models.PROTECT, related_name="guest_workspaces", db_column="tenant_id"
    )
    project = models.OneToOneField(
        Project, on_delete=models.PROTECT, related_name="guest_workspace", db_column="project_id"
    )
    # SHA-256 of the visitor's credential. Null once the credential is
    # revoked, so a revoked credential can never resolve again.
    credential_digest = models.CharField(max_length=64, unique=True, null=True, blank=True)
    # Bumped on every revocation; anything holding an older epoch is stale.
    epoch = models.PositiveIntegerField(default=1)
    state = models.CharField(max_length=16, choices=State.choices, default=State.ACTIVE)
    # The budget is fixed when the workspace starts, so a later policy change
    # never shrinks or grows money a visitor was already promised.
    budget_micros = models.BigIntegerField()
    spent_micros = models.BigIntegerField(default=0)
    held_micros = models.BigIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)
    last_seen_at = models.DateTimeField()
    expires_at = models.DateTimeField(db_index=True)
    purged_at = models.DateTimeField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "control_guestworkspace"
        ordering = ["-created_at"]
        constraints = [
            models.CheckConstraint(
                name="control_guestworkspace_money_non_negative",
                condition=models.Q(spent_micros__gte=0, held_micros__gte=0, budget_micros__gte=0),
            ),
        ]

    def __str__(self) -> str:
        return f"guest {self.id.hex[:8]} ({self.state})"

    @property
    def remaining_micros(self) -> int:
        return max(self.budget_micros - self.spent_micros - self.held_micros, 0)


class GuestReservation(models.Model):
    """control_guestreservation — money held for one run before it dispatches.

    ``run_key`` is the caller's idempotency key for the run, so a retried
    admission finds its first reservation instead of holding twice.
    """

    class State(models.TextChoices):
        HELD = "held", "Held"
        SETTLED = "settled", "Settled"
        RELEASED = "released", "Released"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    workspace = models.ForeignKey(
        GuestWorkspace, on_delete=models.CASCADE, related_name="reservations"
    )
    run_key = models.CharField(max_length=128)
    epoch = models.PositiveIntegerField()
    # The UTC day whose global ledger holds this money, so a hold taken before
    # midnight and settled after it comes off the day it went on.
    day = models.DateField()
    held_micros = models.BigIntegerField()
    settled_micros = models.BigIntegerField(null=True, blank=True)
    state = models.CharField(max_length=16, choices=State.choices, default=State.HELD)
    created_at = models.DateTimeField(auto_now_add=True)
    closed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        db_table = "control_guestreservation"
        ordering = ["created_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["workspace", "run_key"], name="control_guestreservation_one_per_run"
            ),
        ]

    def __str__(self) -> str:
        return f"{self.run_key} ({self.state})"


class GuestDailySpend(models.Model):
    """control_guestdailyspend — every guest's spend and starts for one UTC day.

    Its row is the lock that keeps the global cap exact under concurrency.
    """

    day = models.DateField(primary_key=True)
    held_micros = models.BigIntegerField(default=0)
    spent_micros = models.BigIntegerField(default=0)
    workspaces_started = models.PositiveIntegerField(default=0)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "control_guestdailyspend"
        ordering = ["-day"]

    def __str__(self) -> str:
        return f"guests on {self.day}"


class GuestClaim(models.Model):
    """control_guestclaim — the journal of one account claiming one workspace.

    One claim per workspace (``workspace`` is one-to-one), so a second account
    can never claim work a first already holds.

    - ``committing``: writes are frozen and the work is being copied into the
      account's tenant; ``mapping`` fills in as ids are assigned.
    - ``complete``: every object has a mapped id; the guest credential is revoked.
    - ``abandoned``: the claim was cancelled; the workspace is active again.
    """

    class State(models.TextChoices):
        COMMITTING = "committing", "Committing"
        COMPLETE = "complete", "Complete"
        ABANDONED = "abandoned", "Abandoned"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    workspace = models.OneToOneField(
        GuestWorkspace, on_delete=models.PROTECT, related_name="claim"
    )
    user = models.ForeignKey(
        User, on_delete=models.PROTECT, related_name="guest_claims", db_column="user_id"
    )
    account_tenant = models.ForeignKey(
        Tenant, on_delete=models.PROTECT, related_name="guest_claims", db_column="account_tenant_id"
    )
    state = models.CharField(max_length=16, choices=State.choices, default=State.COMMITTING)
    # Guest object id -> account object id, written by the copy.
    mapping = models.JSONField(default=dict, blank=True)
    receipt = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "control_guestclaim"
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"claim of {self.workspace_id} by {self.user_id} ({self.state})"


class GuestClaimContinuation(models.Model):
    """control_guestclaimcontinuation — a single-use ticket across sign-in.

    The visitor asks to keep their work; the UI server holds this ticket in its
    own sign-in state (never a URL) while the visitor signs in, then redeems it
    together with the visitor's credential and the signed-in account.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    workspace = models.ForeignKey(
        GuestWorkspace, on_delete=models.CASCADE, related_name="continuations"
    )
    digest = models.CharField(max_length=64, unique=True)
    epoch = models.PositiveIntegerField()
    expires_at = models.DateTimeField()
    used_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "control_guestclaimcontinuation"
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"continuation for {self.workspace_id}"
