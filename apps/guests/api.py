"""Internal guest API for the trusted servers that act for visitors.

Callers are the UI server (start, resolve, claim) and the Rust server
(reserve, settle, release, claim completion, purge). Each holds a machine key
minted for the guest tenant itself with the ``guest:admit`` scope; a key for
any other tenant is refused, so no founder or customer key can drive guests.

Bearer secrets (the visitor credential, the claim continuation) travel only in
request bodies, never in a URL. Refusals answer ``{"code", "message"}`` with a
stable code; ``guest_policy_incomplete`` also names the missing settings.
"""

from __future__ import annotations

import functools
import uuid

from django.http import HttpRequest, JsonResponse
from ninja import Router, Schema
from ninja.errors import HttpError

from apps.guests import service
from apps.guests.models import GuestClaim, GuestReservation, GuestWorkspace
from apps.guests.policy import GuestPolicyUnavailable, current_policy
from apps.guests.service import GuestRefusal
from apps.keys.auth import GUEST_ADMIT_SCOPE, require_machine_key

router = Router(tags=["guests"])


def _refused(status: int, code: str, message: str = "", **extra) -> JsonResponse:
    return JsonResponse({"code": code, "message": message or code, **extra}, status=status)


def _admit(request: HttpRequest) -> JsonResponse | None:
    """Refuse unless guests are on and the key belongs to the guest tenant."""
    try:
        policy = current_policy()
    except GuestPolicyUnavailable as exc:
        # The caller still has to authenticate before learning the policy state.
        require_machine_key(request, scope=GUEST_ADMIT_SCOPE)
        return _refused(503, exc.code, str(exc), missing=list(exc.missing))
    principal = require_machine_key(request, scope=GUEST_ADMIT_SCOPE)
    if principal.tenant.slug != policy.tenant_slug:
        raise HttpError(403, "machine API key is not the guest tenant's")
    return None


def _guarded(handler):
    """Answer a ``GuestRefusal`` or ``GuestPolicyUnavailable`` as its code."""

    @functools.wraps(handler)
    def wrapper(request, *args, **kwargs):
        refused = _admit(request)
        if refused is not None:
            return refused
        try:
            return handler(request, *args, **kwargs)
        except GuestRefusal as exc:
            return _refused(exc.status, exc.code, exc.message)
        except GuestPolicyUnavailable as exc:
            return _refused(503, exc.code, str(exc), missing=list(exc.missing))

    return wrapper


def _budget(workspace: GuestWorkspace) -> dict:
    return {
        "limitMicros": workspace.budget_micros,
        "spentMicros": workspace.spent_micros,
        "heldMicros": workspace.held_micros,
        "remainingMicros": workspace.remaining_micros,
    }


def _workspace(workspace: GuestWorkspace) -> dict:
    return {
        "workspaceId": str(workspace.id),
        "tenantSlug": workspace.tenant.slug,
        "projectSlug": workspace.project.slug,
        "state": workspace.state,
        "epoch": workspace.epoch,
        "expiresAt": workspace.expires_at.isoformat(),
        "budget": _budget(workspace),
    }


def _reservation(reservation: GuestReservation) -> dict:
    return {
        "reservationId": str(reservation.id),
        "workspaceId": str(reservation.workspace_id),
        "runKey": reservation.run_key,
        "epoch": reservation.epoch,
        "state": reservation.state,
        "heldMicros": reservation.held_micros,
        "settledMicros": reservation.settled_micros,
    }


def _claim(record: GuestClaim) -> dict:
    workspace = record.workspace
    return {
        "claimId": str(record.id),
        "state": record.state,
        "workspaceId": str(workspace.id),
        "source": {"tenantSlug": workspace.tenant.slug, "projectSlug": workspace.project.slug},
        "target": {"tenantSlug": record.account_tenant.slug},
        "mapping": record.mapping,
        "completedAt": record.completed_at.isoformat() if record.completed_at else None,
    }


class CredentialIn(Schema):
    credential: str


class ReserveIn(Schema):
    workspaceId: uuid.UUID
    epoch: int
    runKey: str


class SettleIn(Schema):
    costMicros: int


class ClaimIn(Schema):
    continuation: str
    credential: str
    workosUserId: str
    tenantSlug: str


class CompleteIn(Schema):
    mapping: dict
    receipt: dict = {}


@router.post("/workspaces")
@_guarded
def start(request):
    """Start a workspace on a visitor's first deliberate action."""
    started = service.start_workspace()
    body = _workspace(started.workspace)
    body["credential"] = started.credential
    return JsonResponse(body, status=201)


@router.post("/workspaces/resolve")
@_guarded
def resolve(request, payload: CredentialIn):
    """The workspace a visitor credential names, with its budget."""
    return JsonResponse(_workspace(service.resolve(payload.credential)))


@router.post("/reservations")
@_guarded
def reserve(request, payload: ReserveIn):
    """Hold money for one run before dispatch; idempotent by ``runKey``."""
    reservation, created = service.reserve(
        workspace_id=payload.workspaceId, epoch=payload.epoch, run_key=payload.runKey
    )
    return JsonResponse(_reservation(reservation), status=201 if created else 200)


@router.post("/reservations/{reservation_id}/settle")
@_guarded
def settle(request, reservation_id: uuid.UUID, payload: SettleIn):
    """Replace a run's hold with its actual cost."""
    return JsonResponse(
        _reservation(service.settle(reservation_id=reservation_id, cost_micros=payload.costMicros))
    )


@router.post("/reservations/{reservation_id}/release")
@_guarded
def release(request, reservation_id: uuid.UUID):
    """Return a run's hold unspent."""
    return JsonResponse(_reservation(service.release(reservation_id=reservation_id)))


@router.post("/claims/continuations")
@_guarded
def continuation(request, payload: CredentialIn):
    """A single-use ticket for "keep what you started"."""
    issued = service.issue_continuation(payload.credential)
    return JsonResponse(
        {
            "continuation": issued.plaintext,
            "expiresAt": issued.continuation.expires_at.isoformat(),
        },
        status=201,
    )


@router.post("/claims")
@_guarded
def claim(request, payload: ClaimIn):
    """Claim a visitor's workspace for the signed-in account the caller names."""
    record, created = service.claim(
        continuation=payload.continuation,
        credential=payload.credential,
        workos_user_id=payload.workosUserId,
        account_tenant_slug=payload.tenantSlug,
    )
    return JsonResponse(_claim(record), status=201 if created else 200)


@router.post("/claims/{claim_id}/complete")
@_guarded
def complete(request, claim_id: uuid.UUID, payload: CompleteIn):
    """Record the finished copy and its id mapping; revoke the guest credential."""
    record = service.complete_claim(claim_id=claim_id, mapping=payload.mapping, receipt=payload.receipt)
    return JsonResponse(_claim(record))


@router.post("/claims/{claim_id}/abandon")
@_guarded
def abandon(request, claim_id: uuid.UUID):
    """Cancel a claim; the visitor keeps working as a guest."""
    return JsonResponse(_claim(service.abandon_claim(claim_id=claim_id)))


@router.get("/purges")
@_guarded
def purges(request):
    """Expired workspaces whose store data has not been purged yet."""
    pending = GuestWorkspace.objects.select_related("tenant", "project").filter(
        state__in=[GuestWorkspace.State.EXPIRED, GuestWorkspace.State.REVOKED],
        purged_at__isnull=True,
    )[:500]
    return JsonResponse(
        {
            "workspaces": [
                {"workspaceId": str(w.id), "tenantSlug": w.tenant.slug, "projectSlug": w.project.slug}
                for w in pending
            ]
        }
    )


@router.post("/purges/{workspace_id}")
@_guarded
def purged(request, workspace_id: uuid.UUID):
    """Record that the store removed an expired workspace's data."""
    workspace = service.mark_purged(workspace_id=workspace_id)
    return JsonResponse({"workspaceId": str(workspace.id), "purgedAt": workspace.purged_at.isoformat()})
