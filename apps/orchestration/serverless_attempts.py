"""Recovery and settlement for a committed scientific Serverless submit."""

from collections.abc import Mapping
from datetime import timedelta
from decimal import Decimal

from django.conf import settings
from django.db import transaction
from django.db.models.functions import Now
from django.utils import timezone

from apps.tenancy.models import Tenant

from . import scientific, scientific_attempts
from .models import Job, ScientificAttempt, ScientificBudgetGate
from .runpod import RunpodServerlessClient

RECONCILE_BATCH_SIZE = 25
POLL_SECONDS = 30
# RunPod retains asynchronous results for 30 minutes after execution, and a
# request's own TTL can end observation sooner.
RESULT_RETENTION = timedelta(minutes=30)


class ResolutionConflict(ValueError):
    """The resolution does not match the attempt's outstanding liability."""


def claim_launch(
    job: Job, endpoint_id: str, rate: Decimal, *, dispatch_task_id: str | None = None,
) -> ScientificAttempt | None:
    now = timezone.now()
    return scientific_attempts.claim_launch(
        job,
        dispatch_task_id=dispatch_task_id,
        placement=ScientificAttempt.Placement.SERVERLESS,
        endpoint_id=endpoint_id,
        quoted_hourly_usd=0,
        quoted_per_second_usd=str(rate),
        reconcile_after=now + timedelta(seconds=POLL_SECONDS),
        provider_deadline=now + timedelta(seconds=(
            scientific.control_deadline_seconds(job)
            + 2 * settings.RUNPOD_REQUEST_TIMEOUT_SECONDS
            + POLL_SECONDS
        )),
    )


def due_attempts():
    return ScientificAttempt.objects.filter(
        placement=ScientificAttempt.Placement.SERVERLESS,
        closed_at__isnull=True, reconcile_after__lte=Now(),
        provider_deadline__gte=Now() - RESULT_RETENTION,
    ).exclude(provider_id="")


def claim_status_poll(attempt: ScientificAttempt) -> bool:
    return bool(due_attempts().filter(pk=attempt.pk).update(
        reconcile_after=Now() + timedelta(seconds=max(
            POLL_SECONDS, settings.RUNPOD_REQUEST_TIMEOUT_SECONDS + 1,
        )),
    ))


def fail_expired_workers() -> None:
    """Close broken Job executions without resolving their provider liability."""
    due = Job.objects.filter(
        status=Job.Status.RUNNING,
        output_publication_after__isnull=True,
        scientific_attempt__placement=ScientificAttempt.Placement.SERVERLESS,
        scientific_attempt__provider_deadline__lte=Now(),
    )
    due.filter(scientific_attempt__provider_id="").update(
        status=Job.Status.FAILED, ended_at=Now(), updated_at=Now(),
        error="RunPod Serverless did not acknowledge the submission",
        error_code="serverless_submit_outcome_unknown",
    )
    due.exclude(scientific_attempt__provider_id="").update(
        status=Job.Status.FAILED, ended_at=Now(), updated_at=Now(),
        error="The worker did not record the RunPod Serverless result",
        error_code="worker_outcome_unknown",
    )


def decline(attempt: ScientificAttempt) -> None:
    _settle(attempt, ScientificAttempt.Disposition.DECLINED, fail_job=True)


def observe(attempt: ScientificAttempt, state: Mapping) -> bool:
    status = state.get("status")
    if not isinstance(status, str) or (
        status != RunpodServerlessClient.SUCCESS and status not in RunpodServerlessClient.FAILURE_STATUSES
    ):
        return False
    cost = scientific.cost_from_status(state, price=Decimal(attempt.quoted_per_second_usd))
    if cost is None:
        ScientificAttempt.objects.filter(pk=attempt.pk, terminated_at__isnull=True).update(
            terminated_at=Now(),
        )
        return False
    return _settle(attempt, ScientificAttempt.Disposition.METERED, cost=cost)


def resolve_from_receipt(attempt: ScientificAttempt, receipt: dict, evidence_sha256: str) -> None:
    """Resolve a named Serverless attempt using an operator's external evidence."""
    if (
        receipt.get("attempt_id") != str(attempt.id)
        or receipt.get("endpoint_id") != attempt.endpoint_id
        or not isinstance(receipt.get("source"), str)
        or not receipt["source"].strip()
    ):
        raise ResolutionConflict("Receipt must identify this attempt, endpoint, and evidence source")
    provider_id = receipt.get("provider_id", "")
    if not isinstance(provider_id, str) or len(provider_id) > 128 or provider_id != provider_id.strip():
        raise ResolutionConflict("Receipt provider_id must be an exact provider identifier")
    resolution = receipt.get("resolution")
    if resolution == "no_allocation" and "cost_usd" not in receipt and not provider_id:
        disposition = ScientificAttempt.Disposition.NO_ALLOCATION
        cost = None
    elif resolution == "metered":
        disposition = ScientificAttempt.Disposition.OPERATOR_METERED
        cost = _receipt_cost(receipt.get("cost_usd"))
    else:
        raise ResolutionConflict("Receipt must confirm no_allocation or metered cost")
    _settle(
        attempt, disposition, cost=cost, evidence_sha256=evidence_sha256,
        receipt_provider_id=provider_id, fail_job=True,
    )


def _receipt_cost(raw) -> Decimal:
    if not isinstance(raw, str) or not raw or len(raw) > 15:
        raise ResolutionConflict("Receipt cost_usd must be a USD decimal string with up to six places")
    dollars, point, micros = raw.partition(".")
    if (
        not dollars.isascii() or not dollars.isdigit() or len(dollars) > 8
        or (point and (not micros.isascii() or not micros.isdigit() or len(micros) > 6))
    ):
        raise ResolutionConflict("Receipt cost_usd must be a USD decimal string with up to six places")
    return Decimal(raw)


def _settle(
    attempt: ScientificAttempt, disposition: str, *, cost: Decimal | None = None,
    evidence_sha256: str = "", receipt_provider_id: str = "", fail_job: bool = False,
) -> bool:
    """Replace the stake with one stored disposition and any metered debit."""
    now = timezone.now()
    with transaction.atomic():
        if attempt.job.tenant_id is not None:
            Tenant.objects.select_for_update().get(pk=attempt.job.tenant_id)
        ScientificBudgetGate.objects.select_for_update().get_or_create(pk=1)
        job = Job.objects.select_for_update().get(pk=attempt.job_id)
        current = ScientificAttempt.objects.select_for_update().get(pk=attempt.pk)
        if current.placement != ScientificAttempt.Placement.SERVERLESS:
            raise ResolutionConflict("The attempt is not a Serverless submission")
        if current.closed_at is not None:
            if evidence_sha256 and (
                current.evidence_sha256 != evidence_sha256
                or current.disposition != disposition or job.cost_usd != cost
            ):
                raise ResolutionConflict("The attempt already has a different settlement")
            return False
        if job.cost_usd is not None and job.cost_usd != cost:
            raise ResolutionConflict("The Job already has a different recorded cost")
        if evidence_sha256:
            if current.provider_deadline is None or current.provider_deadline > now:
                raise ResolutionConflict("The attempt is still within its provider window")
            if current.provider_id and current.provider_id != receipt_provider_id:
                raise ResolutionConflict("The receipt does not match the stored provider job ID")
            if receipt_provider_id and not current.provider_id:
                try:
                    scientific_attempts.record_provider_id(current, receipt_provider_id)
                except scientific_attempts.InvalidProviderIdentity as exc:
                    raise ResolutionConflict(str(exc)) from exc
        if cost is not None:
            scientific.charge(job, cost)
        current.disposition = disposition
        current.evidence_sha256 = evidence_sha256
        current.closed_at = now
        if current.provider_id or cost is not None:
            current.terminated_at = current.terminated_at or now
        current.save(update_fields=[
            "provider_id", "disposition", "evidence_sha256", "closed_at", "terminated_at",
        ])
        if fail_job and job.status == Job.Status.RUNNING:
            job.status = Job.Status.FAILED
            job.error = (
                "RunPod Serverless refused authentication before submission"
                if disposition == ScientificAttempt.Disposition.DECLINED
                else "The worker did not record the RunPod Serverless result"
            )
            job.error_code = (
                "serverless_submit_declined" if disposition == ScientificAttempt.Disposition.DECLINED
                else "worker_outcome_unknown"
            )
            job.ended_at = now
            job.save(update_fields=["status", "error", "error_code", "ended_at", "updated_at"])
    return True
