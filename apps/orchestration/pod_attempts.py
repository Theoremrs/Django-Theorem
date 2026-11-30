"""Durable RunPod launch and cleanup obligations for scientific Jobs."""

from __future__ import annotations

import logging
from datetime import timedelta
from decimal import Decimal

from django.conf import settings
from django.db import transaction
from django.db.models.functions import Now
from django.utils import timezone

from theorem_control.rl.runpod import RunpodPodApiError, RunpodPodClient

from . import scientific
from .models import Job, ScientificPodAttempt

logger = logging.getLogger(__name__)

RECONCILE_BATCH_SIZE = 25


def has_attempt(job_id) -> bool:
    return ScientificPodAttempt.objects.filter(job_id=job_id).exists()


def claim_launch(job: Job, quoted_hourly_usd: Decimal) -> ScientificPodAttempt | None:
    """Reserve the only create attempt before making the provider request."""
    with transaction.atomic(durable=True):
        locked = Job.objects.select_for_update().get(pk=job.pk)
        if locked.status != Job.Status.RUNNING:
            return None
        started = timezone.now()
        attempt, created = ScientificPodAttempt.objects.get_or_create(
            job=locked,
            defaults={
                "quoted_hourly_usd": quoted_hourly_usd,
                "started_at": started,
                "reconcile_after": started + timedelta(seconds=scientific.pod_deadline_seconds(job)),
            },
        )
        return attempt if created else None


def record_provider_id(attempt: ScientificPodAttempt, provider_id: str) -> None:
    """Persist a returned or observed resource ID before acting on it."""
    if len(provider_id) > 128:
        raise RunpodPodApiError("RunPod returned an oversized Pod identifier")
    ScientificPodAttempt.objects.filter(pk=attempt.pk, provider_id="").update(
        provider_id=provider_id,
    )
    attempt.refresh_from_db(fields=["provider_id"])
    if attempt.provider_id != provider_id:
        raise RunpodPodApiError("RunPod returned a conflicting Pod identifier")


def mark_due(attempt: ScientificPodAttempt) -> None:
    """Advance normal worker cleanup without replacing a sweeper's claim."""
    ScientificPodAttempt.objects.filter(
        pk=attempt.pk, closed_at__isnull=True, reconcile_after=attempt.reconcile_after,
    ).update(reconcile_after=Now())


def close_without_resource(attempt: ScientificPodAttempt) -> None:
    ScientificPodAttempt.objects.filter(pk=attempt.pk, provider_id="").update(closed_at=Now())


def due_attempts():
    return ScientificPodAttempt.objects.filter(
        closed_at__isnull=True, terminated_at__isnull=True, reconcile_after__lte=Now(),
    )


def reconcile(
    attempt: ScientificPodAttempt, client: RunpodPodClient, *, observed: dict | None = None,
) -> bool:
    """Observe ambiguous creates and settle only after confirmed termination."""
    delay = timedelta(seconds=max(
        60, settings.RUNPOD_REQUEST_TIMEOUT_SECONDS * (RunpodPodClient.LIST_MAX_PAGES + 1) + 30,
    ))
    if not due_attempts().filter(pk=attempt.pk).update(reconcile_after=Now() + delay):
        return False

    attempt.refresh_from_db(fields=["provider_id"])
    original_worker = observed is not None
    acknowledged = True
    try:
        if not attempt.provider_id:
            observed = client.find_owned_pod(attempt.provider_name)
            # An empty listing cannot settle a create with an unknown result.
            if observed is None:
                return False
            record_provider_id(attempt, observed["id"])
        try:
            client.terminate(attempt.provider_id)
        except RunpodPodApiError as exc:
            # On replay, this exact, previously observed resource may already
            # have been removed. Never infer closure for an unknown resource.
            if exc.status_code != 404:
                raise
            acknowledged = False
    except RunpodPodApiError:
        logger.warning("scientific Pod reconciliation deferred for attempt %s", attempt.id)
        return False

    stopped = timezone.now()
    meter = original_worker and acknowledged
    with transaction.atomic():
        published = ScientificPodAttempt.objects.filter(
            pk=attempt.pk, closed_at__isnull=True, terminated_at__isnull=True,
        ).update(
            terminated_at=stopped,
            closed_at=stopped if meter else None,
        )
        if not published:
            return False
        if meter:
            cost = scientific.pod_cost(
                observed or {}, (stopped - attempt.started_at).total_seconds(),
                quoted_hourly_usd=attempt.quoted_hourly_usd,
            )
            scientific.charge(attempt.job, cost)
        elif not original_worker:
            # An orphan's actual billable lifetime may differ from elapsed
            # time. Keep its reservation for later provider billing evidence.
            Job.objects.filter(pk=attempt.job_id, status=Job.Status.RUNNING).update(
                status=Job.Status.FAILED,
                error="The job result was not recorded before Pod recovery",
                error_code="worker_outcome_unknown",
                ended_at=stopped,
                updated_at=stopped,
            )
    return True
