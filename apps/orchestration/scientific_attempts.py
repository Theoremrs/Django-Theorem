"""One durable provider launch per scientific Job."""

from django.db import IntegrityError, transaction
from django.utils import timezone

from .models import Job, ScientificAttempt


class InvalidProviderIdentity(ValueError):
    """The provider response cannot safely identify this attempt."""


def has_attempt(job_id) -> bool:
    return ScientificAttempt.objects.filter(job_id=job_id).exists()


def claim_launch(job: Job, **fields) -> ScientificAttempt | None:
    """Commit the only launch before the worker can issue the provider request."""
    with transaction.atomic(durable=True):
        locked = Job.objects.select_for_update().get(pk=job.pk)
        if locked.status != Job.Status.RUNNING:
            return None
        attempt, created = ScientificAttempt.objects.get_or_create(
            job=locked, defaults={"started_at": timezone.now(), **fields},
        )
        return attempt if created else None


def record_provider_id(attempt: ScientificAttempt, provider_id: str) -> None:
    """Persist an acknowledged identity before taking any action on it."""
    if not isinstance(provider_id, str) or not provider_id or provider_id != provider_id.strip() or len(provider_id) > 128:
        raise InvalidProviderIdentity("RunPod returned an invalid resource identifier")
    try:
        with transaction.atomic():
            ScientificAttempt.objects.filter(pk=attempt.pk, provider_id="", closed_at__isnull=True).update(
                provider_id=provider_id,
            )
    except IntegrityError as exc:
        raise InvalidProviderIdentity("RunPod identifier is already bound to another attempt") from exc
    attempt.refresh_from_db(fields=["provider_id"])
    if attempt.provider_id != provider_id:
        raise InvalidProviderIdentity("RunPod returned a conflicting resource identifier")
