"""Use an admitted offload Job as its own durable dispatch record."""

from __future__ import annotations

import logging
from datetime import timedelta
from uuid import UUID, uuid4

from django.conf import settings
from django.db.models import QuerySet
from django.db.models.functions import Now
from kombu.exceptions import OperationalError

from .models import Job

logger = logging.getLogger(__name__)

DISPATCH_RETRY = timedelta(minutes=1)
DISPATCH_BATCH_SIZE = 100


def is_r_operation(operation: str) -> bool:
    return operation.startswith("data_science.r.")


def due_jobs() -> QuerySet[Job]:
    return Job.objects.filter(status=Job.Status.QUEUED, dispatch_after__lte=Now())


def publish_offload(job_id: UUID, operation: str) -> bool:
    """Claim one broker send. Until a worker claims it, the job can be sent again."""
    from .tasks import dispatch_admitted_offload

    task_id = str(uuid4())
    claimed = due_jobs().filter(id=job_id).update(
        dispatch_after=Now() + DISPATCH_RETRY,
        celery_task_id=task_id,
    )
    if not claimed:
        return False

    queue = (
        settings.CELERY_R_QUEUE if is_r_operation(operation) else settings.CELERY_TASK_DEFAULT_QUEUE
    )
    try:
        dispatch_admitted_offload.apply_async(
            args=[str(job_id)], task_id=task_id, queue=queue, retry=False,
        )
    except OperationalError:
        # The broker may have accepted the message. The next sweep can submit
        # it again because the actual worker claims the durable Job once.
        logger.warning("offload dispatch deferred for job %s", job_id)
        return False
    logger.info("offload dispatch published job=%s task_id=%s queue=%s", job_id, task_id, queue)
    return True


def claim_offload(job: Job, task_id: str | None) -> bool:
    """Own execution once. An interrupted worker may already have launched work."""
    return bool(
        Job.objects.filter(
            id=job.id, status=Job.Status.QUEUED, dispatch_after__isnull=False,
        ).update(
            status=Job.Status.RUNNING,
            started_at=Now(),
            celery_task_id=task_id or job.celery_task_id,
            updated_at=Now(),
        )
    )
