"""Broker transport for durable harness jobs and authenticated result delivery."""

from datetime import timedelta
from urllib.parse import quote, urlsplit

import httpx
from celery import shared_task
from django.conf import settings
from django.db.models import Q
from django.utils import timezone
from django.utils.module_loading import import_string

from .contract import compute_callback_mac
from .models import HarnessExperimentJob, HarnessImmutableArtifact
from .worker import execute_experiment_job, needs_cancelled_settlement

RETRY_DELAY = timedelta(minutes=1)


def _provider_factory() -> str:
    if settings.HARNESS_EVOLUTION_PROVIDER_FACTORY:
        return settings.HARNESS_EVOLUTION_PROVIDER_FACTORY
    if settings.HARNESS_EVOLUTION_PROFILE_DIR or settings.HARNESS_EVOLUTION_LOCAL_DEPLOYMENT:
        return "apps.harness_generations.providers.registered_provider"
    return ""


def enqueue_experiment(job_id: str) -> None:
    if _provider_factory():
        run_experiment.delay(job_id)


@shared_task(acks_late=True, reject_on_worker_lost=True, ignore_result=True, time_limit=3600)
def run_experiment(job_id: str) -> None:
    factory_path = _provider_factory()
    if not factory_path:
        return
    job = HarnessExperimentJob.objects.filter(pk=job_id).first()
    if job is None:
        return
    status = HarnessExperimentJob.Status
    if job.status not in {
        status.QUEUED, status.LAUNCHING, status.LAUNCH_OUTCOME_UNKNOWN,
        status.LAUNCH_ACCEPTED_UNACKED, status.RUNNING,
    } and not needs_cancelled_settlement(job):
        return
    if job.local_inputs_json is not None:
        factory_path = "apps.harness_generations.providers.registered_provider"
    provider = import_string(factory_path)(job)
    if provider is None:
        HarnessExperimentJob.objects.filter(pk=job.pk, status=status.QUEUED).update(
            error_detail="No approved provider is available for the frozen job",
        )
        return
    done = execute_experiment_job(job_id, provider)
    if done.status == status.COMPLETED and settings.HARNESS_EVOLUTION_CALLBACKS:
        deliver_experiment_callback.delay(job_id)


def send_completion_callback(job: HarnessExperimentJob, *, client: httpx.Client) -> bool:
    if job.status != HarnessExperimentJob.Status.COMPLETED or job.callback_delivered_at:
        return False
    tenant_id = job.callback_tenant_id or job.tenant.slug
    config = settings.HARNESS_EVOLUTION_CALLBACKS.get(tenant_id, {})
    config = config.get(job.locality, config)
    if not HarnessImmutableArtifact.objects.filter(
        job=job, tenant_id=job.tenant_id, handle=job.artifact_handle,
        sha256_digest=job.artifact_sha256, quarantined=False,
    ).exists():
        return False
    base_url = config.get("base_url", "")
    secret = config.get("secret", "")
    base = urlsplit(base_url)
    secure_scheme = base.scheme == "https" or (
        base.scheme == "http" and base.hostname in {"127.0.0.1", "::1"}
    )
    if (
        not secret or not base.hostname or not secure_scheme or base.query or base.fragment
        or base.username or base.password
    ):
        return False
    signature = compute_callback_mac(
        secret, tenant_id, job.harness_id, job.experiment_id, job.manifest_digest,
        job.artifact_handle, job.artifact_sha256,
    )
    harness = quote(job.harness_id, safe="")
    experiment = quote(job.experiment_id, safe="")
    path = f"/api/generations/v1/harnesses/{harness}/experiments/{experiment}/callback"
    response = client.post(
        base_url.rstrip("/") + path,
        json={
            "tenant_id": tenant_id,
            "artifact_handle": job.artifact_handle,
            "artifact_sha256": job.artifact_sha256,
            "callback_signature_hex": signature,
        },
        follow_redirects=False,
    )
    response.raise_for_status()
    HarnessExperimentJob.objects.filter(pk=job.pk, callback_delivered_at__isnull=True).update(
        callback_delivered_at=timezone.now(),
    )
    return True


@shared_task(acks_late=True, reject_on_worker_lost=True, ignore_result=True)
def deliver_experiment_callback(job_id: str) -> None:
    job = HarnessExperimentJob.objects.select_related("tenant").filter(pk=job_id).first()
    if job is not None:
        with httpx.Client(timeout=10, trust_env=False) as client:
            send_completion_callback(job, client=client)


def _retry_due(query, schedule_field: str, task) -> None:
    now = timezone.now()
    due = query.filter(Q(**{f"{schedule_field}__isnull": True}) | Q(**{f"{schedule_field}__lte": now}))
    for job_id in due.order_by(schedule_field, "created_at").values_list("pk", flat=True)[:100]:
        if due.filter(pk=job_id).update(**{schedule_field: now + RETRY_DELAY}):
            task.delay(str(job_id))


@shared_task(ignore_result=True)
def sweep_experiments() -> None:
    status = HarnessExperimentJob.Status
    if _provider_factory():
        _retry_due(HarnessExperimentJob.objects.filter(
            Q(status__in=[
                status.QUEUED, status.LAUNCHING, status.LAUNCH_OUTCOME_UNKNOWN,
                status.LAUNCH_ACCEPTED_UNACKED, status.RUNNING,
            ]) | Q(status=status.CANCELLED, launch_claimed_at__isnull=False, budget_spent_units__isnull=True),
        ), "dispatch_retry_after", run_experiment)
    if settings.HARNESS_EVOLUTION_CALLBACKS:
        _retry_due(HarnessExperimentJob.objects.filter(
            status=status.COMPLETED, callback_delivered_at__isnull=True,
        ).filter(
            Q(callback_tenant_id__in=settings.HARNESS_EVOLUTION_CALLBACKS)
            | Q(callback_tenant_id="", tenant__slug__in=settings.HARNESS_EVOLUTION_CALLBACKS),
        ), "callback_retry_after", deliver_experiment_callback)
