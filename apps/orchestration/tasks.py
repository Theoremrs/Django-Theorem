"""Celery offload tasks — routed by operation name; idempotent on operation_id.

R queue
-------
Tasks whose operation starts with ``data_science.r.`` are queued onto
``offload.r``. The base control-plane worker dispatches GPU/Python operations to
RunPod Serverless; the dedicated R worker keeps the R runtime separate from the
web and light-worker image.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections.abc import Mapping
from datetime import timedelta
from functools import partial
from time import monotonic, sleep
from typing import Any

from celery import shared_task
from django.conf import settings
from django.db import transaction
from django.utils import timezone as dj_timezone
import pyarrow as pa

from apps.orchestration import pod_attempts, scientific, scientific_attempts, serverless_attempts
from apps.orchestration.artifacts import (
    GZIP_CONTENT_TYPE,
    ArtifactConfigurationError,
    ArtifactNotFoundError,
    ArtifactPublicationUnavailable,
    ArtifactStore,
    ArtifactStorageError,
    ArtifactValidationError,
    is_sha256_digest,
)
from apps.orchestration.dispatch import (
    DISPATCH_BATCH_SIZE,
    claim_offload,
    due_jobs,
    is_r_operation,
    publish_offload,
)
from apps.orchestration.runpod import (
    RunpodApiError,
    RunpodConfigurationError,
    RunpodServerlessClient,
    RunpodTimeoutError,
)
from theorem_control.rl.runpod import (
    RunpodPodApiError,
    RunpodPodClient,
    RunpodPodConfigurationError,
    RunpodPodTimeoutError,
)

logger = logging.getLogger(__name__)

TASK_VERSION = "0.2.0"
STUB_TASK_VERSION = "0.1.0-stub"
RENV_LOCKFILE_STUB = "renv.lock:stub"
SERVERLESS_SUCCESS_STATUS = RunpodServerlessClient.SUCCESS
SERVERLESS_FAILURE_STATUSES = RunpodServerlessClient.FAILURE_STATUSES


def renv_code_ref() -> str:
    """Provenance code_ref for R tasks: the active immutable renv lockfile."""
    env_hash = os.environ.get("RENV_LOCKFILE_HASH", "").strip()
    if env_hash:
        return env_hash
    if settings.R_OFFLOAD_EXECUTION_MODE == "rpy2":
        from apps.orchestration.r_runtime import renv_lockfile_hash

        return renv_lockfile_hash()
    return hashlib.sha256(RENV_LOCKFILE_STUB.encode("utf-8")).hexdigest()


@shared_task(name="apps.orchestration.tasks.dispatch_admitted_offload", bind=True)
def dispatch_admitted_offload(self, job_id: str) -> dict:
    """Use the durable claim at the worker that will run the admitted Job."""
    from apps.orchestration.models import Job

    job = Job.objects.filter(pk=job_id, dispatch_after__isnull=False).first()
    if job is None:
        return {"error": "missing"}
    if settings.OFFLOAD_EXECUTION_MODE == "runpod" and scientific_attempts.uses_serverless_dispatch_claim(job):
        return _run_runpod_offload(job_id, dispatch_task_id=self.request.id or job.celery_task_id)
    if not claim_offload(job, self.request.id):
        job.refresh_from_db(fields=["status"])
        return {"status": job.status}
    if is_r_operation(job.operation):
        return run_offload_r(job_id)
    return run_offload_python(job_id)


@shared_task(name="apps.orchestration.tasks.dispatch_offload", bind=True)
def dispatch_offload(self, job_id: str) -> dict:
    """Keep the existing message path for older and extraction Jobs."""
    from apps.orchestration.models import Job

    try:
        job = Job.objects.get(id=job_id)
    except Job.DoesNotExist:
        logger.error("dispatch_offload: job %s missing", job_id)
        return {"error": "missing"}

    if job.output_publication_after or job.output_artifact_version_id:
        return {"status": job.status}

    if job.dispatch_after is not None:
        return {"status": job.status}

    if job.status == Job.Status.CANCELED:
        return {"status": "canceled"}

    if job.operation == scientific.OPERATION and settings.OFFLOAD_EXECUTION_MODE == "runpod":
        if scientific_attempts.has_attempt(job.id) or (job.kwargs_json.get("runpod") or {}).get("job_id"):
            return {"status": job.status}
        started = dj_timezone.now()
        claimed = Job.objects.filter(pk=job.pk, status=Job.Status.QUEUED).update(
            status=Job.Status.RUNNING,
            started_at=started,
            celery_task_id=self.request.id or job.celery_task_id,
            updated_at=started,
        )
        if claimed:
            return run_offload_python(job_id)
        job.refresh_from_db(fields=["status"])
        return {"status": job.status}

    # Idempotency: another worker may already own a finished/running twin.
    twin = (
        Job.objects.filter(tenant_id=job.tenant_id, operation_id=job.operation_id)
        .exclude(id=job.id)
        .filter(status__in=[Job.Status.RUNNING, Job.Status.SUCCEEDED])
        .first()
    )
    if twin is not None:
        logger.info("joining existing job %s for operation_id %s", twin.id, job.operation_id)
        return {"status": twin.status, "joined": str(twin.id)}

    job.status = Job.Status.RUNNING
    job.started_at = dj_timezone.now()
    job.celery_task_id = self.request.id or job.celery_task_id
    job.save(update_fields=["status", "started_at", "celery_task_id", "updated_at"])

    if is_r_operation(job.operation):
        # Calling the task directly here would execute it on the default worker
        # and silently bypass the dedicated R image. apply_async preserves the
        # queue boundary even when CELERY_TASK_ALWAYS_EAGER is used in tests.
        result = run_offload_r.apply_async(args=[str(job.id)], queue=settings.CELERY_R_QUEUE)
        job.celery_task_id = result.id or job.celery_task_id
        job.save(update_fields=["celery_task_id", "updated_at"])
        return {"status": "queued", "celery_task_id": job.celery_task_id}
    return run_offload_python(str(job.id))


@shared_task(name="apps.orchestration.tasks.sweep_offload_dispatch")
def sweep_offload_dispatch() -> int:
    """Recover accepted jobs that a worker has not claimed."""
    pending = list(
        due_jobs().order_by("dispatch_after", "id").values_list("id", "operation")[
            :DISPATCH_BATCH_SIZE
        ]
    )
    published = 0
    for job_id, operation in pending:
        if publish_offload(job_id, operation):
            published += 1
            logger.info("sweep_offload_dispatch recovered job=%s", job_id)
    return published


@shared_task(name="apps.orchestration.tasks.run_offload_python")
def run_offload_python(job_id: str) -> dict:
    """Execute Python/GPU offload through the configured RunPod Serverless endpoint."""
    if settings.OFFLOAD_EXECUTION_MODE == "runpod":
        return _run_runpod_offload(job_id)
    if settings.OFFLOAD_EXECUTION_MODE != "stub":
        return _fail_job(
            job_id,
            f"unsupported OFFLOAD_EXECUTION_MODE={settings.OFFLOAD_EXECUTION_MODE!r}",
            log_prefix="RunPod",
        )
    if _is_extraction_operation_for_dispatch(job_id):
        from apps.extraction.tasks import complete_extraction_stub

        return complete_extraction_stub(job_id)
    # Explicit deterministic stand-in for local/tests only. It is never a live
    # data-science oracle.
    return _complete_stub(
        job_id,
        engine="celery",
        agent_name="theorem-control-plane",
        code_ref="stub-local",
    )


def _is_extraction_operation_for_dispatch(job_id: str) -> bool:
    from apps.orchestration.models import Job

    operation = Job.objects.filter(id=job_id).values_list("operation", flat=True).first()
    return isinstance(operation, str) and operation.startswith("data_science.extraction.")


def _runpod_endpoint_id(operation: str) -> str:
    if operation.startswith("data_science.extraction."):
        return settings.RUNPOD_EXTRACTION_ENDPOINT_ID
    if operation == scientific.OPERATION:
        return settings.RUNPOD_SCIENTIFIC_ENDPOINT_ID
    return settings.RUNPOD_SERVERLESS_ENDPOINT_ID


def _runpod_image_digest(operation: str) -> str:
    if operation.startswith("data_science.extraction."):
        return settings.RUNPOD_EXTRACTION_IMAGE_DIGEST
    if operation == scientific.OPERATION:
        return settings.RUNPOD_SCIENTIFIC_IMAGE_DIGEST
    return settings.RUNPOD_WORKER_IMAGE_DIGEST


@shared_task(name="apps.orchestration.tasks.run_offload_r", queue="offload.r")
def run_offload_r(job_id: str) -> dict:
    """Run on the dedicated R queue; production boot verifies R through rpy2."""
    if settings.R_OFFLOAD_EXECUTION_MODE == "rpy2":
        return _run_r_offload(job_id)
    if settings.R_OFFLOAD_EXECUTION_MODE != "stub":
        return _fail_job(
            job_id,
            f"unsupported R_OFFLOAD_EXECUTION_MODE={settings.R_OFFLOAD_EXECUTION_MODE!r}",
            log_prefix="R",
        )
    # Explicit deterministic stand-in for local/tests only.
    return _complete_stub(
        job_id,
        engine="celery",
        agent_name="R",
        code_ref=renv_code_ref(),
    )


def _complete_stub(job_id: str, *, engine: str, agent_name: str, code_ref: str) -> dict:
    from apps.orchestration.models import Job
    from bridges.rust_provenance import StubProvenanceClient

    job = Job.objects.get(id=job_id)
    if job.status == Job.Status.CANCELED:
        return {"status": "canceled"}

    started_ms = int((job.started_at or dj_timezone.now()).timestamp() * 1000)
    # Synthetic output — live RunPod/rpy2 replaces this body.
    out_digest = hashlib.sha256(
        f"{job.operation_id}:{job.input_payload_digest}:stub".encode()
    ).hexdigest()
    job.output_payload_digest = out_digest
    job.output_schema_json = job.kwargs_json.get("input_schema_json", "{}")
    job.output_rows = job.kwargs_json.get("input_rows")
    job.logs = f"[StubOffload] completed {job.operation} via {agent_name}\n"
    job.status = Job.Status.SUCCEEDED
    job.ended_at = dj_timezone.now()
    job.save()

    ended_ms = int(job.ended_at.timestamp() * 1000)
    params_hash = hashlib.sha256(
        json.dumps(job.kwargs_json.get("params") or {}, sort_keys=True).encode()
    ).hexdigest()

    client = StubProvenanceClient()
    client.post_derivation(
        {
            "activity": {
                "name": job.operation,
                "engine": engine,
                "engine_version": STUB_TASK_VERSION,
                "params_hash": params_hash,
                "code_ref": code_ref,
                "started_at_ms": started_ms,
                "ended_at_ms": ended_ms,
            },
            "agent": {"kind": "tool", "name": agent_name, "version": STUB_TASK_VERSION},
            "inputs": job.kwargs_json.get("input_entity_ids") or [],
            "outputs": [
                {
                    "kind": "artifact",
                    "name": f"{job.operation}:output",
                    "content_hash": out_digest,
                }
            ],
        }
    )
    return {
        "status": "succeeded",
        "output_payload_digest": out_digest,
        "code_ref": code_ref,
        "agent_name": agent_name,
    }


def _runpod_input(job, *, store: ArtifactStore, output_artifact_key: str) -> dict[str, Any]:
    """The versioned, byte-free input contract accepted by Theorem RunPod workers."""
    if job.tenant_id is None:
        raise ArtifactValidationError("RunPod jobs require an admitted tenant")
    input_artifact_key = str(job.kwargs_json.get("input_artifact_key") or "")
    store.validate_key(job.tenant_id, input_artifact_key)
    store.validate_key(job.tenant_id, output_artifact_key)
    if not is_sha256_digest(job.input_payload_digest):
        raise ArtifactValidationError("RunPod input payload digest must be a sha256 digest")
    if not job.kwargs_json.get("input_schema_json") or job.kwargs_json.get("input_rows") is None:
        raise ArtifactValidationError("RunPod input schema and row count are required")
    return {
        "contract": "theorem.offload.v1",
        "operation": job.operation,
        "operation_id": job.operation_id,
        "input": {
            "schema_json": job.kwargs_json.get("input_schema_json", ""),
            "rows": job.kwargs_json.get("input_rows"),
            "payload_digest": job.input_payload_digest,
            "artifact_key": input_artifact_key,
            "read_url": store.presign_get(job.tenant_id, input_artifact_key),
        },
        "output": {
            "artifact_key": output_artifact_key,
            "write_url": store.presign_put(job.tenant_id, output_artifact_key),
        },
        "params": job.kwargs_json.get("params") or {},
        # Pass artifact max bytes to worker to keep limits consistent (P2: Keep artifact limits consistent)
        "max_bytes": getattr(store, "max_bytes", settings.ARTIFACT_MAX_BYTES),
    }


def _append_log(job, line: str) -> None:
    # Status/log persistence is bounded so a verbose remote worker cannot turn a
    # control-plane record into an unbounded payload store.
    job.logs = f"{job.logs}{line.rstrip()}\n"[-16_000:]


def _fail_job(
    job_id: str, error: str, *, log_prefix: str, error_code: str = "", remote_logs: str = "",
    unclaimed_serverless: bool = False,
) -> dict[str, str]:
    from apps.orchestration.models import Job

    with transaction.atomic():
        job = Job.objects.select_for_update().get(id=job_id)
        if unclaimed_serverless and (
            job.status != Job.Status.QUEUED
            or not scientific_attempts.uses_serverless_dispatch_claim(job)
            or scientific_attempts.has_attempt(job.id)
            or (job.kwargs_json.get("runpod") or {}).get("job_id")
        ):
            return {"status": job.status}
        if job.status == Job.Status.CANCELED:
            return {"status": "canceled"}
        job.status = Job.Status.FAILED
        job.error = error
        job.error_code = error_code
        job.ended_at = dj_timezone.now()
        if remote_logs:
            _append_log(job, f"[{log_prefix} remote] {remote_logs[-2_000:]}")
        _append_log(job, f"[{log_prefix}] failed: {error}")
        job.save(update_fields=["status", "error", "error_code", "ended_at", "logs", "updated_at"])
    return {"status": "failed", "error": error}


def _output_descriptor(output: Any) -> tuple[str, int | None, str]:
    """Validate the worker's Arrow descriptor instead of accepting a fake result."""
    if not isinstance(output, Mapping):
        raise ValueError("RunPod output must be an ArrowBatch descriptor object")
    schema_json = output.get("schema_json")
    payload_digest = output.get("payload_digest")
    rows = output.get("rows")
    if not isinstance(schema_json, str):
        raise ValueError("RunPod output.schema_json must be a string")
    if not isinstance(payload_digest, str) or not is_sha256_digest(payload_digest):
        raise ValueError("RunPod output.payload_digest must be a sha256 digest")
    if rows is not None and (not isinstance(rows, int) or isinstance(rows, bool) or rows < 0):
        raise ValueError("RunPod output.rows must be a non-negative integer or null")
    return schema_json, rows, payload_digest


class RunpodHandlerError(ValueError):
    """The worker's handler reported a failure, with its code and log tail when given."""

    def __init__(self, message: str, *, code: str = "", logs: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.logs = logs


def _handler_failure(error: Any, envelope_output: Any) -> RunpodHandlerError:
    message = str(error)
    details = envelope_output if isinstance(envelope_output, Mapping) else {}
    code = str(details.get("code") or scientific.error_code(message))
    logs = details.get("logs")
    return RunpodHandlerError(
        f"RunPod handler error: {message}",
        code=code,
        logs=logs if isinstance(logs, str) else "",
    )


def _runpod_handler_output(result: Mapping[str, Any]) -> Any:
    """Extract the handler payload from RunPod's asynchronous status envelope."""
    envelope_output = result.get("output")
    if not isinstance(envelope_output, Mapping):
        raise ValueError("RunPod status output must contain a handler result object")
    # Preserve explicit handler errors (P2: Preserve explicit RunPod handler errors)
    handler_error = envelope_output.get("error")
    if handler_error:
        raise _handler_failure(handler_error, envelope_output)
    return envelope_output.get("output")


def _post_provenance(job, *, engine: str, agent_name: str, code_ref: str) -> None:
    from bridges.rust_provenance import StubProvenanceClient

    started_ms = int((job.started_at or dj_timezone.now()).timestamp() * 1000)
    ended_ms = int((job.ended_at or dj_timezone.now()).timestamp() * 1000)
    params_hash = hashlib.sha256(
        json.dumps(job.kwargs_json.get("params") or {}, sort_keys=True).encode()
    ).hexdigest()
    StubProvenanceClient().post_derivation(
        {
            "activity": {
                "name": job.operation,
                "engine": engine,
                "engine_version": TASK_VERSION,
                "params_hash": params_hash,
                "code_ref": code_ref,
                "started_at_ms": started_ms,
                "ended_at_ms": ended_ms,
            },
            "agent": {"kind": "tool", "name": agent_name, "version": TASK_VERSION},
            "inputs": job.kwargs_json.get("input_entity_ids") or [],
            "outputs": [
                {
                    "kind": "artifact",
                    "name": f"{job.operation}:output",
                    "content_hash": job.output_payload_digest,
                }
            ],
        }
    )


def _record_serverless_status(
    attempt, client: RunpodServerlessClient, *, state: Mapping[str, Any] | None = None,
) -> bool:
    if state is None or "executionTime" not in state:
        try:
            state = client.status(attempt.provider_id)
        except RunpodApiError:
            logger.warning("Serverless status unavailable for scientific attempt %s", attempt.id)
            return False
    return serverless_attempts.observe(attempt, state)


def _serverless_client(endpoint_id: str) -> RunpodServerlessClient:
    return RunpodServerlessClient(
        api_key=settings.RUNPOD_API_KEY,
        endpoint_id=endpoint_id,
        base_url=settings.RUNPOD_API_BASE,
        timeout_seconds=settings.RUNPOD_REQUEST_TIMEOUT_SECONDS,
    )


def _run_runpod_offload(job_id: str, *, dispatch_task_id: str | None = None) -> dict[str, str]:
    from apps.orchestration.models import Job

    job = Job.objects.get(id=job_id)
    if dispatch_task_id is not None and job.status != Job.Status.QUEUED:
        return {"status": job.status}
    if job.output_publication_after or job.output_artifact_version_id:
        return {"status": job.status}
    if job.status == Job.Status.CANCELED:
        return {"status": "canceled"}
    remote_job_id: str | None = None
    attempt = None
    is_scientific = job.operation == scientific.OPERATION
    if is_scientific and (
        scientific_attempts.has_attempt(job.id) or (job.kwargs_json.get("runpod") or {}).get("job_id")
    ):
        return {"status": job.status}
    if is_scientific and scientific.job_placement(job) == "pod":
        return _run_runpod_pod(job)
    try:
        if job.tenant_id is None:
            raise ArtifactValidationError("RunPod jobs require an admitted tenant")
        store = ArtifactStore.from_settings()
        if is_scientific:
            scientific.require_transfer_lifetime(store, scientific.timeout_seconds(job), "serverless")
        output_artifact_key = (
            store.output_key(job.tenant_id, job.operation_id, extension=scientific.OUTPUT_EXTENSION)
            if is_scientific
            else store.output_key(job.tenant_id, job.operation_id)
        )
        endpoint_id = _runpod_endpoint_id(job.operation).strip()
        image_digest = _runpod_image_digest(job.operation)
        if not endpoint_id or (is_scientific and len(endpoint_id) > 128):
            raise RunpodConfigurationError(
                "RunPod endpoint id is required for the selected operation"
            )
        if not image_digest:
            raise RunpodConfigurationError(
                "RunPod worker image digest is required for provenance"
            )
        client = _serverless_client(endpoint_id)
        if is_scientific:
            rate = scientific.serverless_rate(job)
            payload = scientific.runpod_input(
                job, store=store, output_artifact_key=output_artifact_key, price=rate,
            )
            policy = scientific.runpod_policy(job)
            attempt = serverless_attempts.claim_launch(
                job, endpoint_id, rate, dispatch_task_id=dispatch_task_id,
            )
            if attempt is None:
                job.refresh_from_db(fields=["status"])
                return {"status": job.status}
            payload["attempt_id"] = str(attempt.id)
            try:
                submitted = client.submit(payload, policy=policy)
                scientific_attempts.record_provider_id(attempt, submitted.job_id)
            except (RunpodApiError, scientific_attempts.InvalidProviderIdentity) as exc:
                # RunPod documents HTTP 401 as request authentication refusal.
                # Transport loss, malformed acknowledgements, and other responses stay open.
                if isinstance(exc, RunpodApiError) and exc.status_code == 401:
                    serverless_attempts.decline(attempt)
                    job.refresh_from_db(fields=["status"])
                    return {"status": job.status}
                return _fail_job(
                    job_id, "The RunPod Serverless submission outcome is unknown",
                    log_prefix="RunPod", error_code="serverless_submit_outcome_unknown",
                )
        else:
            submitted = client.submit(
                _runpod_input(job, store=store, output_artifact_key=output_artifact_key)
            )
        remote_job_id = submitted.job_id
        metadata = dict(job.kwargs_json)
        metadata["output_artifact_key"] = output_artifact_key
        metadata["runpod"] = {
            "endpoint_id": endpoint_id,
            "job_id": submitted.job_id,
        }
        job.kwargs_json = metadata
        _append_log(job, f"[RunPod] submitted {submitted.job_id}: {submitted.status}")
        job.save(update_fields=["kwargs_json", "logs", "updated_at"])

        last_status = ""
        last_logs_hash = ""

        def persist_status(state: Mapping[str, Any]) -> None:
            nonlocal last_logs_hash, last_status
            # Check for cancellation during polling (P1: Observe cancellation while polling RunPod)
            job.refresh_from_db()
            if job.status == Job.Status.CANCELED:
                raise RunpodTimeoutError("Job was cancelled during execution")
            
            status = str(state["status"])
            changed = False
            if status != last_status:
                _append_log(job, f"[RunPod] {submitted.job_id}: {status}")
                last_status = status
                changed = True
            remote_logs = state.get("logs")
            if remote_logs:
                rendered_logs = (
                    remote_logs
                    if isinstance(remote_logs, str)
                    else json.dumps(remote_logs, sort_keys=True)
                )
                logs_hash = hashlib.sha256(rendered_logs.encode()).hexdigest()
                if logs_hash != last_logs_hash:
                    _append_log(job, f"[RunPod remote] {rendered_logs[-2_000:]}")
                    last_logs_hash = logs_hash
                    changed = True
            if changed:
                job.save(update_fields=["logs", "updated_at"])

        result = client.wait(
            submitted.job_id,
            timeout_seconds=(
                scientific.control_deadline_seconds(job)
                if is_scientific
                else settings.RUNPOD_JOB_TIMEOUT_SECONDS
            ),
            poll_interval_seconds=settings.RUNPOD_POLL_INTERVAL_SECONDS,
            on_update=persist_status,
        )
    except scientific.TransferLifetimeError as exc:
        return _fail_job(
            job_id, str(exc), log_prefix="RunPod", error_code="transfer_lifetime_exceeded",
            unclaimed_serverless=dispatch_task_id is not None,
        )
    except (
        ArtifactConfigurationError,
        ArtifactStorageError,
        ArtifactValidationError,
        RunpodApiError,
        RunpodConfigurationError,
        RunpodTimeoutError,
        scientific.PricingUnavailable,
    ) as exc:
        error_msg = str(exc)
        # If job was cancelled, return canceled status instead of failing
        if "Job was cancelled during execution" in error_msg:
            job.refresh_from_db()
            if job.status == Job.Status.CANCELED:
                # The cancel request may have run before the RunPod id was
                # persisted; cancelling again is idempotent and stops the spend.
                try:
                    client.cancel(remote_job_id)
                except RunpodApiError as cancel_exc:
                    _append_log(job, f"[RunPod] remote cancel failed: {cancel_exc}")
                    job.save(update_fields=["logs", "updated_at"])
                if attempt is not None:
                    _record_serverless_status(attempt, client)
                return {"status": "canceled"}
        if attempt is not None and remote_job_id is not None:
            _record_serverless_status(attempt, client)
        return _fail_job(
            job_id, error_msg, log_prefix="RunPod",
            unclaimed_serverless=dispatch_task_id is not None and attempt is None,
        )

    complete = partial(
        _complete_runpod, job, store, output_artifact_key, result,
        is_scientific=is_scientific, remote_id=submitted.job_id,
        engine="runpod-serverless", image_digest=image_digest,
    )
    if attempt is not None:
        if settings.ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS and result["status"] == RunpodServerlessClient.SUCCESS:
            complete(record_only=True)
        _record_serverless_status(attempt, client, state=result)
    return complete()


def _reconcile_serverless_attempt(attempt, client: RunpodServerlessClient) -> bool:
    """Observe a persisted Serverless job ID, settle cost once, and recover any terminal outcome."""
    from apps.orchestration.models import Job

    try:
        state = client.status(attempt.provider_id)
    except RunpodApiError:
        logger.warning("Serverless status unavailable for scientific attempt %s", attempt.id)
        return False

    status = state.get("status")
    terminal_success = status == SERVERLESS_SUCCESS_STATUS
    terminal_failure = isinstance(status, str) and status in SERVERLESS_FAILURE_STATUSES
    if not terminal_success and not terminal_failure:
        return False

    job = Job.objects.get(pk=attempt.job_id)
    complete = None
    if terminal_success and job.status == Job.Status.RUNNING and job.tenant_id is not None:
        try:
            store = ArtifactStore.from_settings()
        except ArtifactConfigurationError:
            logger.warning("Artifact store unavailable while recovering scientific attempt %s", attempt.id)
        else:
            if job.output_publication is not None:
                complete = partial(_complete_runpod, job, store, **job.output_publication)
            else:
                output_artifact_key = (
                    str(job.kwargs_json.get("output_artifact_key") or "")
                    or store.output_key(
                        job.tenant_id, job.operation_id, extension=scientific.OUTPUT_EXTENSION,
                    )
                )
                complete = partial(
                    _complete_runpod,
                    job,
                    store,
                    output_artifact_key,
                    state,
                    is_scientific=True,
                    remote_id=attempt.provider_id,
                    engine="runpod-serverless",
                    image_digest=_runpod_image_digest(job.operation),
                )
                if settings.ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS:
                    complete(record_only=True)

    settled = serverless_attempts.observe(attempt, state)

    if complete is not None:
        complete()
    elif terminal_failure and job.status == Job.Status.RUNNING and job.output_publication_after is None:
        _complete_runpod(
            job,
            None,
            "",
            state,
            is_scientific=True,
            remote_id=attempt.provider_id,
            engine="runpod-serverless",
            image_digest=_runpod_image_digest(job.operation),
        )
    return settled


@shared_task(name="apps.orchestration.tasks.sweep_scientific_serverless")
def sweep_scientific_serverless() -> int:
    """Poll acknowledged Jobs using the endpoint and ID stored before worker loss."""
    pending = list(serverless_attempts.due_attempts().order_by("reconcile_after", "id")[
        :serverless_attempts.RECONCILE_BATCH_SIZE
    ])
    reconciled = 0
    for attempt in pending:
        if not serverless_attempts.claim_status_poll(attempt):
            continue
        try:
            client = _serverless_client(attempt.endpoint_id)
        except RunpodConfigurationError:
            logger.warning("Serverless recovery unavailable for scientific attempt %s", attempt.id)
            break
        reconciled += _reconcile_serverless_attempt(attempt, client)
    serverless_attempts.fail_expired_workers()
    return reconciled


class _PodJobCanceled(Exception):
    """The job was canceled while its Pod ran."""


def _await_pod_result(
    job, client: RunpodPodClient, store: ArtifactStore, pod_id: str, result_key: str, seen: dict,
    *, deadline: float,
) -> dict[str, Any]:
    """Poll for the worker's result until the Pod's deadline; ``seen`` keeps
    the Pod's last state, whose hourly rate prices the job."""
    from apps.orchestration.models import Job

    last_status = ""
    while True:
        job.refresh_from_db(fields=["status"])
        if job.status == Job.Status.CANCELED:
            raise _PodJobCanceled
        try:
            reported = store.get_bytes(job.tenant_id, result_key)
        except ArtifactNotFoundError:
            reported = None
        if reported is not None:
            result = json.loads(reported)
            if not isinstance(result, dict):
                raise ValueError("the Pod's worker result must be an object")
            return result
        state = client.get(pod_id)
        seen.update(state)
        status = str(state.get("status") or "").upper()
        if status != last_status:
            _append_log(job, f"[RunPod] Pod {pod_id}: {status}")
            job.save(update_fields=["logs", "updated_at"])
            last_status = status
        if status in RunpodPodClient.TERMINAL_STATUSES:
            raise RunpodPodApiError(f"RunPod Pod {pod_id} ended as {status} before its worker reported")
        if monotonic() >= deadline:
            raise RunpodPodTimeoutError(
                f"RunPod Pod {pod_id} did not report within {scientific.pod_deadline_seconds(job)}s"
            )
        sleep(max(settings.RUNPOD_POLL_INTERVAL_SECONDS, 0.1))


def _pod_client() -> RunpodPodClient:
    return RunpodPodClient(
        api_key=settings.RUNPOD_API_KEY,
        base_url=settings.RUNPOD_PODS_API_BASE,
        timeout_seconds=settings.RUNPOD_REQUEST_TIMEOUT_SECONDS,
    )


@shared_task(name="apps.orchestration.tasks.sweep_scientific_pods")
def sweep_scientific_pods() -> int:
    """Reconcile abandoned or cleanup-pending attempts without launching work."""
    pending = list(
        pod_attempts.due_attempts().order_by("reconcile_after", "id")[
            :pod_attempts.RECONCILE_BATCH_SIZE
        ]
    )
    if not pending:
        return 0
    client = _pod_client()
    return sum(pod_attempts.reconcile(attempt, client) for attempt in pending)


def _run_runpod_pod(job) -> dict[str, str]:
    """A scientific job on a Pod of its own: create it, wait for the worker's
    result, terminate it, meter its time, then verify the result tarball."""
    job_id = str(job.id)
    pod_id: str | None = None
    client: RunpodPodClient | None = None
    attempt = None
    issued = False
    refused = False
    seen: dict[str, Any] = {}
    try:
        if job.tenant_id is None:
            raise ArtifactValidationError("RunPod jobs require an admitted tenant")
        image_digest = settings.RUNPOD_SCIENTIFIC_IMAGE_DIGEST
        if not image_digest:
            raise RunpodPodConfigurationError("RUNPOD_SCIENTIFIC_IMAGE_DIGEST is required for provenance")
        store = ArtifactStore.from_settings()
        scientific.require_transfer_lifetime(store, scientific.timeout_seconds(job), "pod")
        output_artifact_key = store.output_key(
            job.tenant_id, job.operation_id, extension=scientific.OUTPUT_EXTENSION
        )
        result_key = store.output_key(
            job.tenant_id, job.operation_id, extension=scientific.POD_RESULT_EXTENSION
        )
        client = _pod_client()
        hourly = scientific.pod_price_per_second() * 3600
        attempt = pod_attempts.claim_launch(job, hourly)
        if attempt is None:
            job.refresh_from_db(fields=["status"])
            return {"status": job.status}
        deadline = monotonic() + max(
            0, (attempt.reconcile_after - dj_timezone.now()).total_seconds(),
        )
        request = scientific.pod_request(
            job, store=store, output_artifact_key=output_artifact_key,
            result_artifact_key=result_key, name=attempt.provider_name,
        )
        if monotonic() >= deadline:
            raise RunpodPodTimeoutError("The Pod deadline elapsed before launch")
        issued = True
        try:
            pod = client.create(request)
        except RunpodPodApiError as exc:
            # The documented authorization and validation refusals precede
            # allocation. Transport errors and invalid replies stay unknown.
            refused = exc.status_code in (401, 403, 422)
            if refused:
                raise
            return _fail_job(
                job_id, "The RunPod create outcome is unknown and will be observed",
                log_prefix="RunPod", error_code="pod_create_outcome_unknown",
            )
        pod_id = pod.pod_id
        pod_attempts.record_provider_id(attempt, pod_id)
        metadata = dict(job.kwargs_json)
        metadata["output_artifact_key"] = output_artifact_key
        metadata["runpod"] = {"placement": "pod", "pod_id": pod_id}
        job.kwargs_json = metadata
        _append_log(job, f"[RunPod] created Pod {pod_id}: {pod.status}")
        job.save(update_fields=["kwargs_json", "logs", "updated_at"])
        envelope = _await_pod_result(job, client, store, pod_id, result_key, seen, deadline=deadline)
        complete = partial(
            _complete_runpod, job, store, output_artifact_key,
            {"status": RunpodServerlessClient.SUCCESS, "output": envelope},
            is_scientific=True, remote_id=pod_id, engine="runpod-pod", image_digest=image_digest,
        )
        if settings.ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS and not envelope.get("error"):
            # The termination and cost owner can run after this worker disappears.
            complete(record_only=True)
    except _PodJobCanceled:
        return {"status": "canceled"}
    except scientific.TransferLifetimeError as exc:
        return _fail_job(
            job_id, str(exc), log_prefix="RunPod", error_code="transfer_lifetime_exceeded",
        )
    except (
        ArtifactConfigurationError,
        ArtifactStorageError,
        ArtifactValidationError,
        RunpodPodApiError,
        RunpodPodConfigurationError,
        RunpodPodTimeoutError,
        scientific.PricingUnavailable,
        ValueError,
    ) as exc:
        return _fail_job(job_id, str(exc), log_prefix="RunPod")
    finally:
        if attempt is not None:
            if not issued or refused:
                pod_attempts.close_without_resource(attempt)
            else:
                pod_attempts.mark_due(attempt)
                if client is not None and attempt.provider_id:
                    pod_attempts.reconcile(attempt, client, observed=seen)
    if envelope.get("error"):
        failure = _handler_failure(envelope["error"], envelope)
        outcome = _fail_job(
            job_id, str(envelope["error"]), log_prefix="RunPod",
            error_code=failure.code, remote_logs=failure.logs,
        )
    else:
        outcome = complete()
    try:
        store.delete_artifact(job.tenant_id, result_key)
    except ArtifactStorageError:
        logger.warning("Could not remove the completed Pod report for job %s", job_id)
    return outcome


def _complete_runpod(
    job,
    store: ArtifactStore,
    output_artifact_key: str,
    result: Mapping[str, Any],
    *,
    is_scientific: bool,
    remote_id: str,
    engine: str,
    image_digest: str,
    record_only: bool = False,
) -> dict[str, str]:
    """Verify what the worker reported and record the job as succeeded."""
    from apps.orchestration.models import Job

    job_id = str(job.id)
    publication = {"status": "succeeded", "runpod_job_id": remote_id}
    payload_digest = ""
    expected_size = rows = None
    schema_json = ""

    intent = None

    def recorded(current):
        if current.status == Job.Status.CANCELED:
            return {"status": "canceled"}
        if current.output_artifact_version_id:
            if (
                payload_digest == current.output_payload_digest
                and (expected_size is None or expected_size == current.output_artifact_byte_length)
                and (rows is None or rows == current.output_rows)
                and (not schema_json or schema_json == current.output_schema_json)
            ):
                return {**publication, "output_payload_digest": current.output_payload_digest}
            return {"status": "conflict", "error": "job already published a different result"}
        if current.status == Job.Status.SUCCEEDED:
            if (
                payload_digest
                and payload_digest == current.output_payload_digest
                and (rows is None or rows == current.output_rows)
                and (not schema_json or schema_json == current.output_schema_json)
            ):
                return {**publication, "output_payload_digest": current.output_payload_digest}
            return {"status": "conflict", "error": "job already published a different result"}
        if current.output_publication and current.output_publication != intent:
            return {"status": "conflict", "error": "job already has a pending result"}
        if current.status == Job.Status.FAILED:
            return {"status": "failed", "error": current.error}
        return None

    def fail(message, *, error_code="", remote_logs=""):
        with transaction.atomic():
            current = Job.objects.select_for_update().get(pk=job.pk)
            known = recorded(current)
            if known is not None:
                return known
            if current.output_publication_after:
                Job.objects.filter(pk=job.pk).update(output_publication=None, output_publication_after=None)
            return _fail_job(
                job_id, message, log_prefix="RunPod", error_code=error_code, remote_logs=remote_logs,
            )

    if result["status"] != RunpodServerlessClient.SUCCESS:
        message = str(result.get("error") or f"RunPod job finished as {result['status']}")
        failure = _handler_failure(message, result.get("output"))
        return fail(message, error_code=failure.code, remote_logs=failure.logs)
    try:
        handler_output = _runpod_handler_output(result)
        if is_scientific:
            payload_digest, expected_size = scientific.output_descriptor(handler_output)
        else:
            schema_json, rows, payload_digest = _output_descriptor(handler_output)
        job.refresh_from_db()
        pin_version = settings.ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS or job.output_publication is not None
        if pin_version:
            descriptor = (
                {"payload_digest": payload_digest, "bytes": expected_size}
                if is_scientific
                else {"payload_digest": payload_digest, "rows": rows, "schema_json": schema_json}
            )
            envelope = {"output": descriptor}
            if is_scientific:
                report = result["output"]
                if isinstance(report.get("worker"), Mapping):
                    envelope["worker"] = dict(report["worker"])
                if isinstance(report.get("logs"), str):
                    envelope["logs"] = report["logs"][-2_000:]
            intent = {
                "output_artifact_key": output_artifact_key,
                "result": {"status": RunpodServerlessClient.SUCCESS, "output": envelope},
                "is_scientific": is_scientific, "remote_id": remote_id,
                "engine": engine, "image_digest": image_digest,
            }
            if len(json.dumps(intent).encode()) > 65536:
                raise ArtifactValidationError("offload result descriptor exceeds 64 KiB")
            with transaction.atomic():
                current = Job.objects.select_for_update().get(pk=job.pk)
                known = recorded(current)
                if known is not None:
                    return known
                if current.output_publication is None:
                    current.output_publication = intent
                    current.output_publication_after = dj_timezone.now() + timedelta(minutes=1)
                    current.save(update_fields=["output_publication", "output_publication_after"])
            if record_only:
                return {"status": "pending", "runpod_job_id": remote_id}
        else:
            known = recorded(job)
            if known is not None:
                return known
        if is_scientific:
            if pin_version:
                verified_output = store.seal_offload_content_result(
                    job.tenant_id, job.id, output_artifact_key,
                    expected_digest=payload_digest, expected_size=expected_size,
                )
            else:
                verified_output = store.read_content(
                    job.tenant_id, output_artifact_key,
                    expected_digest=payload_digest, media_type=GZIP_CONTENT_TYPE,
                )
        else:
            claims = dict(expected_digest=payload_digest, expected_schema_json=schema_json, expected_rows=rows)
            if pin_version:
                verified_output = store.seal_offload_arrow_result(job.tenant_id, job.id, output_artifact_key, **claims)
            else:
                verified_output = store.read_arrow(job.tenant_id, output_artifact_key, **claims)
    except RunpodHandlerError as exc:
        return fail(str(exc), error_code=exc.code, remote_logs=exc.logs)
    except ArtifactPublicationUnavailable:
        # The provider operation already exists. Reconciliation uses its original
        # job and deterministic result address instead of issuing a new launch.
        return {"status": "pending", "runpod_job_id": remote_id}
    except (ArtifactConfigurationError, ArtifactStorageError, ArtifactValidationError, ValueError) as exc:
        return fail(str(exc))

    with transaction.atomic():
        job = Job.objects.select_for_update().get(pk=job.pk)
        known = recorded(job)
        if known is not None:
            return known
        job.output_artifact_key = verified_output.artifact_key
        job.output_artifact_version_id = verified_output.version_id if pin_version else ""
        job.output_publication = None
        job.output_publication_after = None
        if job.output_artifact_version_id:
            job.output_artifact_byte_length = verified_output.byte_length
            job.output_artifact_media_type = verified_output.media_type
        job.output_payload_digest = verified_output.payload_digest
        if is_scientific:
            envelope = result["output"]
            metadata = dict(job.kwargs_json)
            if isinstance(envelope.get("worker"), Mapping):
                metadata["worker"] = dict(envelope["worker"])
            job.kwargs_json = metadata
            if isinstance(envelope.get("logs"), str) and envelope["logs"]:
                _append_log(job, f"[RunPod remote] {envelope['logs'][-2_000:]}")
        else:
            job.output_schema_json = verified_output.schema_json
            job.output_rows = verified_output.rows
        job.status = Job.Status.SUCCEEDED
        job.ended_at = dj_timezone.now()
        _append_log(job, f"[RunPod] completed {remote_id}")
        job.save(update_fields=[
            "output_artifact_key", "output_payload_digest", "output_schema_json", "output_rows",
            "output_artifact_version_id", "output_artifact_byte_length", "output_artifact_media_type",
            "output_publication", "output_publication_after",
            "kwargs_json", "status", "ended_at", "logs", "updated_at",
        ])
    _post_provenance(
        job,
        engine=engine,
        agent_name="theorem-control-plane",
        code_ref=image_digest,
    )
    return {
        "status": "succeeded",
        "output_payload_digest": payload_digest,
        "runpod_job_id": remote_id,
    }


@shared_task(name="apps.orchestration.tasks.sweep_offload_publications")
def sweep_offload_publications() -> int:
    """Finish a recorded result after worker or object-store interruption."""
    from apps.orchestration.models import Job

    now = dj_timezone.now()
    due = Job.objects.filter(
        status=Job.Status.RUNNING,
        output_publication__isnull=False,
        output_publication_after__lte=now,
    )
    jobs = list(due.order_by("output_publication_after", "id")[:DISPATCH_BATCH_SIZE])
    if not jobs:
        return 0
    store = ArtifactStore.from_settings()
    completed = 0
    for job in jobs:
        if due.filter(pk=job.pk, output_publication_after=job.output_publication_after).update(
            output_publication_after=now + timedelta(minutes=1),
        ):
            response = _complete_runpod(job, store, **job.output_publication)
            completed += response["status"] == Job.Status.SUCCEEDED
    return completed


def _run_r_offload(job_id: str) -> dict[str, str]:
    """Execute implemented R operations from tenant-bound Arrow artifacts."""
    from apps.orchestration.models import Job

    job = Job.objects.get(id=job_id)
    if job.status == Job.Status.CANCELED:
        return {"status": "canceled"}
    try:
        from apps.orchestration.r_runtime import runtime_identity

        identity = runtime_identity()
        lockfile_hash = renv_code_ref()
        if job.tenant_id is None:
            raise ArtifactValidationError("R jobs require an admitted tenant")
        if job.operation != "data_science.r.survey_weight":
            return _fail_job(
                job_id,
                f"R runtime is ready ({identity}; renv={lockfile_hash}), but no real runner is "
                f"installed for {job.operation}",
                log_prefix="R",
            )

        store = ArtifactStore.from_settings()
        input_artifact_key = str(job.kwargs_json.get("input_artifact_key") or "")
        input_table = store.read_table(
            job.tenant_id,
            input_artifact_key,
            expected_digest=job.input_payload_digest,
            expected_schema_json=str(job.kwargs_json.get("input_schema_json") or ""),
            expected_rows=job.kwargs_json.get("input_rows"),
        )
        for column_name in ("value", "weight"):
            if column_name not in input_table.column_names:
                raise ArtifactValidationError(
                    "survey_weight requires Arrow columns value and weight"
                )
        values_column = input_table["value"].combine_chunks()
        weights_column = input_table["weight"].combine_chunks()
        numeric_types = (pa.types.is_integer, pa.types.is_floating)
        if not any(check(values_column.type) for check in numeric_types) or not any(
            check(weights_column.type) for check in numeric_types
        ):
            raise ArtifactValidationError("survey_weight value and weight must be numeric Arrow columns")
        values = values_column.cast(pa.float64()).to_pylist()
        weights = weights_column.cast(pa.float64()).to_pylist()
        if (
            any(value is None or not math.isfinite(value) for value in values)
            or any(weight is None or not math.isfinite(weight) or weight < 0 for weight in weights)
            or not any(weight > 0 for weight in weights)
        ):
            raise ArtifactValidationError(
                "survey_weight requires finite values and non-negative weights with a positive sum"
            )

        from rpy2 import robjects

        weighted_mean = float(
            robjects.r["weighted.mean"](
                robjects.FloatVector(values),
                robjects.FloatVector(weights),
            )[0]
        )
        if not math.isfinite(weighted_mean):
            raise ArtifactValidationError("R weighted.mean returned a non-finite result")
        output_table = pa.table(
            {
                "weighted_mean": pa.array([weighted_mean], type=pa.float64()),
                "input_rows": pa.array([input_table.num_rows], type=pa.int64()),
            }
        )
        output_artifact = store.write_table(
            job.tenant_id,
            store.output_key(job.tenant_id, job.operation_id),
            output_table,
        )
    except (ArtifactConfigurationError, ArtifactStorageError, ArtifactValidationError, RuntimeError) as exc:
        return _fail_job(job_id, str(exc), log_prefix="R")

    job.refresh_from_db()
    if job.status == Job.Status.CANCELED:
        return {"status": "canceled"}
    job.output_artifact_key = output_artifact.artifact_key
    job.output_schema_json = output_artifact.schema_json
    job.output_rows = output_artifact.rows
    job.output_payload_digest = output_artifact.payload_digest
    job.status = Job.Status.SUCCEEDED
    job.ended_at = dj_timezone.now()
    _append_log(job, f"[R] completed survey_weight ({identity})")
    job.save()
    # Include both R environment and Python runner code in provenance (P1: Include R runner code in provenance)
    # For rpy2 mode, we use a composite code_ref that includes both the renv lockfile
    # and a hash of this module to ensure provenance tracks both the R environment
    # and the Python runner code
    import inspect
    module_source = inspect.getsource(_run_r_offload)
    module_hash = hashlib.sha256(module_source.encode()).hexdigest()
    composite_code_ref = hashlib.sha256(f"{lockfile_hash}:{module_hash}".encode()).hexdigest()
    _post_provenance(
        job,
        engine="rpy2",
        agent_name="R",
        code_ref=composite_code_ref,
    )
    return {
        "status": "succeeded",
        "output_payload_digest": output_artifact.payload_digest,
    }


@shared_task(name="apps.orchestration.tasks.cancel_job_task")
def cancel_job_task(job_id: str) -> dict:
    from apps.orchestration.models import Job, ScientificAttempt
    from celery import current_app

    with transaction.atomic():
        job = Job.objects.select_for_update().filter(id=job_id).first()
        if job is None:
            return {"error": "missing"}
        if job.status in (Job.Status.SUCCEEDED, Job.Status.FAILED):
            return {"status": job.status}
        job.status = Job.Status.CANCELED
        job.output_publication = None
        job.output_publication_after = None
        job.save(update_fields=["status", "output_publication", "output_publication_after", "updated_at"])
    if job.celery_task_id:
        current_app.control.revoke(job.celery_task_id, terminate=False)
    runpod_metadata = job.kwargs_json.get("runpod") or {}
    remote_job_id = runpod_metadata.get("job_id")
    endpoint_id = runpod_metadata.get("endpoint_id") or _runpod_endpoint_id(job.operation)
    if job.operation in scientific.PAID_RUNPOD_OPERATIONS:
        pod_attempt = ScientificAttempt.objects.filter(
            job_id=job.id,
            placement=ScientificAttempt.Placement.POD,
            closed_at__isnull=True,
            terminated_at__isnull=True,
        ).first()
        if pod_attempt is not None:
            pod_attempts.mark_due(pod_attempt)
            if settings.OFFLOAD_EXECUTION_MODE == "runpod":
                try:
                    pod_attempts.reconcile(pod_attempt, _pod_client())
                except (RunpodPodApiError, RunpodPodConfigurationError) as exc:
                    _append_log(job, f"[RunPod] Pod cancel deferred: {exc}")
        attempt = ScientificAttempt.objects.filter(
            job_id=job.id, placement=ScientificAttempt.Placement.SERVERLESS,
        ).first()
        if attempt is not None:
            remote_job_id = attempt.provider_id
            endpoint_id = attempt.endpoint_id
    if remote_job_id and settings.OFFLOAD_EXECUTION_MODE == "runpod":
        try:
            _serverless_client(str(endpoint_id)).cancel(str(remote_job_id))
        except (RunpodApiError, RunpodConfigurationError) as exc:
            _append_log(job, f"[RunPod] remote cancel deferred: {exc}")
    job.status = Job.Status.CANCELED
    job.ended_at = dj_timezone.now()
    job.save(update_fields=["status", "ended_at", "logs", "updated_at"])
    return {"status": "canceled"}


@shared_task(name="apps.orchestration.tasks.re_run_job")
def re_run_job(job_id: str) -> dict:
    """Request dispatch again, leaving an owned durable execution alone."""
    from apps.orchestration.models import Job

    job = Job.objects.get(id=job_id)
    if job.dispatch_after is not None:
        if job.status == Job.Status.QUEUED:
            publish_offload(job.id, job.operation)
            job.refresh_from_db(fields=["status", "celery_task_id"])
        return {"job_id": job_id, "status": job.status, "celery_task_id": job.celery_task_id}

    with transaction.atomic():
        job = Job.objects.select_for_update().get(id=job_id)
        if job.operation == scientific.OPERATION and (
            scientific_attempts.has_attempt(job.id) or (job.kwargs_json.get("runpod") or {}).get("job_id")
        ):
            return {"job_id": str(job.id), "status": job.status, "celery_task_id": job.celery_task_id}
        job.status = Job.Status.QUEUED
        job.error = ""
        job.ended_at = None
        job.save(update_fields=["status", "error", "ended_at", "updated_at"])
    result = dispatch_offload.delay(str(job.id))
    job.celery_task_id = result.id or ""
    job.save(update_fields=["celery_task_id"])
    return {"job_id": str(job.id), "celery_task_id": job.celery_task_id}
