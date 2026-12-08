"""Authenticated Django-Ninja HTTP API for Harness Generations 1.0 experiments (HG-TR15).

Matches Rust `rustyred-thg-server::harness_generations_api::DjangoExperimentClient`:
- `POST /api/v1/harness-generations/experiments/`
- `GET  /api/v1/harness-generations/experiments/{experiment_id}/`
- `POST /api/v1/harness-generations/experiments/{experiment_id}/cancel/`
- `GET  /api/v1/harness-generations/artifacts/{handle}/`
"""

from __future__ import annotations

from django.db import IntegrityError, transaction
from django.http import HttpRequest, HttpResponse
from ninja import Router

from apps.harness_generations.contract import (
    CancelExperimentSchema,
    ErrorRefusalSchema,
    ExperimentJobHandleSchema,
    ExperimentSubmitSchema,
    sha256_prefixed,
)
from apps.harness_generations.models import (
    HarnessExperimentJob,
    HarnessImmutableArtifact,
)
from apps.keys.auth import (
    EVOLUTION_CANCEL_SCOPE,
    EVOLUTION_READ_SCOPE,
    EVOLUTION_SUBMIT_SCOPE,
    require_machine_key,
)

router = Router(tags=["harness-generations"])


def _serialize_job(job: HarnessExperimentJob) -> ExperimentJobHandleSchema:
    return ExperimentJobHandleSchema(
        job_id=str(job.id),
        experiment_id=job.experiment_id,
        manifest_digest=job.manifest_digest,
        status=job.status,
        launch_count=job.launch_count,
        provider_launch_token=job.provider_launch_token or None,
        artifact_handle=job.artifact_handle or None,
        artifact_sha256=job.artifact_sha256 or None,
        violations=list(job.violations_json or []),
        error_detail=job.error_detail,
    )


@router.post(
    "/experiments/",
    response={
        200: ExperimentJobHandleSchema,
        201: ExperimentJobHandleSchema,
        403: ErrorRefusalSchema,
        409: ErrorRefusalSchema,
        422: ErrorRefusalSchema,
    },
)
def submit_experiment(request: HttpRequest, body: ExperimentSubmitSchema):
    principal = require_machine_key(request, scope=EVOLUTION_SUBMIT_SCOPE)
    if body.tenant_id and body.tenant_id != principal.tenant.slug and body.tenant_id != str(principal.tenant.id):
        return 403, ErrorRefusalSchema(
            code="tenant_mismatch",
            detail="manifest tenant_id does not match authenticated machine key tenant",
        )

    header_idem = request.headers.get("Idempotency-Key", "").strip()
    idem_key = header_idem or body.idempotency_key.strip()
    if not idem_key:
        return 422, ErrorRefusalSchema(
            code="missing_idempotency_key",
            detail="idempotency_key is required",
        )

    with transaction.atomic():
        existing = (
            HarnessExperimentJob.objects.select_for_update()
            .filter(tenant=principal.tenant, idempotency_key=idem_key)
            .first()
        )
        if existing is not None:
            if existing.manifest_digest != body.manifest_digest:
                return 409, ErrorRefusalSchema(
                    code="idempotency_conflict",
                    detail="idempotency key already bound to a different manifest digest",
                )
            return 200, _serialize_job(existing)

        try:
            job = HarnessExperimentJob.objects.create(
                tenant=principal.tenant,
                experiment_id=body.experiment_id,
                harness_id=body.harness_id,
                idempotency_key=idem_key,
                manifest_digest=body.manifest_digest,
                incumbent_ordinal=body.incumbent_ordinal,
                incumbent_composition_digest=body.incumbent_composition_digest,
                objective_digest=body.objective_digest,
                pinned_source_digests_json=dict(body.pinned_source_digests),
                evaluator_pin=body.evaluator_pin,
                optimizer_pin=body.optimizer_pin,
                budget_ceiling_units=body.budget_ceiling_units,
                status=HarnessExperimentJob.Status.QUEUED,
            )
        except IntegrityError:
            return 409, ErrorRefusalSchema(
                code="duplicate_experiment_id",
                detail=f"experiment `{body.experiment_id}` already exists for this tenant",
            )
        return 201, _serialize_job(job)


@router.get(
    "/experiments/{experiment_id}/",
    response={200: ExperimentJobHandleSchema, 404: ErrorRefusalSchema},
)
def get_experiment(request: HttpRequest, experiment_id: str):
    principal = require_machine_key(request, scope=EVOLUTION_READ_SCOPE)
    job = HarnessExperimentJob.objects.filter(
        tenant=principal.tenant,
        experiment_id=experiment_id,
    ).first()
    if job is None:
        return 404, ErrorRefusalSchema(
            code="experiment_not_found",
            detail=f"experiment `{experiment_id}` not found",
        )
    return 200, _serialize_job(job)


@router.post(
    "/experiments/{experiment_id}/cancel/",
    response={200: ExperimentJobHandleSchema, 404: ErrorRefusalSchema},
)
def cancel_experiment(
    request: HttpRequest,
    experiment_id: str,
    body: CancelExperimentSchema,
):
    principal = require_machine_key(request, scope=EVOLUTION_CANCEL_SCOPE)
    with transaction.atomic():
        job = (
            HarnessExperimentJob.objects.select_for_update()
            .filter(tenant=principal.tenant, experiment_id=experiment_id)
            .first()
        )
        if job is None:
            return 404, ErrorRefusalSchema(
                code="experiment_not_found",
                detail=f"experiment `{experiment_id}` not found",
            )
        if job.status not in {
            HarnessExperimentJob.Status.COMPLETED,
            HarnessExperimentJob.Status.CANCELLED,
        }:
            job.status = HarnessExperimentJob.Status.CANCELLED
            job.error_detail = body.reason
            job.save(update_fields=["status", "error_detail", "updated_at"])
        return 200, _serialize_job(job)


@router.get("/artifacts/{handle}/")
def read_artifact(request: HttpRequest, handle: str) -> HttpResponse:
    """Serve immutable artifact bytes after independent SHA-256 readback check (HG-A35, HG-A37)."""
    principal = require_machine_key(request, scope=EVOLUTION_READ_SCOPE)
    art = HarnessImmutableArtifact.objects.filter(
        tenant=principal.tenant,
        handle=handle,
    ).first()
    if art is None:
        return HttpResponse(
            '{"code":"artifact_not_found","detail":"artifact not found"}',
            status=404,
            content_type="application/json",
        )
    if art.quarantined:
        return HttpResponse(
            '{"code":"artifact_quarantined","detail":"artifact is quarantined and unavailable"}',
            status=403,
            content_type="application/json",
        )
    raw = bytes(art.payload_bytes)
    actual_sha = sha256_prefixed(raw)
    if actual_sha != art.sha256_digest:
        return HttpResponse(
            '{"code":"artifact_corrupt","detail":"stored artifact bytes failed SHA-256 integrity check"}',
            status=422,
            content_type="application/json",
        )
    resp = HttpResponse(raw, status=200, content_type=art.media_type)
    resp["X-Artifact-Sha256"] = art.sha256_digest
    return resp
