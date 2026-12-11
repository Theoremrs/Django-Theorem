"""Authenticated Django-Ninja HTTP API for Harness Generations 1.0 experiments (HG-TR15).

Matches Rust `rustyred-thg-server::harness_generations_api::DjangoExperimentClient`:
- `POST /api/v1/harness-generations/experiments/`
- `GET  /api/v1/harness-generations/experiments/{experiment_id}/`
- `POST /api/v1/harness-generations/experiments/{experiment_id}/cancel/`
- `GET  /api/v1/harness-generations/artifacts/{handle}/`
"""

from __future__ import annotations

import math
import re

from django.conf import settings
from django.db import IntegrityError, transaction
from django.http import HttpRequest, HttpResponse
from ninja import Router

from apps.harness_generations.contract import (
    CancelExperimentSchema,
    DETERMINISTIC_EVALUATOR,
    DETERMINISTIC_PIN,
    ErrorRefusalSchema,
    ExperimentJobHandleSchema,
    ExperimentSubmitSchema,
    sha256_prefixed,
    canonical_json_bytes,
)
from apps.harness_generations.local_inputs import prepare_local_inputs
from apps.harness_generations.models import (
    HarnessExperimentJob,
    HarnessImmutableArtifact,
)
from apps.harness_generations.tasks import enqueue_experiment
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
        launch_claimed=job.launch_claimed_at is not None,
        budget_spent_units=job.budget_spent_units,
        provider_launch_token=job.provider_launch_token or None,
        artifact_handle=job.artifact_handle or None,
        artifact_sha256=job.artifact_sha256 or None,
        violations=list(job.violations_json or []),
        error_detail=job.error_detail,
    )


def _validate_frozen_objective(body: ExperimentSubmitSchema) -> bool:
    objective = body.objective
    expected = {
        "tenant_id": body.tenant_id,
        "harness_id": body.harness_id,
        "objective_digest": body.objective_digest,
        "requested_purpose": body.purpose,
        "requested_locality": body.locality,
    }
    if any(objective.get(key) != value for key, value in expected.items()):
        return False
    authority_budget = objective.get("max_budget_units")
    try:
        if (
            type(authority_budget) not in (float, int)
            or not math.isfinite(authority_budget)
            or authority_budget < body.budget_ceiling_units
        ):
            return False
    except OverflowError:
        return False
    selected = objective.get("selected_experience_ids")
    if (
        not isinstance(selected, list)
        or any(not isinstance(item, str) for item in selected)
        or set(selected) != body.pinned_source_digests.keys()
        or any(not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", digest) for digest in body.pinned_source_digests.values())
    ):
        return False
    try:
        return len(canonical_json_bytes(objective)) <= 64 * 1024
    except (ValueError, RecursionError, UnicodeError):
        return False


def _same_local_inputs(job: HarnessExperimentJob, requested: dict | None) -> bool:
    if job.retired_local_inputs_sha256:
        return requested is not None and (
            sha256_prefixed(canonical_json_bytes(requested)) == job.retired_local_inputs_sha256
        )
    return job.local_inputs_json == requested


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

    if body.locality == "local_only" and not settings.HARNESS_EVOLUTION_LOCAL_DEPLOYMENT:
        return 403, ErrorRefusalSchema(
            code="locality_not_available",
            detail="this control plane is not registered as a local experiment lab",
        )
    if not _validate_frozen_objective(body):
        return 422, ErrorRefusalSchema(
            code="objective_mismatch",
            detail="frozen objective exceeds its bounds or does not match the experiment scope",
        )

    if body.local_inputs is not None:
        if (
            body.locality != "local_only" or body.purpose != "local_candidate_discovery"
            or body.optimizer_pin != DETERMINISTIC_PIN or body.evaluator_pin != DETERMINISTIC_EVALUATOR
            or not isinstance(body.objective.get("permitted_component_roles"), list)
            or "foreground" not in body.objective["permitted_component_roles"]
        ):
            return 403, ErrorRefusalSchema(
                code="local_inputs_not_authorized",
                detail="native inputs are limited to authorized local foreground discovery",
            )
        try:
            prepare_local_inputs(body.local_inputs, body.pinned_source_digests)
        except (ValueError, RecursionError):
            return 422, ErrorRefusalSchema(
                code="local_inputs_invalid",
                detail="local inputs are out of bounds or do not match the pinned terminal journals",
            )

    header_idem = request.headers.get("Idempotency-Key", "").strip()
    body_idem = body.idempotency_key.strip()
    if header_idem and body_idem and header_idem != body_idem:
        return 422, ErrorRefusalSchema(
            code="idempotency_key_mismatch",
            detail="header and manifest idempotency keys must match",
        )
    idem_key = header_idem or body_idem
    if not idem_key or len(idem_key) > 160:
        return 422, ErrorRefusalSchema(
            code="missing_idempotency_key",
            detail="idempotency_key must be between 1 and 160 characters",
        )

    fields = {
        "experiment_id": body.experiment_id,
        "harness_id": body.harness_id,
        "manifest_digest": body.manifest_digest,
        "incumbent_ordinal": body.incumbent_ordinal,
        "incumbent_composition_digest": body.incumbent_composition_digest,
        "objective_digest": body.objective_digest,
        "objective_json": body.objective,
        "purpose": body.purpose,
        "locality": body.locality,
        "pinned_source_digests_json": dict(body.pinned_source_digests),
        "local_inputs_json": body.local_inputs.model_dump() if body.local_inputs is not None else None,
        "evaluator_pin": body.evaluator_pin,
        "optimizer_pin": body.optimizer_pin,
        "budget_ceiling_units": body.budget_ceiling_units,
        "callback_tenant_id": body.tenant_id or principal.tenant.slug,
    }
    with transaction.atomic():
        try:
            job, created = HarnessExperimentJob.objects.get_or_create(
                tenant=principal.tenant, idempotency_key=idem_key, defaults=fields,
            )
        except IntegrityError:
            return 409, ErrorRefusalSchema(
                code="duplicate_experiment_id",
                detail=f"experiment `{body.experiment_id}` already exists for this tenant",
            )
        if not created and (
            any(
                getattr(job, key) != value for key, value in fields.items()
                if key not in {"objective_json", "local_inputs_json"}
            )
            or canonical_json_bytes(job.objective_json) != canonical_json_bytes(body.objective)
            or not _same_local_inputs(job, fields["local_inputs_json"])
        ):
            return 409, ErrorRefusalSchema(
                code="idempotency_conflict",
                detail="idempotency key already bound to a different frozen request",
            )
        if created:
            transaction.on_commit(lambda: enqueue_experiment(str(job.pk)), robust=True)
        return (201 if created else 200), _serialize_job(job)


@router.get(
    "/experiments/{experiment_id}/",
    response={200: ExperimentJobHandleSchema, 404: ErrorRefusalSchema},
)
def get_experiment(request: HttpRequest, experiment_id: str):
    principal = require_machine_key(request, scope=EVOLUTION_READ_SCOPE)
    job = HarnessExperimentJob.objects.defer("local_inputs_json").filter(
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
        _cancel_and_revoke(job, body.reason)
        return 200, _serialize_job(job)


def _cancel_and_revoke(job: HarnessExperimentJob, reason: str) -> None:
    # The caller holds the same row lock used by provider checkpoint and publication.
    status = HarnessExperimentJob.Status
    changes = []
    if job.status != status.CANCELLED:
        if (
            job.status == status.QUEUED and job.launch_claimed_at is None
            and job.launch_count == 0 and not job.provider_launch_token
            and job.budget_spent_units is None
        ):
            job.budget_spent_units = 0.0
            changes.append("budget_spent_units")
        job.status = status.CANCELLED
        job.error_detail = reason
        changes.extend(["status", "error_detail"])
    if job.local_inputs_json is not None:
        job.retired_local_inputs_sha256 = sha256_prefixed(canonical_json_bytes(job.local_inputs_json))
        job.local_inputs_json = None
        changes.extend(["retired_local_inputs_sha256", "local_inputs_json"])
    if job.checkpoint_json:
        job.checkpoint_json = {}
        changes.append("checkpoint_json")
    HarnessImmutableArtifact.objects.filter(job=job, quarantined=False).update(
        quarantined=True, quarantine_reason=reason,
    )
    if changes:
        job.save(update_fields=[*changes, "updated_at"])
    if job.launch_claimed_at and job.budget_spent_units is None:
        transaction.on_commit(lambda: enqueue_experiment(str(job.pk)), robust=True)


@router.get("/artifacts/{handle}/")
def read_artifact(request: HttpRequest, handle: str) -> HttpResponse:
    """Serve immutable artifact bytes after independent SHA-256 readback check (HG-A35, HG-A37)."""
    principal = require_machine_key(request, scope=EVOLUTION_READ_SCOPE)
    art = HarnessImmutableArtifact.objects.filter(
        tenant=principal.tenant,
        job__tenant=principal.tenant,
        job__status=HarnessExperimentJob.Status.COMPLETED,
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
    if actual_sha != art.sha256_digest or len(raw) != art.byte_length:
        return HttpResponse(
            '{"code":"artifact_corrupt","detail":"stored artifact bytes failed SHA-256 integrity check"}',
            status=422,
            content_type="application/json",
        )
    resp = HttpResponse(raw, status=200, content_type=art.media_type)
    resp["X-Artifact-Sha256"] = art.sha256_digest
    return resp
