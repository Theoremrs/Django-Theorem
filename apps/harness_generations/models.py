"""Durable experiment job and immutable content-addressed artifact models (HG-TR15, HG-A35..37)."""

from __future__ import annotations

import uuid

from django.db import models

from apps.tenancy.models import Tenant


class HarnessExperimentJob(models.Model):
    """Idempotent experiment job tracking exact launch/ack/publication transitions.

    Django NEVER mutates Theorem's active generation refs directly; it produces
    content-addressed candidate artifacts verified back by Theorem's native owner.
    """

    class Status(models.TextChoices):
        QUEUED = "queued", "Queued"
        LAUNCH_OUTCOME_UNKNOWN = "launch_outcome_unknown", "Launch Outcome Unknown"
        LAUNCHING = "launching", "Launching"
        LAUNCH_ACCEPTED_UNACKED = "launch_accepted_unacked", "Launch Accepted (Unacknowledged)"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        INCONCLUSIVE = "inconclusive", "Inconclusive"
        CANCELLED = "cancelled", "Cancelled"
        FAILED = "failed", "Failed"
        QUARANTINED = "quarantined", "Quarantined"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    tenant = models.ForeignKey(
        Tenant,
        on_delete=models.CASCADE,
        related_name="harness_experiment_jobs",
        db_column="tenant_id",
    )
    experiment_id = models.CharField(max_length=128, db_index=True)
    harness_id = models.CharField(max_length=128, db_index=True)
    idempotency_key = models.CharField(max_length=160)
    manifest_digest = models.CharField(max_length=128)
    incumbent_ordinal = models.PositiveBigIntegerField()
    incumbent_composition_digest = models.CharField(max_length=128)
    objective_json = models.JSONField(default=dict, blank=True)
    purpose = models.CharField(max_length=64, blank=True, default="")
    locality = models.CharField(max_length=64, blank=True, default="")
    objective_digest = models.CharField(max_length=128)
    local_inputs_json = models.JSONField(null=True, blank=True, editable=False)
    retired_local_inputs_sha256 = models.CharField(max_length=71, blank=True, default="", editable=False)
    pinned_source_digests_json = models.JSONField(default=dict, blank=True)
    evaluator_pin = models.CharField(max_length=160)
    optimizer_pin = models.CharField(max_length=160)
    budget_ceiling_units = models.FloatField()
    budget_spent_units = models.FloatField(null=True, blank=True)
    status = models.CharField(
        max_length=32, choices=Status.choices, default=Status.QUEUED
    )
    launch_claimed_at = models.DateTimeField(null=True, blank=True)
    launch_count = models.PositiveIntegerField(default=0)
    provider_launch_token = models.CharField(max_length=160, blank=True, default="")
    callback_tenant_id = models.CharField(max_length=160, blank=True, default="")
    callback_delivered_at = models.DateTimeField(null=True, blank=True)
    callback_retry_after = models.DateTimeField(null=True, blank=True)
    dispatch_retry_after = models.DateTimeField(null=True, blank=True)
    artifact_handle = models.CharField(max_length=160, blank=True, default="")
    artifact_sha256 = models.CharField(max_length=128, blank=True, default="")
    checkpoint_json = models.JSONField(default=dict, blank=True)
    violations_json = models.JSONField(default=list, blank=True)
    error_detail = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "control_harness_experiment_job"
        ordering = ["-created_at"]  # noqa: RUF012
        constraints = [  # noqa: RUF012
            models.UniqueConstraint(
                fields=["tenant", "idempotency_key"],
                name="control_hg_job_tenant_idempotency_uniq",
            ),
            models.UniqueConstraint(
                fields=["tenant", "experiment_id"],
                name="control_hg_job_tenant_experiment_uniq",
            ),
        ]

    def __str__(self) -> str:
        return f"HGJob[{self.experiment_id}:{self.status}:launches={self.launch_count}]"


class HarnessImmutableArtifact(models.Model):
    """Immutable content-addressed artifact stored for SHA-256 verified readback (HG-A35, HG-A37)."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    tenant = models.ForeignKey(
        Tenant,
        on_delete=models.CASCADE,
        related_name="harness_immutable_artifacts",
        db_column="tenant_id",
    )
    job = models.ForeignKey(
        HarnessExperimentJob,
        on_delete=models.CASCADE,
        related_name="artifacts",
        db_column="job_id",
    )
    handle = models.CharField(max_length=160, unique=True, db_index=True)
    sha256_digest = models.CharField(max_length=128)
    media_type = models.CharField(max_length=128, default="application/json")
    byte_length = models.PositiveBigIntegerField()
    payload_bytes = models.BinaryField()
    quarantined = models.BooleanField(default=False)
    quarantine_reason = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "control_harness_immutable_artifact"
        ordering = ["-created_at"]  # noqa: RUF012

    def __str__(self) -> str:
        return f"HGArtifact[{self.handle}:{self.sha256_digest[:18]}]"
