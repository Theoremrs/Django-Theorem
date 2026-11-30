"""Offload job records — control_job (D7)."""

from __future__ import annotations

import uuid

from django.db import models

from apps.tenancy.models import Tenant


class Job(models.Model):
    class Status(models.TextChoices):
        QUEUED = "queued", "Queued"
        RUNNING = "running", "Running"
        SUCCEEDED = "succeeded", "Succeeded"
        FAILED = "failed", "Failed"
        CANCELED = "canceled", "Canceled"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    tenant = models.ForeignKey(
        Tenant,
        on_delete=models.CASCADE,
        related_name="jobs",
        db_column="tenant_id",
        null=True,
        blank=True,
    )
    operation = models.CharField(max_length=255)
    operation_id = models.CharField(
        max_length=128,
        db_index=True,
        help_text="Tenant-scoped idempotency key from cache_key_for_operation",
    )
    status = models.CharField(max_length=32, choices=Status.choices, default=Status.QUEUED)
    celery_task_id = models.CharField(max_length=255, blank=True, default="")
    request_digest = models.CharField(max_length=128, blank=True, default="")
    # Null indicates a job created through an older or separate producer.
    dispatch_after = models.DateTimeField(null=True, blank=True)
    input_payload_digest = models.CharField(max_length=128, blank=True, default="")
    output_schema_json = models.TextField(blank=True, default="")
    output_artifact_key = models.CharField(max_length=512, blank=True, default="")
    output_publication = models.JSONField(null=True, blank=True)
    output_publication_after = models.DateTimeField(null=True, blank=True)
    output_artifact_version_id = models.CharField(max_length=1024, blank=True, default="")
    output_artifact_byte_length = models.PositiveBigIntegerField(null=True, blank=True)
    output_artifact_media_type = models.CharField(max_length=128, blank=True, default="")
    output_payload_digest = models.CharField(max_length=128, blank=True, default="")
    output_rows = models.IntegerField(null=True, blank=True)
    logs = models.TextField(blank=True, default="")
    error = models.TextField(blank=True, default="")
    error_code = models.CharField(
        max_length=64,
        blank=True,
        default="",
        help_text="Machine-readable failure reason a worker reported, e.g. environment_mismatch",
    )
    estimated_cost_usd = models.DecimalField(
        max_digits=14,
        decimal_places=6,
        null=True,
        blank=True,
        help_text="Upper bound charged against the budget at invoke time",
    )
    cost_usd = models.DecimalField(
        max_digits=14,
        decimal_places=6,
        null=True,
        blank=True,
        help_text="Settled charge from metered execution and the configured rate",
    )
    kwargs_json = models.JSONField(default=dict, blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    ended_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "control_job"
        ordering = ["-created_at"]
        indexes = [
            models.Index(
                fields=["dispatch_after", "id"],
                condition=models.Q(status="queued", dispatch_after__isnull=False),
                name="control_job_dispatch_due_idx",
            ),
            models.Index(
                fields=["output_publication_after", "id"],
                condition=models.Q(status="running", output_publication_after__isnull=False),
                name="control_job_publication_due",
            )
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["tenant", "operation_id"],
                name="control_job_tenant_operation_id_uniq",
            )
        ]

    def __str__(self) -> str:
        return f"{self.operation} [{self.status}] {self.operation_id[:12]}"


class ScientificBudgetGate(models.Model):
    """Lock row for admission against the shared scientific budget."""

    id = models.PositiveSmallIntegerField(primary_key=True)

    class Meta:
        db_table = "control_scientific_budget_gate"


class ScientificAttempt(models.Model):
    """One provider-create attempt and its financial disposition for a Job."""

    class Placement(models.TextChoices):
        POD = "pod", "Pod"
        SERVERLESS = "serverless", "Serverless"

    class Disposition(models.TextChoices):
        DECLINED = "provider_declined", "Declined before allocation"
        METERED = "metered", "Settled from provider meter"
        NO_ALLOCATION = "operator_no_allocation", "No allocation confirmed by operator"
        OPERATOR_METERED = "operator_metered", "Meter confirmed by operator"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    job = models.OneToOneField(Job, related_name="scientific_attempt", on_delete=models.CASCADE)
    placement = models.CharField(max_length=10, choices=Placement.choices, default=Placement.POD)
    endpoint_id = models.CharField(max_length=128, blank=True, default="")
    provider_id = models.CharField(max_length=128, blank=True, default="")
    quoted_hourly_usd = models.DecimalField(max_digits=14, decimal_places=6)
    quoted_per_second_usd = models.CharField(max_length=128, blank=True, default="")
    started_at = models.DateTimeField()
    reconcile_after = models.DateTimeField(db_index=True)
    provider_deadline = models.DateTimeField(null=True, blank=True)
    terminated_at = models.DateTimeField(null=True, blank=True)
    closed_at = models.DateTimeField(null=True, blank=True)
    disposition = models.CharField(max_length=24, choices=Disposition.choices, blank=True, default="")
    evidence_sha256 = models.CharField(max_length=64, blank=True, default="")

    class Meta:
        db_table = "control_scientific_pod_attempt"
        constraints = [
            models.UniqueConstraint(
                fields=["endpoint_id", "provider_id"],
                condition=models.Q(placement="serverless") & ~models.Q(provider_id=""),
                name="control_scientific_serverless_id_uniq",
            ),
        ]

    @property
    def provider_name(self) -> str:
        return f"theorem-scientific-{self.id.hex}"
