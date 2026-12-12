# Generated for SPEC-THEOREM-HARNESS-GENERATIONS-1.0 (`apps.harness_generations`).
# ruff: noqa: RUF012

from __future__ import annotations

import uuid

import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):
    initial = True

    dependencies = [
        ("tenancy", "0001_initial"),
    ]

    operations = [
        migrations.CreateModel(
            name="HarnessExperimentJob",
            fields=[
                (
                    "id",
                    models.UUIDField(
                        default=uuid.uuid4,
                        editable=False,
                        primary_key=True,
                        serialize=False,
                    ),
                ),
                ("experiment_id", models.CharField(db_index=True, max_length=128)),
                ("harness_id", models.CharField(db_index=True, max_length=128)),
                ("idempotency_key", models.CharField(max_length=160)),
                ("manifest_digest", models.CharField(max_length=128)),
                ("incumbent_ordinal", models.PositiveBigIntegerField()),
                ("incumbent_composition_digest", models.CharField(max_length=128)),
                ("objective_digest", models.CharField(max_length=128)),
                (
                    "pinned_source_digests_json",
                    models.JSONField(blank=True, default=dict),
                ),
                ("evaluator_pin", models.CharField(max_length=160)),
                ("optimizer_pin", models.CharField(max_length=160)),
                ("budget_ceiling_units", models.FloatField()),
                ("budget_spent_units", models.FloatField(default=0.0)),
                (
                    "status",
                    models.CharField(
                        choices=[
                            ("queued", "Queued"),
                            ("launching", "Launching"),
                            (
                                "launch_accepted_unacked",
                                "Launch Accepted (Unacknowledged)",
                            ),
                            ("running", "Running"),
                            ("completed", "Completed"),
                            ("inconclusive", "Inconclusive"),
                            ("cancelled", "Cancelled"),
                            ("failed", "Failed"),
                            ("quarantined", "Quarantined"),
                        ],
                        default="queued",
                        max_length=32,
                    ),
                ),
                ("launch_count", models.PositiveIntegerField(default=0)),
                (
                    "provider_launch_token",
                    models.CharField(blank=True, default="", max_length=160),
                ),
                (
                    "artifact_handle",
                    models.CharField(blank=True, default="", max_length=160),
                ),
                (
                    "artifact_sha256",
                    models.CharField(blank=True, default="", max_length=128),
                ),
                ("checkpoint_json", models.JSONField(blank=True, default=dict)),
                ("violations_json", models.JSONField(blank=True, default=list)),
                ("error_detail", models.TextField(blank=True, default="")),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
                (
                    "tenant",
                    models.ForeignKey(
                        db_column="tenant_id",
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="harness_experiment_jobs",
                        to="tenancy.tenant",
                    ),
                ),
            ],
            options={
                "db_table": "control_harness_experiment_job",
                "ordering": ["-created_at"],
            },
        ),
        migrations.AddConstraint(
            model_name="harnessexperimentjob",
            constraint=models.UniqueConstraint(
                fields=("tenant", "idempotency_key"),
                name="control_hg_job_tenant_idempotency_uniq",
            ),
        ),
        migrations.AddConstraint(
            model_name="harnessexperimentjob",
            constraint=models.UniqueConstraint(
                fields=("tenant", "experiment_id"),
                name="control_hg_job_tenant_experiment_uniq",
            ),
        ),
        migrations.CreateModel(
            name="HarnessImmutableArtifact",
            fields=[
                (
                    "id",
                    models.UUIDField(
                        default=uuid.uuid4,
                        editable=False,
                        primary_key=True,
                        serialize=False,
                    ),
                ),
                ("handle", models.CharField(db_index=True, max_length=160, unique=True)),
                ("sha256_digest", models.CharField(max_length=128)),
                (
                    "media_type",
                    models.CharField(default="application/json", max_length=128),
                ),
                ("byte_length", models.PositiveBigIntegerField()),
                ("payload_bytes", models.BinaryField()),
                ("quarantined", models.BooleanField(default=False)),
                ("quarantine_reason", models.TextField(blank=True, default="")),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                (
                    "job",
                    models.ForeignKey(
                        db_column="job_id",
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="artifacts",
                        to="harness_generations.harnessexperimentjob",
                    ),
                ),
                (
                    "tenant",
                    models.ForeignKey(
                        db_column="tenant_id",
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="harness_immutable_artifacts",
                        to="tenancy.tenant",
                    ),
                ),
            ],
            options={
                "db_table": "control_harness_immutable_artifact",
                "ordering": ["-created_at"],
            },
        ),
    ]
