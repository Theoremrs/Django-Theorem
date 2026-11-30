import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("orchestration", "0006_job_dispatch")]

    operations = [
        migrations.RenameModel(old_name="ScientificPodAttempt", new_name="ScientificAttempt"),
        migrations.AlterField(
            model_name="scientificattempt",
            name="job",
            field=models.OneToOneField(
                on_delete=django.db.models.deletion.CASCADE,
                related_name="scientific_attempt",
                to="orchestration.job",
            ),
        ),
        migrations.AddField(
            model_name="scientificattempt",
            name="placement",
            field=models.CharField(
                choices=[("pod", "Pod"), ("serverless", "Serverless")], default="pod", max_length=10,
            ),
        ),
        migrations.AddField(
            model_name="scientificattempt",
            name="endpoint_id",
            field=models.CharField(blank=True, default="", max_length=128),
        ),
        migrations.AddField(
            model_name="scientificattempt",
            name="quoted_per_second_usd",
            field=models.CharField(blank=True, default="", max_length=128),
        ),
        migrations.AddField(
            model_name="scientificattempt",
            name="provider_deadline",
            field=models.DateTimeField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="scientificattempt",
            name="disposition",
            field=models.CharField(
                blank=True,
                choices=[
                    ("provider_declined", "Declined before allocation"),
                    ("metered", "Settled from provider meter"),
                    ("operator_no_allocation", "No allocation confirmed by operator"),
                    ("operator_metered", "Meter confirmed by operator"),
                ],
                default="",
                max_length=24,
            ),
        ),
        migrations.AddField(
            model_name="scientificattempt",
            name="evidence_sha256",
            field=models.CharField(blank=True, default="", max_length=64),
        ),
    ]
