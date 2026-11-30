from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("orchestration", "0005_scientific_pod_attempts")]

    operations = [
        migrations.AddField(
            model_name="job",
            name="request_digest",
            field=models.CharField(blank=True, default="", max_length=128),
        ),
        migrations.AddField(
            model_name="job",
            name="dispatch_after",
            field=models.DateTimeField(blank=True, null=True),
        ),
        migrations.AddIndex(
            model_name="job",
            index=models.Index(
                fields=["dispatch_after", "id"],
                condition=models.Q(status="queued", dispatch_after__isnull=False),
                name="control_job_dispatch_due_idx",
            ),
        ),
    ]
