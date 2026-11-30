from django.contrib import admin, messages
from django.db.models import Q

from .models import Job
from .tasks import re_run_job


@admin.register(Job)
class JobAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "operation",
        "operation_id",
        "status",
        "tenant",
        "created_at",
        "ended_at",
    )
    list_filter = ("status", "operation")
    search_fields = ("operation_id", "operation", "celery_task_id")
    raw_id_fields = ("tenant",)
    readonly_fields = (
        "created_at", "updated_at", "celery_task_id", "request_digest", "dispatch_after"
    )
    actions = ["re_run_job_action"]

    def get_readonly_fields(self, request, obj=None):
        if obj is not None and obj.dispatch_after is not None:
            return tuple(field.name for field in self.model._meta.concrete_fields)
        return self.readonly_fields

    @admin.action(description="Request offload dispatch")
    def re_run_job_action(self, request, queryset):
        eligible = queryset.filter(Q(dispatch_after__isnull=True) | Q(status=Job.Status.QUEUED))
        for job in eligible:
            re_run_job.delay(str(job.id))
        messages.success(request, f"Requested dispatch for {eligible.count()} job(s).")
