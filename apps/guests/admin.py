from django.contrib import admin

from apps.guests.models import GuestClaim, GuestDailySpend, GuestReservation, GuestWorkspace


@admin.register(GuestWorkspace)
class GuestWorkspaceAdmin(admin.ModelAdmin):
    list_display = ("id", "state", "spent_micros", "held_micros", "budget_micros", "expires_at")
    list_filter = ("state",)
    # The credential digest is a lookup key for a bearer secret; keep it out of the page.
    exclude = ("credential_digest",)
    readonly_fields = ("tenant", "project", "epoch", "spent_micros", "held_micros", "budget_micros")


@admin.register(GuestReservation)
class GuestReservationAdmin(admin.ModelAdmin):
    list_display = ("run_key", "workspace", "state", "held_micros", "settled_micros", "day")
    list_filter = ("state",)


@admin.register(GuestDailySpend)
class GuestDailySpendAdmin(admin.ModelAdmin):
    list_display = ("day", "spent_micros", "held_micros", "workspaces_started")


@admin.register(GuestClaim)
class GuestClaimAdmin(admin.ModelAdmin):
    list_display = ("id", "workspace", "user", "account_tenant", "state", "completed_at")
    list_filter = ("state",)
