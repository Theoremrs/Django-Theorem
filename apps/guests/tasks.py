"""Scheduled guest cleanup."""

from __future__ import annotations

from celery import shared_task

from apps.guests.service import expire_due


@shared_task(name="apps.guests.tasks.expire_guest_workspaces")
def expire_guest_workspaces() -> int:
    """Expire unclaimed guest workspaces past their TTL.

    Runs even while guests are switched off, so turning them off never strands
    a workspace's credential or held money. It reads no policy limit.
    """
    return expire_due()

