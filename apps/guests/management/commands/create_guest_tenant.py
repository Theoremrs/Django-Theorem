"""Create the dedicated guest tenant, and optionally its machine key.

    manage.py create_guest_tenant <slug> [--mint-key]

The tenant is an ordinary ``control_tenant`` row that holds every guest
workspace as a project; it never gets a member. Give it a store with the
existing ``provision_tenant_store`` command, then set ``GUEST_TENANT_SLUG``.
``--mint-key`` mints the ``guest:admit`` key the UI and Rust servers use and
prints it once; store it as a secret, it cannot be shown again.
"""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from apps.keys.auth import GUEST_ADMIT_SCOPE
from apps.keys.mint import mint_api_key
from apps.tenancy.models import Tenant


class Command(BaseCommand):
    help = "Create the dedicated guest tenant (idempotent)."

    def add_arguments(self, parser):
        parser.add_argument("slug")
        parser.add_argument("--mint-key", action="store_true")

    def handle(self, *args, slug: str, mint_key: bool, **options):
        tenant, created = Tenant.objects.get_or_create(
            slug=slug, defaults={"display_name": "Guests"}
        )
        if tenant.memberships.exists():
            raise CommandError(f"{slug} has members; the guest tenant must have none")
        self.stdout.write(f"{'created' if created else 'found'} guest tenant {tenant.slug}")
        if mint_key:
            minted = mint_api_key(tenant, scopes=[GUEST_ADMIT_SCOPE], label="guest admission")
            self.stdout.write(f"guest:admit key (shown once): {minted.plaintext}")
