"""Administer the independent storage epoch authority and reconcile decisions."""

import hashlib
import json
import os
from contextlib import contextmanager

import psycopg
from django.core.management.base import BaseCommand, CommandError
from django.db import connection, transaction

from apps.tenancy import storage_epoch as epochs
from apps.tenancy.models import StorePlacement


def document(path, limit):
    with open(path, "rb") as source:
        value = source.read(limit + 1)
    if len(value) > limit:
        raise epochs.EpochError("operator input exceeds its size budget")
    return value


@contextmanager
def connect(var):
    if not os.environ.get(var):
        raise epochs.EpochError(f"configure {var} for the operator")
    with psycopg.connect(os.environ[var], sslmode="verify-full", connect_timeout=5,
                         autocommit=True, options="-c statement_timeout=15000 -c lock_timeout=10000") as conn:
        if not conn.pgconn.ssl_in_use or not conn.info.host or not conn.info.dbname:
            raise epochs.EpochError("operator connections require a named database and verified TLS")
        yield conn


def placement(tenant, store, action):
    row = StorePlacement.objects.select_for_update().filter(tenant_id=tenant).first()
    if not row:
        raise epochs.EpochError("tenant has no registered store placement")
    if row.store_id == store and row.state == StorePlacement.State.SERVING:
        return
    permitted = [StorePlacement.State.DRAINING]
    if action == "reserve":
        permitted.append(StorePlacement.State.COPYING)
    if row.target_store_id != store or row.state not in permitted:
        raise epochs.EpochError("the destination is outside the current placement transition")


class Command(BaseCommand):
    help = "Administer an independent hosted storage epoch or verify an offline registry restore."

    def add_arguments(self, parser):
        parser.add_argument("action", choices=("install", "reserve", "activate", "resolve", "verify-restore"))
        parser.add_argument("--request", help="Bounded operator request JSON")
        parser.add_argument("--fence-evidence", help="Verified offline source fencing record for activation")

    def handle(self, *args, action, request, fence_evidence, **options):
        try:
            with connect("STORAGE_EPOCH_REGISTRY_DSN") as registry:
                if connection.vendor == "postgresql":
                    with connection.cursor() as cursor:
                        cursor.execute("SELECT system_identifier::text FROM pg_catalog.pg_control_system()")
                        control_id = cursor.fetchone()[0]
                    if control_id == epochs.system_id(registry):
                        raise epochs.EpochError("the registry cannot share the control-plane PostgreSQL cluster")
                if action == "resolve":
                    query = json.loads(document(request, 16384))
                    state = epochs.resolve(registry, query)
                    return json.dumps(state)
                if action == "verify-restore":
                    if not request:
                        raise epochs.EpochError("registry recovery requires the latest protected decision record")
                    evidence = json.loads(document(request, 16384))
                    return json.dumps(epochs.verify_restore(registry, evidence))
                with connect("STORAGE_EPOCH_CATALOG_PROBE_DSN") as catalog:
                    if action == "install":
                        epochs.install(registry, catalog)
                        return "Installed storage epoch registry"
                    obj = json.loads(document(request, 16384))
                    epochs.validate_request(action, obj)
                    if action == "activate":
                        if not fence_evidence:
                            raise epochs.EpochError("activation requires the offline source fencing record")
                        evidence = document(fence_evidence, 1024 * 1024)
                        if not evidence or hashlib.sha256(evidence).hexdigest() != obj["fence_evidence"]:
                            raise epochs.EpochError("source fencing record differs from its declared digest")
                    with transaction.atomic():
                        epoch = epochs.decide(
                            registry, catalog, action, obj, placement,
                            lambda: connect("STORAGE_EPOCH_SOURCE_PROBE_DSN"),
                        )
                    return json.dumps({"operation_id": obj["operation_id"], "action": action, "epoch": epoch})
        except (ValueError, OSError, TypeError, KeyError) as error:
            raise CommandError(str(error)) from error
        except psycopg.Error as error:
            # A lost COMMIT acknowledgement must not be reported as rejection.
            raise CommandError("registry or catalog operation failed; resolve the original operation ID") from error
