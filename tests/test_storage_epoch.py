"""Two-cluster operator qualification. Supply TLS DSNs for disposable loopback clusters."""
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from io import StringIO
from uuid import uuid4

import psycopg
import pytest
from django.core.management import call_command
from django.core.management.base import CommandError
from psycopg import sql
from psycopg.conninfo import make_conninfo

from apps.tenancy import storage_epoch as epoch
from apps.tenancy.models import Store, StorePlacement, Tenant


def fresh_database(stack, owner_dsn, prefix):
    admin = stack.enter_context(psycopg.connect(owner_dsn, autocommit=True))
    assert admin.info.host in ("127.0.0.1", "localhost", "::1"), "fixture needs disposable loopback clusters"
    name = f"{prefix}_{uuid4().hex}"
    admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    stack.callback(admin.execute, sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
    return make_conninfo(owner_dsn, dbname=name)


def synthetic_cut(conn, tenant, database, environment, revision, manifest, floor):
    # The public operator contract may be supplied by any compatible catalog.
    conn.execute("""CREATE SCHEMA storage_epoch_probe;
        CREATE TABLE storage_epoch_probe.fixture (
            tenant_id text, database_id text, environment_id text, ref_name text,
            epoch bigint, revision bigint, manifest_digest bytea, coherent boolean, single_ref boolean
        ); CREATE VIEW storage_epoch_probe.offline_cut_v1 AS SELECT * FROM storage_epoch_probe.fixture""")
    conn.execute("""CREATE FUNCTION storage_epoch_probe.lock_source_cut_v1(text,text,text)
        RETURNS void LANGUAGE plpgsql VOLATILE AS $$
          BEGIN PERFORM 1 FROM storage_epoch_probe.fixture
          WHERE tenant_id=$1 AND database_id=$2 AND environment_id=$3 FOR UPDATE;
          IF NOT FOUND THEN RAISE EXCEPTION 'fixture scope absent'; END IF; END
        $$""")
    conn.execute("INSERT INTO storage_epoch_probe.fixture VALUES (%s,%s,%s,'main',%s,%s,%s,true,true)",
                 (str(tenant), database, str(environment), floor, revision, manifest))


@pytest.mark.django_db(transaction=True)
def test_independent_epoch_survives_catalog_restore(tmp_path, monkeypatch):
    names = ("EPOCH_TEST_REGISTRY_ADMIN", "EPOCH_TEST_CATALOG_ADMIN",
             "EPOCH_TEST_FIRST_RUNTIME", "EPOCH_TEST_SECOND_RUNTIME")
    if not all(os.environ.get(key) for key in names):
        pytest.skip("requires two disposable TLS PostgreSQL clusters and separate destination logins")
    registry_base, catalog_base, first_base, second_base = (os.environ[key] for key in names)

    tenant = Tenant.objects.create(slug="epoch-test", display_name="Epoch fixture")
    source = Store.objects.create(slug="source", http_url="https://first.test", grpc_url="https://first.test")
    target = Store.objects.create(slug="target", http_url="https://second.test", grpc_url="https://second.test")
    place = StorePlacement.objects.create(tenant=tenant, store=source)
    database, environment = "algebra", uuid4()
    evidence = b"disposable source drained, writer transport and effects fenced"
    proof = tmp_path / "offline-fence"
    proof.write_bytes(evidence)
    data = tmp_path / "request.json"

    def command(action, obj=None):
        args = []
        if obj is not None:
            data.write_text(json.dumps(obj))
            args.extend(["--request", str(data)])
        if action == "activate":
            args.extend(["--fence-evidence", str(proof)])
        return call_command("storage_epoch", action, *args, stdout=StringIO())

    with ExitStack() as stack:
        registry_url = fresh_database(stack, registry_base, "registry")
        first_url = fresh_database(stack, catalog_base, "source")
        second_url = fresh_database(stack, catalog_base, "restored")
        conn = lambda url: stack.enter_context(psycopg.connect(url, autocommit=True))
        registry, old, restored = (conn(url) for url in (registry_url, first_url, second_url))
        readers = [conn(make_conninfo(base, dbname=registry.info.dbname)) for base in (first_base, second_base)]
        assert all(c.pgconn.ssl_in_use for c in [registry, old, restored, *readers])
        assert epoch.system_id(old) != epoch.system_id(registry)
        monkeypatch.setenv("STORAGE_EPOCH_REGISTRY_DSN", registry_url)
        monkeypatch.setenv("STORAGE_EPOCH_CATALOG_PROBE_DSN", registry_url)
        with pytest.raises(CommandError, match="independently restored"):
            command("install")
        monkeypatch.setenv("STORAGE_EPOCH_CATALOG_PROBE_DSN", first_url)
        command("install")
        command("install")
        protected = hashlib.sha256(b"accepted manifest").digest()
        for catalog in (old, restored):
            synthetic_cut(catalog, tenant.id, database, environment, 7, protected, 1)

        def request(catalog, store, reader, expected):
            return {"tenant_id": str(tenant.id), "database_id": database, "environment_id": str(environment),
                    "operation_id": str(uuid4()), "expected_epoch": expected, "store_id": str(store.id),
                    "instance_id": str(uuid4()), "runtime_role": reader.info.user,
                    "catalog_binding": epoch.catalog_binding(catalog, epoch.system_id(catalog)),
                    "cut_ref_name": "main", "cut_revision": 7, "cut_manifest": protected.hex()}

        def activate(reservation):
            return dict(reservation, expected_epoch=reservation["expected_epoch"]+1,
                        operation_id=str(uuid4()), reserve_id=reservation["operation_id"],
                        fence_evidence=hashlib.sha256(evidence).hexdigest())

        def grants(reader):
            return reader.execute("SELECT epoch, instance_id FROM storage_epoch.active_grant").fetchall()

        a = request(old, source, readers[0], 0)
        assert json.loads(command("reserve", a))["epoch"] == 1
        assert grants(readers[0]) == []
        acceptance = activate(a)
        assert json.loads(command("activate", acceptance))["epoch"] == 1
        assert grants(readers[0])[0][0] == 1
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            readers[0].execute("UPDATE storage_epoch.adoption SET active=false")
        with pytest.raises(CommandError, match="different inputs"):
            command("reserve", dict(a, expected_epoch=1))
        probe = {k: a[k] for k in ("tenant_id","database_id","environment_id","operation_id")}
        assert json.loads(command("resolve", probe))["status"] == "accepted"
        assert json.loads(command("resolve", dict(probe, operation_id=str(uuid4())))) == {"status": "absent"}

        place.begin_move(target)
        monkeypatch.setenv("STORAGE_EPOCH_CATALOG_PROBE_DSN", second_url)
        b = request(restored, target, readers[1], 1)
        monkeypatch.setenv("STORAGE_EPOCH_SOURCE_PROBE_DSN", second_url)
        with pytest.raises(CommandError, match="active catalog destination"):
            command("reserve", b)
        monkeypatch.setenv("STORAGE_EPOCH_SOURCE_PROBE_DSN", first_url)
        # A writer's live shared grant must serialize with the new reservation.
        entered = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            with readers[0].transaction():
                readers[0].execute("SELECT pg_advisory_xact_lock_shared(storage_epoch.scope_lock(%s,%s,%s))",
                                   (tenant.id, database, environment))
                def reserve():
                    with psycopg.connect(registry_url, autocommit=True, application_name="epoch_race") as r:
                        entered.set()
                        return epoch.decide(r, restored, "reserve", b, lambda *_: None, lambda: nullcontext(old))
                pending = pool.submit(reserve)
                assert entered.wait(5)
                deadline = time.monotonic() + 5
                while not registry.execute("""SELECT EXISTS(SELECT 1 FROM pg_stat_activity
                        WHERE datname=current_database() AND application_name='epoch_race'
                        AND wait_event_type='Lock')""").fetchone()[0]:
                    assert not pending.done() and time.monotonic() < deadline
                    time.sleep(0.02)
            assert pending.result(timeout=5) == 2
        assert grants(readers[0]) == [] and grants(readers[1]) == []
        assert json.loads(command("reserve", b))["epoch"] == 2
        different = dict(b, expected_epoch=2, cut_revision=8, operation_id=str(uuid4()))
        with pytest.raises(CommandError, match="outstanding reservation"):
            command("reserve", different)
        next_grant = activate(b)
        with pytest.raises(CommandError, match="placement transition"):
            command("activate", next_grant)
        place.drain()
        with pytest.raises(CommandError, match="recovery cut differs"):
            command("activate", next_grant)
        restored.execute("UPDATE storage_epoch_probe.fixture SET epoch=2")
        restored.execute("UPDATE storage_epoch_probe.fixture SET coherent=false")
        with pytest.raises(CommandError, match="recovery cut differs"):
            command("activate", next_grant)
        restored.execute("UPDATE storage_epoch_probe.fixture SET coherent=true")
        assert json.loads(command("activate", next_grant))["epoch"] == 2
        assert grants(readers[0]) == [] and grants(readers[1])[0][0] == 2
        # A lost response to the older decision resolves without restoring its grant.
        assert json.loads(command("activate", acceptance))["epoch"] == 1
        assert grants(readers[0]) == []

        # After the target has accepted another revision, a previous source
        # backup can no longer be the basis for a lossless return move.
        place.complete_move()
        place.begin_move(source)
        restored.execute("UPDATE storage_epoch_probe.fixture SET revision=8, manifest_digest=%s",
                         (hashlib.sha256(b"accepted after the move").digest(),))
        monkeypatch.setenv("STORAGE_EPOCH_CATALOG_PROBE_DSN", first_url)
        monkeypatch.setenv("STORAGE_EPOCH_SOURCE_PROBE_DSN", second_url)
        stale = request(old, source, readers[0], 2)
        with pytest.raises(CommandError, match="recovery cut differs"):
            command("reserve", stale)
        assert grants(readers[1])[0][0] == 2
        identity = {key: stale[key] for key in ("tenant_id", "database_id", "environment_id", "operation_id")}
        assert json.loads(command("resolve", identity)) == {"status": "absent"}
