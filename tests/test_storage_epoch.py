"""Two-cluster operator qualification. Supply TLS DSNs for disposable loopback clusters."""
import hashlib
import json
import os
import subprocess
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


def fresh_database(stack, owner_dsn, prefix, *, isolated=False):
    admin = stack.enter_context(psycopg.connect(owner_dsn, autocommit=True))
    assert admin.info.host in ("127.0.0.1", "localhost", "::1"), "fixture needs disposable loopback clusters"
    name = f"{prefix}_{uuid4().hex}"
    database = sql.Identifier(name)
    admin.execute(sql.SQL("CREATE DATABASE {} ALLOW_CONNECTIONS {}").format(database, sql.Literal(not isolated)))
    stack.callback(admin.execute, sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
    if isolated:
        admin.execute(sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(database))
        admin.execute(sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS true").format(database))
    return make_conninfo(owner_dsn, dbname=name)


def backup_registry(dsn, path):
    subprocess.run(["pg_dump", "--format=custom", "--no-owner", "--file", str(path), "--dbname", dsn], check=True)
    with path.open("rb") as archive:
        assert archive.read(5) == b"PGDMP"


def restore_registry(stack, operator_dsn, path):
    dsn = fresh_database(stack, operator_dsn, "offline_registry", isolated=True)
    subprocess.run([
        "pg_restore", "--exit-on-error", "--single-transaction", "--no-owner",
        "--dbname", dsn, str(path),
    ], check=True)
    return dsn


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

    def command(action, obj=None, *, record=None):
        args = []
        if obj is not None:
            data.write_text(json.dumps(obj))
            args.extend(["--request", str(data)])
        if record is not None:
            args.extend(["--request", str(record)])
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
        stale_backup = tmp_path / "registry-epoch-one.dump"
        backup_registry(registry_url, stale_backup)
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
        reservation = {"action": "reserve", "epoch": 2, "request": b}
        assert json.loads(command("verify-restore", reservation))["epoch"] == 2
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
        accepted = json.loads(command("activate", next_grant))
        assert accepted["epoch"] == 2
        assert grants(readers[0]) == [] and grants(readers[1])[0][0] == 2
        independent = tmp_path / "operator-record"
        independent.mkdir(mode=0o700)
        latest = independent / "latest.json"
        retained = {"action": "activate", "epoch": accepted["epoch"], "request": next_grant}
        latest.write_text(json.dumps(retained))
        latest.chmod(0o600)
        current_backup = tmp_path / "registry-epoch-two.dump"
        backup_registry(registry_url, current_backup)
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

        # Each backup goes into a fresh database with runtime CONNECT blocked.
        # All writer instances stay offline even during the read-only role witness.
        previous_identity = {key: acceptance[key] for key in identity}
        latest_identity = {key: next_grant[key] for key in identity}
        monkeypatch.delenv("STORAGE_EPOCH_CATALOG_PROBE_DSN")
        for backup, current in [(stale_backup, False), (current_backup, True)]:
            recovery_dsn = restore_registry(stack, registry_base, backup)
            monkeypatch.setenv("STORAGE_EPOCH_REGISTRY_DSN", recovery_dsn)
            with psycopg.connect(recovery_dsn, autocommit=True) as recovery:
                assert recovery.pgconn.ssl_in_use
                roles = (first_base, second_base)
                for runtime in roles:
                    with pytest.raises(psycopg.OperationalError, match="permission denied for database"):
                        psycopg.connect(make_conninfo(runtime, dbname=recovery.info.dbname))
                assert json.loads(command("resolve", previous_identity))["epoch"] == 1
                state = json.loads(command("resolve", latest_identity))
                if current:
                    assert state["status"] == "accepted" and state["epoch"] == 2
                    with pytest.raises(CommandError, match="requires the latest protected decision record"):
                        command("verify-restore")
                    assert json.loads(command("verify-restore", record=latest)) == {
                        "status": "verified_offline_registry_state",
                        "operation_id": next_grant["operation_id"], "epoch": 2,
                    }
                    altered = dict(retained, request=dict(next_grant, cut_manifest="00" * 32))
                    with pytest.raises(CommandError, match="latest protected decision"):
                        command("verify-restore", altered)
                    with pytest.raises(CommandError, match="latest protected decision"):
                        command("verify-restore", reservation)
                else:
                    assert state == {"status": "absent"}
                    with pytest.raises(CommandError, match="latest protected decision"):
                        command("verify-restore", record=latest)

                # An isolated and explicitly read-only login samples what the
                # restored registry would claim if an old role were reconnected.
                database_name = sql.Identifier(recovery.info.dbname)
                if current:
                    probes = [(first_base, readers[0], []), (second_base, readers[1], [(2, b["instance_id"])])]
                else:
                    probes = [(first_base, readers[0], [(1, a["instance_id"])])]
                for runtime, login, expected in probes:
                    role_name = sql.Identifier(login.info.user)
                    recovery.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(database_name, role_name))
                    try:
                        with psycopg.connect(make_conninfo(runtime, dbname=recovery.info.dbname)) as witness:
                            witness.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED, READ ONLY")
                            witness.execute("SELECT pg_advisory_xact_lock_shared(storage_epoch.scope_lock(%s,%s,%s))",
                                            (tenant.id, database, environment))
                            observed = grants(witness)
                            assert witness.pgconn.ssl_in_use
                            assert [(epoch, str(instance)) for epoch, instance in observed] == expected
                    finally:
                        recovery.execute(sql.SQL("REVOKE CONNECT ON DATABASE {} FROM {}").format(database_name, role_name))
                    with pytest.raises(psycopg.OperationalError, match="permission denied for database"):
                        psycopg.connect(make_conninfo(runtime, dbname=recovery.info.dbname))
        print("registry restore: stale epoch 1 refused outside epoch 2; current epoch 2 verified; runtime probes read-only")
