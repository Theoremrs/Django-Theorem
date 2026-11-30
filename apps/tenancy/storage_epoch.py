"""Operator authority for adopting a recovered, offline storage catalog."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from psycopg import sql


class EpochError(ValueError):
    pass


def binary_digest(value, field):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise EpochError(f"{field} requires a lowercase SHA-256 digest")
    return bytes.fromhex(value)


def _uuid(value):
    return UUID(str(value))


def _bigint(value):
    if type(value) is not int or not 0 <= value < 2**63:
        raise EpochError("expected a nonnegative PostgreSQL bigint")
    return value


@dataclass(frozen=True)
class Scope:
    tenant_id: UUID
    database_id: str
    environment_id: UUID

    @classmethod
    def parse(cls, obj):
        database = obj["database_id"]
        if not isinstance(database, str) or not 1 <= len(database.encode()) <= 128 or "\0" in database:
            raise EpochError("invalid database ID")
        return cls(_uuid(obj["tenant_id"]), database, _uuid(obj["environment_id"]))

    def params(self):
        return self.tenant_id, self.database_id, self.environment_id


COMMON = {"tenant_id", "database_id", "environment_id", "operation_id", "expected_epoch",
          "store_id", "instance_id", "runtime_role", "catalog_binding", "cut_ref_name",
          "cut_revision", "cut_manifest"}


def validate_request(action, obj):
    fields = COMMON | ({"reserve_id", "fence_evidence"} if action == "activate" else set())
    if action not in ("reserve", "activate") or not isinstance(obj, dict) or set(obj) != fields:
        raise EpochError("invalid epoch request fields")
    scope = Scope.parse(obj)
    for key in ("operation_id", "store_id", "instance_id", "tenant_id", "environment_id"):
        if str(_uuid(obj[key])) != obj[key]:
            raise EpochError(f"{key} requires its canonical UUID")
    if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", obj["runtime_role"]):
        raise EpochError("invalid registry login name")
    binary_digest(obj["catalog_binding"], "catalog_binding")
    rev = _bigint(obj["cut_revision"])
    if obj["cut_ref_name"] != "main" or (rev == 0) != (obj["cut_manifest"] is None):
        raise EpochError("invalid main-ref recovery cut")
    if rev:
        binary_digest(obj["cut_manifest"], "cut_manifest")
    _bigint(obj["expected_epoch"])
    if action == "activate":
        if str(_uuid(obj["reserve_id"])) != obj["reserve_id"]:
            raise EpochError("invalid reserve_id")
        binary_digest(obj["fence_evidence"], "fence_evidence")
    return scope


def system_id(conn):
    return conn.execute("SELECT system_identifier::text FROM pg_catalog.pg_control_system()").fetchone()[0]


def catalog_binding(conn, catalog_id):
    # The endpoint is taken from the established connection. Its independently
    # configured TLS trust must survive outside the catalog backup.
    info = conn.info
    fields = ("theorem.storage-catalog.v1", info.host.lower(), str(info.port), info.dbname, catalog_id)
    return hashlib.sha256(b"".join(field.encode() + b"\0" for field in fields)).hexdigest()


def independent_target(registry, catalog):
    source_id = system_id(catalog)
    if source_id == system_id(registry):
        raise EpochError("the registry and catalog must use independently restored PostgreSQL clusters")
    return catalog_binding(catalog, source_id)


def install(registry, catalog):
    independent_target(registry, catalog)
    registry.execute(Path(__file__).with_suffix(".sql").read_text())


def _scope_lock(registry, scope):
    registry.execute(
        "SELECT pg_advisory_xact_lock(storage_epoch.scope_lock(%s,%s,%s))", scope.params()
    )


def _request_digest(action, obj):
    return hashlib.sha256(json.dumps([action, obj], ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).digest()


def _destination(registry, obj):
    role = obj["runtime_role"]
    flags = registry.execute(
        """SELECT rolcanlogin AND NOT (rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication
                      OR rolbypassrls OR rolinherit)
                 AND NOT EXISTS (SELECT 1 FROM pg_auth_members WHERE member=r.oid)
                 AND NOT EXISTS (SELECT 1 FROM pg_database WHERE datname=current_database() AND datdba=r.oid)
                 AND NOT has_schema_privilege(r.oid,'storage_epoch','CREATE')
                 AND NOT EXISTS (
                     SELECT 1 FROM pg_class c JOIN pg_namespace n ON c.relnamespace=n.oid
                     WHERE n.nspname='storage_epoch' AND c.relkind IN ('r','v')
                       AND (c.relowner=r.oid OR has_table_privilege(r.oid,c.oid,
                          'INSERT,UPDATE,DELETE,TRUNCATE,TRIGGER,REFERENCES')))
           FROM pg_roles r WHERE rolname=%s""", (role,)
    ).fetchone()
    if flags != (True,):
        raise EpochError("a dedicated non-administrative NOINHERIT login is required")
    params = (_uuid(obj["instance_id"]), _uuid(obj["store_id"]), obj["catalog_binding"], role)
    registry.execute(
        """INSERT INTO storage_epoch.destination (instance_id,store_id,catalog_binding,runtime_role)
           VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING""", params
    )
    row = registry.execute(
        """SELECT instance_id,store_id,catalog_binding,runtime_role::text
           FROM storage_epoch.destination WHERE instance_id=%s""", params[:1]
    ).fetchone()
    if row != params:
        raise EpochError("the instance or registry credential is bound to a different destination")
    for grant in (
        "GRANT USAGE ON SCHEMA storage_epoch TO {}",
        "GRANT SELECT ON storage_epoch.active_grant TO {}",
        "GRANT EXECUTE ON FUNCTION storage_epoch.scope_lock(uuid,text,uuid) TO {}",
        "GRANT EXECUTE ON FUNCTION pg_catalog.pg_control_system() TO {}",
    ):
        registry.execute(sql.SQL(grant).format(sql.Identifier(role)))


def _verify_cut(catalog, scope, obj):
    # One statement observes a consistent local adoption floor and accepted head.
    row = catalog.execute(
        """SELECT epoch,revision,manifest_digest,coherent,single_ref
           FROM storage_epoch_probe.offline_cut_v1
           WHERE tenant_id=%s AND database_id=%s AND environment_id=%s AND ref_name='main'
           LIMIT 2""",
        (str(scope.tenant_id), scope.database_id, str(scope.environment_id)),
    ).fetchall()
    digest = bytes.fromhex(obj["cut_manifest"]) if obj["cut_manifest"] else None
    if row != [(obj["expected_epoch"], obj["cut_revision"], digest, True, True)]:
        raise EpochError("offline catalog authority or protected recovery cut differs")



def _preserve_source_cut(registry, scope, obj, current, open_source):
    if not current:
        return
    _, instance, _, active, revision, manifest = current
    requested = bytes.fromhex(obj["cut_manifest"]) if obj["cut_manifest"] else None
    if obj["cut_revision"] < revision or (obj["cut_revision"] == revision and requested != manifest):
        raise EpochError("reservation would discard the protected recovery cut")
    if not active:
        if (obj["cut_revision"], requested) != (revision, manifest):
            raise EpochError("an outstanding reservation must preserve its exact protected cut")
        return

    # A previous writer may have lost its COMMIT reply. Serialize with both
    # its registry grant and its local publication barrier before sampling the head.
    binding = registry.execute(
        "SELECT catalog_binding FROM storage_epoch.destination WHERE instance_id=%s", (instance,)
    ).fetchone()
    with open_source() as source, source.transaction():
        source.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        if binding != (independent_target(registry, source),):
            raise EpochError("source probe does not identify the active catalog destination")
        source.execute("SELECT storage_epoch_probe.lock_source_cut_v1(%s,%s,%s)",
                       (str(scope.tenant_id), scope.database_id, str(scope.environment_id)))
        _verify_cut(source, scope, obj)


def decide(registry, catalog, action, obj, authorize_placement, open_source):
    """Call inside an operator transaction; publish one idempotent decision."""
    scope = validate_request(action, obj)
    with registry.transaction():
        registry.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        params = scope.params()
        _scope_lock(registry, scope)
        digest = _request_digest(action, obj)
        operation = _uuid(obj["operation_id"])
        old = registry.execute(
            """SELECT payload_hash,epoch FROM storage_epoch.receipt
               WHERE tenant_id=%s AND database_id=%s AND environment_id=%s AND operation_id=%s""",
            (*params, operation),
        ).fetchone()
        if old:
            if old[0] != digest:
                raise EpochError("operation ID already accepted different inputs")
            return old[1]
        if independent_target(registry, catalog) != obj["catalog_binding"]:
            raise EpochError("catalog endpoint does not match the registered destination")
        authorize_placement(scope.tenant_id, _uuid(obj["store_id"]), action)
        row = registry.execute(
            """SELECT epoch,instance_id,reserve_id,active,cut_revision,cut_manifest
               FROM storage_epoch.adoption WHERE tenant_id=%s AND database_id=%s AND environment_id=%s""",
            params,
        ).fetchone()
        expected = obj["expected_epoch"]
        if expected != (row[0] if row else 0):
            raise EpochError("storage epoch has changed")
        if action == "reserve":
            _preserve_source_cut(registry, scope, obj, row, open_source)
        _destination(registry, obj)
        instance = _uuid(obj["instance_id"])
        manifest = bytes.fromhex(obj["cut_manifest"]) if obj["cut_manifest"] else None
        if action == "reserve":
            epoch = _bigint(expected + 1)
            registry.execute(
                """INSERT INTO storage_epoch.adoption (tenant_id,database_id,environment_id,epoch,
                       instance_id,reserve_id,cut_ref_name,cut_revision,cut_manifest,active)
                   VALUES (%s,%s,%s,%s,%s,%s,'main',%s,%s,false)
                   ON CONFLICT (tenant_id,database_id,environment_id) DO UPDATE SET
                       epoch=EXCLUDED.epoch,instance_id=EXCLUDED.instance_id,reserve_id=EXCLUDED.reserve_id,
                       cut_revision=EXCLUDED.cut_revision,cut_manifest=EXCLUDED.cut_manifest,active=false""",
                (*params, epoch, instance, operation, obj["cut_revision"], manifest),
            )
        else:
            epoch = expected
            if not row or row[1:] != (instance, _uuid(obj["reserve_id"]), False, obj["cut_revision"], manifest):
                raise EpochError("activation does not identify the outstanding reservation")
            _verify_cut(catalog, scope, obj)
            registry.execute("""UPDATE storage_epoch.adoption SET active=true
                    WHERE tenant_id=%s AND database_id=%s AND environment_id=%s""", params)
        registry.execute(
            """INSERT INTO storage_epoch.receipt (tenant_id,database_id,environment_id,operation_id,
                      payload_hash,action,epoch,instance_id,fence_evidence) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (*params, operation, digest, action, epoch, instance,
             bytes.fromhex(obj["fence_evidence"]) if action == "activate" else None),
        )
    return epoch


def resolve(registry, obj):
    if set(obj) != {"tenant_id", "database_id", "environment_id", "operation_id"}:
        raise EpochError("invalid resolution request")
    scope = Scope.parse(obj)
    with registry.transaction():
        registry.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        registry.execute(
            "SELECT pg_advisory_xact_lock_shared(storage_epoch.scope_lock(%s,%s,%s))", scope.params()
        )
        row = registry.execute(
            """SELECT action,epoch,encode(payload_hash,'hex') FROM storage_epoch.receipt
               WHERE tenant_id=%s AND database_id=%s AND environment_id=%s AND operation_id=%s""",
            (*scope.params(), _uuid(obj["operation_id"])),
        ).fetchone()
    if row is None:
        return {"status": "absent"}
    return {"status": "accepted", "action": row[0], "epoch": row[1], "request_digest": row[2]}


def verify_restore(registry, evidence):
    """Compare an offline registry with the latest independently retained decision."""
    if not isinstance(evidence, dict) or set(evidence) != {"action", "epoch", "request"}:
        raise EpochError("invalid registry recovery evidence fields")
    action = evidence["action"]
    obj = evidence["request"]
    scope = validate_request(action, obj)
    epoch = _bigint(evidence["epoch"])
    active = action == "activate"
    decided_epoch = _bigint(obj["expected_epoch"] + (0 if active else 1))
    if not epoch or epoch != decided_epoch:
        raise EpochError("recovery evidence epoch differs from the original decision")
    operation = _uuid(obj["operation_id"])
    expected = (
        epoch, _uuid(obj["instance_id"]), _uuid(obj["reserve_id"]) if active else operation,
        active, obj["cut_ref_name"], obj["cut_revision"],
        bytes.fromhex(obj["cut_manifest"]) if obj["cut_manifest"] else None,
        _uuid(obj["store_id"]), obj["catalog_binding"], obj["runtime_role"],
        action, epoch, _request_digest(action, obj),
        bytes.fromhex(obj["fence_evidence"]) if active else None,
    )
    with registry.transaction():
        registry.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED, READ ONLY")
        registry.execute(
            "SELECT pg_advisory_xact_lock_shared(storage_epoch.scope_lock(%s,%s,%s))",
            scope.params(),
        )
        row = registry.execute(
            """SELECT a.epoch,a.instance_id,a.reserve_id,a.active,a.cut_ref_name,a.cut_revision,
                      a.cut_manifest,d.store_id,d.catalog_binding,d.runtime_role::text,
                      r.action,r.epoch,r.payload_hash,r.fence_evidence
                 FROM storage_epoch.adoption a
                 JOIN storage_epoch.destination d USING (instance_id)
                 JOIN storage_epoch.receipt r
                   ON (r.tenant_id,r.database_id,r.environment_id,r.instance_id) =
                      (a.tenant_id,a.database_id,a.environment_id,a.instance_id)
                WHERE (a.tenant_id,a.database_id,a.environment_id,r.operation_id) = (%s,%s,%s,%s)""",
            (*scope.params(), operation),
        ).fetchone()
    if row != expected:
        raise EpochError("restored registry does not match the latest protected decision")
    return {"status": "verified_offline_registry_state", "operation_id": str(operation), "epoch": epoch}
