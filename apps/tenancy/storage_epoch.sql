-- Installed by manage.py storage_epoch on the independent registry cluster.
CREATE SCHEMA IF NOT EXISTS storage_epoch;
REVOKE ALL ON SCHEMA storage_epoch FROM PUBLIC;

CREATE TABLE IF NOT EXISTS storage_epoch.destination (
    instance_id uuid PRIMARY KEY,
    store_id uuid NOT NULL,
    catalog_binding text COLLATE "C" NOT NULL CHECK (catalog_binding ~ '^[0-9a-f]{64}$'),
    runtime_role name NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS storage_epoch.adoption (
    tenant_id uuid NOT NULL,
    database_id text COLLATE "C" NOT NULL CHECK (octet_length(database_id) BETWEEN 1 AND 128),
    environment_id uuid NOT NULL,
    epoch bigint NOT NULL CHECK (epoch > 0),
    instance_id uuid NOT NULL REFERENCES storage_epoch.destination(instance_id),
    reserve_id uuid NOT NULL,
    cut_ref_name text NOT NULL CHECK (cut_ref_name = 'main'),
    cut_revision bigint NOT NULL CHECK (cut_revision >= 0),
    cut_manifest bytea,
    active boolean NOT NULL DEFAULT false,
    PRIMARY KEY (tenant_id, database_id, environment_id),
    CHECK ((cut_revision = 0 AND cut_manifest IS NULL) OR
           (cut_revision > 0 AND cut_manifest IS NOT NULL AND octet_length(cut_manifest) = 32))
);
CREATE TABLE IF NOT EXISTS storage_epoch.receipt (
    tenant_id uuid NOT NULL,
    database_id text COLLATE "C" NOT NULL,
    environment_id uuid NOT NULL,
    operation_id uuid NOT NULL,
    payload_hash bytea NOT NULL CHECK (octet_length(payload_hash) = 32),
    action text NOT NULL CHECK (action IN ('reserve','activate')),
    epoch bigint NOT NULL CHECK (epoch > 0),
    instance_id uuid NOT NULL REFERENCES storage_epoch.destination(instance_id),
    fence_evidence bytea CHECK (octet_length(fence_evidence) = 32),
    CHECK ((action = 'activate') = (fence_evidence IS NOT NULL)),
    PRIMARY KEY (tenant_id, database_id, environment_id, operation_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_reservation_per_instance
    ON storage_epoch.receipt (tenant_id, database_id, environment_id, instance_id) WHERE action = 'reserve';

CREATE OR REPLACE FUNCTION storage_epoch.scope_lock(uuid, text, uuid) RETURNS bigint
    LANGUAGE sql STABLE STRICT PARALLEL SAFE SET search_path = pg_catalog AS
    $$ SELECT hashtextextended(json_build_array('theorem.storage-epoch.v1', $1, $2, $3)::text, 0) $$;
REVOKE ALL ON FUNCTION storage_epoch.scope_lock(uuid,text,uuid) FROM PUBLIC;

CREATE OR REPLACE VIEW storage_epoch.active_grant WITH (security_barrier=true) AS
    SELECT a.tenant_id, a.database_id, a.environment_id, d.store_id, d.instance_id, d.catalog_binding,
           a.epoch, a.cut_ref_name, a.cut_revision, a.cut_manifest
      FROM storage_epoch.adoption a JOIN storage_epoch.destination d USING (instance_id)
     WHERE a.active AND d.runtime_role = SESSION_USER;
