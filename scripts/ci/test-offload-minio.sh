#!/usr/bin/env bash
set +x
set -euo pipefail
umask 077

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
python_bin=${PYTHON:-python3}

# pytest-django creates and drops its test database on this PostgreSQL server.
"$python_bin" - <<'PY'
import os
from urllib.parse import urlsplit

import psycopg

dsn = os.environ.get("DATABASE_URL", "")
endpoint = urlsplit(dsn)
if (
    endpoint.scheme not in {"postgresql", "postgres"}
    or endpoint.hostname not in {"127.0.0.1", "::1"}
    or endpoint.port is None
    or endpoint.path != "/offload_fixture"
    or endpoint.username != "offload_fixture"
    or endpoint.query
    or endpoint.fragment
):
    raise SystemExit("Set DATABASE_URL to the disposable loopback offload_fixture database.")
with psycopg.connect(dsn, connect_timeout=5) as connection:
    version = connection.info.server_version
    if version // 10_000 != 16:
        raise SystemExit("The offload fixture requires PostgreSQL 16.")
    print(f"PostgreSQL {version // 10_000}.{version % 10_000}")
PY

fixture_dir=$(mktemp -d)
server_pid=
cleanup() {
    if [[ -n $server_pid ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    rm -rf -- "$fixture_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

fetch_binary() {
    local repository=$1 release=$2 asset=$3 expected=$4 output=$5
    if [[ -n ${THEOREM_TEST_MINIO_ASSET_DIR:-} ]]; then
        cp -- "$THEOREM_TEST_MINIO_ASSET_DIR/$asset" "$output"
    else
        curl --fail --silent --show-error --location --retry 3 \
            --connect-timeout 10 --max-time 180 --proto '=https' --proto-redir '=https' \
            "https://github.com/$repository/releases/download/$release/$asset" -o "$output"
    fi
    if ! printf '%s  %s\n' "$expected" "$output" | sha256sum --check --status; then
        printf 'SHA-256 verification failed for %s\n' "$asset" >&2
        return 1
    fi
    chmod 700 -- "$output"
}

minio_release=RELEASE.2025-09-07T16-13-09Z
mc_release=RELEASE.2025-08-13T08-35-41Z
fetch_binary minio/minio "$minio_release" "minio.linux-amd64.$minio_release" \
    7c5bd8512c6e966455b1d198209358b2d191c77a83ab377c4073281065fb855f "$fixture_dir/minio"
fetch_binary minio/mc "$mc_release" "mc.linux-amd64.$mc_release" \
    01f866e9c5f9b87c2b09116fa5d7c06695b106242d829a8bb32990c00312e891 "$fixture_dir/mc"
"$fixture_dir/minio" --version
"$fixture_dir/mc" --version

fixture_owner=offload-fixture-owner
fixture_reader=offload-fixture-reader
fixture_owner_secret=$("$python_bin" -c 'from secrets import token_hex; print(token_hex(24))')
fixture_reader_secret=$("$python_bin" -c 'from secrets import token_hex; print(token_hex(24))')
MINIO_ROOT_USER="$fixture_owner" MINIO_ROOT_PASSWORD="$fixture_owner_secret" MINIO_BROWSER=off \
    "$fixture_dir/minio" server --address 127.0.0.1:0 --console-address 127.0.0.1:0 \
    "$fixture_dir/data" >"$fixture_dir/server.log" 2>&1 &
server_pid=$!

endpoint=
for ((attempt = 0; attempt < 150; attempt++)); do
    kill -0 "$server_pid" 2>/dev/null || break
    endpoint=$(sed -nE 's,^API: (http://127\.0\.0\.1:[1-9][0-9]*).*,\1,p' "$fixture_dir/server.log")
    if [[ -n $endpoint ]] && curl --noproxy '*' --fail --silent --max-time 1 \
        "$endpoint/minio/health/ready" >/dev/null; then
        break
    fi
    endpoint=
    sleep 0.2
done
if [[ -z $endpoint ]]; then
    echo 'The disposable MinIO server did not become ready.' >&2
    exit 1
fi

cat >"$fixture_dir/download-policy.json" <<'JSON'
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["s3:GetObjectVersion"],
    "Resource": ["arn:aws:s3:::pc02-artifacts-*/tenants/*/sealed/offload/*"]
  }]
}
JSON

admin() {
    MC_HOST_fixture="http://$fixture_owner:$fixture_owner_secret@${endpoint#http://}" \
        "$fixture_dir/mc" --config-dir "$fixture_dir/mc-config" admin "$@" \
        >>"$fixture_dir/admin.log" 2>&1 || {
            echo 'Could not initialize the disposable MinIO download policy.' >&2
            return 1
        }
}
admin policy create fixture offload-version-reader "$fixture_dir/download-policy.json"
admin user add fixture "$fixture_reader" "$fixture_reader_secret"
admin policy attach fixture offload-version-reader --user "$fixture_reader"

# Keep fixture tenant creation and workers independent of local provider settings.
env -i PATH="$PATH" LC_ALL=C.UTF-8 DATABASE_URL="$DATABASE_URL" \
    FLY_API_TOKEN= SPRITES_TOKEN= RUNPOD_API_KEY= WORKOS_API_KEY= \
    AWS_EC2_METADATA_DISABLED=true CELERY_BROKER_URL=memory:// \
    THEOREM_TEST_MINIO_ENDPOINT="$endpoint" \
    THEOREM_TEST_MINIO_ACCESS_KEY="$fixture_owner" \
    THEOREM_TEST_MINIO_SECRET_KEY="$fixture_owner_secret" \
    THEOREM_TEST_MINIO_READER_KEY="$fixture_reader" \
    THEOREM_TEST_MINIO_READER_SECRET="$fixture_reader_secret" \
    "$python_bin" -m pytest --tb=short -q tests/test_offload_minio.py
