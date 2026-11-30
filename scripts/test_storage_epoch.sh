#!/usr/bin/env bash
# Run as an unprivileged user with PostgreSQL server tools and the test dependencies on PATH.
set -euo pipefail
test "$(id -u)" != 0
umask 077
root=$(mktemp -d)
cleanup() {
  for cluster in registry catalog; do
    if test -s "$root/$cluster/postmaster.pid"; then pg_ctl -D "$root/$cluster" -m immediate -w stop >/dev/null; fi
  done
  rm -rf "$root"
}
trap cleanup EXIT
openssl req -x509 -newkey rsa:2048 -sha256 -nodes -days 1 -subj /CN=localhost \
  -addext 'subjectAltName=IP:127.0.0.1,DNS:localhost' -keyout "$root/tls.key" -out "$root/tls.crt" 2>/dev/null
openssl rand -hex 24 > "$root/password"
export PGPASSWORD
PGPASSWORD=$(cat "$root/password")
export PGSSLMODE=verify-full PGSSLROOTCERT="$root/tls.crt"
for cluster in registry catalog; do
  port=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
  initdb -D "$root/$cluster" -U fixture_admin --pwfile="$root/password" \
    --auth-local=trust --auth-host=scram-sha-256 --no-locale -E UTF8 >/dev/null
  pg_ctl -D "$root/$cluster" -l "$root/$cluster.log" -o "-k $root -h 127.0.0.1 -p $port -c ssl=on -c ssl_cert_file=$root/tls.crt -c ssl_key_file=$root/tls.key" -w start >/dev/null
  if test "$cluster" = registry; then
    registry_port=$port
  else
    catalog_port=$port
  fi
done
# The fixture roles exist only for these short-lived clusters. libpq supplies the password via PGPASSWORD.
export EPOCH_TEST_REGISTRY_ADMIN="host=127.0.0.1 port=$registry_port dbname=postgres user=fixture_admin"
export EPOCH_TEST_CATALOG_ADMIN="host=127.0.0.1 port=$catalog_port dbname=postgres user=fixture_admin"
export EPOCH_TEST_FIRST_RUNTIME="host=127.0.0.1 port=$registry_port dbname=postgres user=epoch_first"
export EPOCH_TEST_SECOND_RUNTIME="host=127.0.0.1 port=$registry_port dbname=postgres user=epoch_second"
python - <<'PY'
import os
import psycopg
from psycopg import sql
with psycopg.connect(os.environ["EPOCH_TEST_REGISTRY_ADMIN"]) as registry:
    for name in ("epoch_first", "epoch_second"):
        registry.execute(sql.SQL("CREATE ROLE {} LOGIN NOINHERIT PASSWORD {}")
                         .format(sql.Identifier(name), sql.Literal(os.environ["PGPASSWORD"])))
PY
python -m pytest -q --tb=short tests/test_storage_epoch.py
