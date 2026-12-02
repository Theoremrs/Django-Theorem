"""Run the scientific Serverless claim boundary through disposable services."""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
from contextlib import ExitStack
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx
import psycopg
import pytest
import redis
from django.db import close_old_connections, connection

from apps.billing.models import Usage
from apps.keys.mint import mint_api_key
from apps.orchestration import scientific
from apps.orchestration.artifacts import GZIP_CONTENT_TYPE, sha256_digest
from apps.orchestration.models import Job, ScientificAttempt
from apps.tenancy.models import Tenant
from tests.test_offload_minio import minio_store  # noqa: F401, reused real bucket fixture


VALKEY_IMAGE = "valkey/valkey@sha256:9971099af41c36e887aabdfe22b80c0fe45df949163dfc9cb434febc57cfc3fc"
DISPATCH_TASK = "apps.orchestration.tasks.dispatch_admitted_offload"


def _until(description, check, *, seconds=20):
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        try:
            value = check()
            if value:
                return value
        except (httpx.TransportError, redis.ConnectionError):
            pass
        sleep(0.2)
    pytest.fail(f"timed out waiting for {description}", pytrace=False)


def _loopback_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _docker(*args):
    host = os.environ["THEOREM_TEST_OFFLOAD_DOCKER_HOST"]
    if not host.startswith("unix:///") or not Path(host.removeprefix("unix://")).is_socket():
        pytest.fail("the process check requires a local Docker Unix socket", pytrace=False)
    try:
        result = subprocess.run(["docker", "--host", host, *args], capture_output=True, text=True, timeout=90)
    except (OSError, subprocess.TimeoutExpired):
        pytest.fail(f"disposable Docker {args[0]} did not complete", pytrace=False)
    if result.returncode:
        pytest.fail(f"disposable Docker {args[0]} failed (exit {result.returncode})", pytrace=False)
    return result.stdout.strip()


def _stop(process, sig=signal.SIGTERM):
    if process.poll() is None:
        process.send_signal(sig)
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def _require(response, action):
    if response.status_code != 200:
        pytest.fail(f"{action} returned HTTP {response.status_code}", pytrace=False)
    return response


def _check_storage_url(url, endpoint):
    target = urlsplit(url)
    expected = urlsplit(endpoint)
    if (target.scheme, target.netloc) != (expected.scheme, expected.netloc):
        pytest.fail("the artifact transfer did not target disposable MinIO", pytrace=False)


def _test_database_dsn():
    source = urlsplit(os.environ["DATABASE_URL"])
    name = connection.settings_dict["NAME"]
    assert connection.vendor == "postgresql"
    assert re.fullmatch(r"test_offload_fixture_[0-9a-f]{32}", name)
    assert source.hostname in {"127.0.0.1", "::1"}
    assert source.path == "/offload_fixture" and source.username == "offload_fixture"
    return urlunsplit(source._replace(path=f"/{name}"))


@pytest.mark.django_db(transaction=True)
def test_real_broker_restarts_a_pre_attempt_serverless_job_and_preserves_unknown_ack(
    minio_store, settings, tmp_path, caplog,
):
    if os.environ.get("THEOREM_TEST_OFFLOAD_PROCESS") != "1":
        pytest.skip("run scripts/ci/test-offload-minio.sh --process for the disposable process check")
    repo = Path(__file__).resolve().parents[1]
    assert not (repo / ".env").exists(), "run in a checkout without local service settings"
    dsn = _test_database_dsn()
    caplog.set_level(logging.WARNING, logger="httpx")
    tenant = Tenant.objects.create(slug="disposable-serverless-process", display_name="Local qualification")
    auth = {"Authorization": f"Bearer {mint_api_key(tenant, scopes=['offload:*']).plaintext}"}
    provider_token = secrets.token_hex(24)
    received = []
    result_bytes = gzip.compress(b"disposable local worker result")
    operation = f"process-{uuid4().hex}"
    dropped_operation = f"{operation}-lost-ack"

    with ExitStack() as resources:
        http = resources.enter_context(httpx.Client(trust_env=False, timeout=5))

        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *_):
                return

            def reply(self, response):
                payload = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                assert self.path == "/local-scientific/run"
                assert self.headers["Authorization"] == f"Bearer {provider_token}"
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
                # Observe the Job and exact attempt on an independent connection
                # at the provider boundary, before acknowledging any allocation.
                with psycopg.connect(dsn) as database:
                    committed = database.execute(
                        "SELECT j.status, a.id::text, a.provider_id, j.cost_usd"
                        " FROM control_job j JOIN control_scientific_pod_attempt a ON a.job_id = j.id"
                        " WHERE j.operation_id = %s", (payload["operation_id"],),
                    ).fetchone()
                assert committed == ("running", payload["attempt_id"], "", None)
                received.append(payload["operation_id"])
                if payload["operation_id"] == dropped_operation:
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                output = payload["output"]
                _check_storage_url(output["write_url"], settings.ARTIFACT_S3_ENDPOINT_URL)
                _require(http.put(output["write_url"], content=result_bytes,
                                  headers={"Content-Type": output["content_type"]}), "worker PUT")
                self.reply({"id": "local-result", "status": "IN_QUEUE"})

            def do_GET(self):
                assert self.path == "/local-scientific/status/local-result"
                self.reply({
                    "id": "local-result", "status": "COMPLETED", "executionTime": 2500,
                    "output": {"output": {"payload_digest": sha256_digest(result_bytes), "bytes": len(result_bytes)}},
                })

        provider = resources.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Provider))
        Thread(target=provider.serve_forever, daemon=True).start()
        resources.callback(provider.shutdown)
        provider_url = f"http://127.0.0.1:{provider.server_port}"

        broker_port = _loopback_port()
        broker_secret = secrets.token_hex(24)
        broker_container = _docker(
            "run", "-d", "--name", f"theorem-offload-process-{uuid4().hex}",
            "-p", f"127.0.0.1:{broker_port}:6379", VALKEY_IMAGE,
            "valkey-server", "--appendonly", "no", "--save", "", "--requirepass", broker_secret,
        )
        resources.callback(_docker, "rm", "-fv", broker_container)
        broker_url = f"redis://:{broker_secret}@127.0.0.1:{broker_port}/0"
        broker = resources.enter_context(redis.Redis.from_url(broker_url))
        _until("Valkey startup", broker.ping)

        web_address = f"127.0.0.1:{_loopback_port()}"
        api = f"http://{web_address}/internal/offload"
        process_env = {
            "PATH": os.environ["PATH"], "LC_ALL": "C.UTF-8", "PYTHONUNBUFFERED": "1",
            "DJANGO_SETTINGS_MODULE": "theorem_control.settings", "SECRET_KEY": secrets.token_hex(24),
            "DEBUG": "true", "ALLOWED_HOSTS": "127.0.0.1", "DATABASE_URL": dsn,
            "VALKEY_URL": broker_url, "FRONT_VALKEY_URL": "", "CELERY_TASK_ALWAYS_EAGER": "false",
            "AWS_EC2_METADATA_DISABLED": "true", "OFFLOAD_EXECUTION_MODE": "runpod",
            "RUNPOD_API_BASE": provider_url, "RUNPOD_PODS_API_BASE": provider_url,
            "RUNPOD_API_KEY": provider_token, "RUNPOD_SCIENTIFIC_ENDPOINT_ID": "local-scientific",
            "RUNPOD_SCIENTIFIC_IMAGE_DIGEST": "local-test-image", "RUNPOD_REQUEST_TIMEOUT_SECONDS": "3",
            "RUNPOD_SCIENTIFIC_PRICE_PER_SECOND_USD": "0.0004", "RUNPOD_POLL_INTERVAL_SECONDS": "0.1",
            "THEOREM_API_BASE": "", "THEOREM_MACHINE_KEY": "", "ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS": "true",
            "ARTIFACT_PRESIGN_SECONDS": "1800",
        }
        for name in (
            "ARTIFACT_S3_ENDPOINT_URL", "ARTIFACT_S3_BUCKET", "ARTIFACT_S3_REGION",
            "ARTIFACT_S3_ACCESS_KEY_ID", "ARTIFACT_S3_SECRET_ACCESS_KEY",
            "ARTIFACT_DOWNLOAD_S3_ACCESS_KEY_ID", "ARTIFACT_DOWNLOAD_S3_SECRET_ACCESS_KEY",
        ):
            process_env[name] = getattr(settings, name)

        def spawn(label, *command):
            # Logs stay in the shell runner's disposable directory. Assertions
            # never print a subprocess log, request or presigned URL.
            with (tmp_path / f"{label}.log").open("wb") as log:
                process = subprocess.Popen([sys.executable, *command], cwd=repo, env=process_env,
                                           stdout=log, stderr=subprocess.STDOUT)
            resources.callback(_stop, process)
            return process

        def worker(label):
            process = spawn(label, "-m", "celery", "-A", "theorem_control", "worker",
                            "-l", "INFO", "--pool=solo", "-Q", "celery", "-n", f"{label}-{tenant.id}@localhost")
            _until("Celery worker readiness", lambda: " ready." in (tmp_path / f"{label}.log").read_text(), seconds=30)
            return process

        def state(job_id):
            return _require(http.get(f"{api}/{job_id}", headers=auth), "Job read").json()

        def deliver_duplicate(job_id):
            task_id = str(uuid4())
            publish = spawn(
                "duplicate-publish", "-c",
                "import django, sys; django.setup(); "
                "from apps.orchestration.tasks import dispatch_admitted_offload; "
                "dispatch_admitted_offload.apply_async(args=[sys.argv[1]], task_id=sys.argv[2], queue='celery')",
                job_id, task_id,
            )
            _until("the duplicate producer to exit", lambda: publish.poll() is not None)
            assert publish.returncode == 0
            completed = f"Task {DISPATCH_TASK}[{task_id}] succeeded"
            _until("the recovery worker to consume duplicate delivery",
                   lambda: completed in (tmp_path / "recovery-worker.log").read_text())

        def debit():
            usage = Usage.objects.filter(tenant=tenant).first()
            return usage.counters["credit_usd_micros"] if usage else 0

        spawn("web", "manage.py", "runserver", web_address, "--noreload")
        _until("Django HTTP readiness", lambda: http.get(f"{api}/{uuid4()}", headers=auth).status_code == 404)
        bundle = gzip.compress(b"disposable local input")
        digest = sha256_digest(bundle)
        upload = _require(http.post(f"{api}/content-upload", headers=auth, json={
            "content_type": GZIP_CONTENT_TYPE, "payload_digest": digest, "bytes": len(bundle),
        }), "upload grant").json()
        _check_storage_url(upload["upload_url"], settings.ARTIFACT_S3_ENDPOINT_URL)
        _require(http.put(upload["upload_url"], content=bundle, headers=upload["required_headers"]), "input PUT")
        request = {
            "operation": "scientific_python.run", "operation_id": operation,
            "input": {"artifact_key": upload["artifact_key"], "payload_digest": digest},
            "params": {
                "python": "3.13", "lock_digest": "sha256:" + "a" * 64,
                "resources": {"placement": "serverless", "timeout_seconds": 30},
                "budget": {"max_usd": 1.0},
            },
        }

        def admit(body):
            return _require(http.post(f"{api}/invoke", headers=auth, json=body), "Job admission").json()

        job_id = admit(request)["job_id"]
        with psycopg.connect(dsn) as blocker, psycopg.connect(dsn, autocommit=True) as monitor:
            blocker.execute("LOCK TABLE control_scientific_pod_attempt IN ACCESS EXCLUSIVE MODE")
            first_worker = worker("initial-worker")
            _until("worker blocked before recording an attempt", lambda: monitor.execute(
                "SELECT pid FROM pg_stat_activity WHERE datname = current_database()"
                " AND wait_event_type = 'Lock' AND query LIKE '%control_scientific_pod_attempt%'"
            ).fetchone())
            job = Job.objects.get(pk=job_id)
            assert job.status == Job.Status.QUEUED and job.started_at is None
            _stop(first_worker, signal.SIGKILL)
            assert first_worker.returncode == -signal.SIGKILL
        assert not ScientificAttempt.objects.filter(job_id=job_id).exists()
        assert received == [] and debit() == 0
        assert scientific.reserved_usd(tenant.id) == Decimal("0.012000")

        initial_task_id = Job.objects.get(pk=job_id).celery_task_id
        original_broker = broker.info("server")["run_id"]
        _docker("restart", "--time", "1", broker_container)
        _until("the restarted Valkey process", broker.ping)
        assert broker.info("server")["run_id"] != original_broker
        worker("recovery-worker")
        # Postpone replay admission until after Beat recovers the job so Beat's
        # sweep_offload_dispatch is unambiguously proved as the recovery producer.
        spawn("beat", "-m", "celery", "-A", "theorem_control", "beat", "-l", "INFO",
              "--schedule", str(tmp_path / "beat-schedule"), "--pidfile", str(tmp_path / "beat.pid"))
        _until("Beat recovery of the original Job", lambda: state(job_id)["status"] == "succeeded", seconds=110)
        assert "Sending due task offload-dispatch" in (tmp_path / "beat.log").read_text()
        recovery_log = (tmp_path / "recovery-worker.log").read_text()
        recovered_task_id = Job.objects.get(pk=job_id).celery_task_id
        assert recovered_task_id != initial_task_id
        assert f"sweep_offload_dispatch recovered job={job_id}" in recovery_log
        assert f"Task {DISPATCH_TASK}[{recovered_task_id}] succeeded" in recovery_log
        replay = admit(request)
        assert replay["job_id"] == job_id and replay["reused"] and replay["status"] == "succeeded"
        changed = {**request, "params": {**request["params"], "budget": {"max_usd": 2.0}}}
        assert http.post(f"{api}/invoke", headers=auth, json=changed).status_code == 409
        accepted = state(job_id)
        download = accepted["output"]["download_url"]
        _check_storage_url(download, settings.ARTIFACT_S3_ENDPOINT_URL)
        assert _require(http.get(download), "result download").content == result_bytes
        assert accepted["provider_disposition"] == ScientificAttempt.Disposition.METERED
        assert ScientificAttempt.objects.get(job_id=job_id).provider_id == "local-result"
        deliver_duplicate(job_id)
        assert state(job_id)["status"] == "succeeded"
        assert received == [operation] and debit() == 1000
        assert scientific.reserved_usd(tenant.id) == 0

        unknown = admit({**request, "operation_id": dropped_operation})["job_id"]
        _until("the lost-ack classification", lambda: state(unknown)["error_code"] == "serverless_submit_outcome_unknown")
        attempt = ScientificAttempt.objects.get(job_id=unknown)
        assert attempt.provider_id == "" and attempt.closed_at is None
        assert state(unknown)["provider_cost_pending"]
        deliver_duplicate(unknown)
        assert state(unknown)["status"] == "failed"
        assert received == [operation, dropped_operation] and debit() == 1000
        assert scientific.reserved_usd(tenant.id) == Decimal("0.012000")
        close_old_connections()
