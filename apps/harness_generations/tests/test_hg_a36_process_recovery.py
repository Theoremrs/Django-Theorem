"""HG-A36 qualification against real worker and AOF broker processes."""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest
import redis
from celery import Celery
from django.db import connection
from django.test import Client, override_settings

from apps.harness_generations.contract import sha256_prefixed
from apps.harness_generations.tests.test_hg_a36_worker_crash import _create_job
from apps.keys.auth import EVOLUTION_WILDCARD_SCOPE
from apps.keys.mint import mint_api_key
from apps.tenancy.models import Tenant

pytestmark = [
    pytest.mark.django_db(transaction=True),
    pytest.mark.skipif(os.environ.get("THEOREM_RUN_HG_A36_PROCESS") != "1", reason="real process witness is opt-in"),
]
RUN = "apps.harness_generations.tasks.run_experiment"
SWEEP = "apps.harness_generations.tasks.sweep_experiments"
RESULT = b'{"candidate":"controlled-provider-result"}'


def _eventually(condition, *, description):
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.05)
    pytest.fail(f"timed out waiting for {description}")


def _wait_ready(client):
    try:
        return client.ping()
    except redis.RedisError:
        return False


class Processes:
    def __init__(self, root, server, db_name):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.root = root
        self.server = server
        self.url = f"redis://127.0.0.1:{self.port}/0"
        self.queue = f"harness.a36.{uuid4()}"
        self.client = redis.Redis.from_url(self.url, socket_connect_timeout=0.5, socket_timeout=0.5)
        self.sender = Celery("process-test", broker=self.url, fixups=[])
        self.processes = []
        workspace = Path(__file__).resolve().parents[3]
        self.env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(root), str(workspace)]),
            "DJANGO_SETTINGS_MODULE": "hg_a36_process_settings",
            "HG_A36_TEST_DATABASE": db_name,
            "HG_A36_TEST_QUEUE": self.queue,
            "HG_A36_PROVIDER_DIR": str(root),
            "VALKEY_URL": self.url,
            "FLY_API_TOKEN": "",
            "SPRITES_TOKEN": "",
            "PYTHONUNBUFFERED": "1",
        }
        (root / "hg_a36_process_settings.py").write_text("""
import os
from theorem_control.settings import *
DATABASES["default"]["NAME"] = os.environ["HG_A36_TEST_DATABASE"]
CELERY_TASK_ALWAYS_EAGER = False
CELERY_TASK_DEFAULT_QUEUE = os.environ["HG_A36_TEST_QUEUE"]
CELERY_TASK_ROUTES = {}
CELERY_BROKER_TRANSPORT_OPTIONS = {"visibility_timeout": 2}
HARNESS_EVOLUTION_PROVIDER_FACTORY = "apps.harness_generations.tests.a36_process_provider.controlled_provider"
HARNESS_EVOLUTION_PROFILE_DIR = ""
HARNESS_EVOLUTION_LOCAL_DEPLOYMENT = False
HARNESS_EVOLUTION_CALLBACKS = {}
""")

    def spawn(self, label, args):
        with (self.root / f"{label}.log").open("ab") as log:
            proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=self.env)
        self.processes.append(proc)
        return proc

    def broker(self):
        process = self.spawn("broker", [
            self.server, "--bind", "127.0.0.1", "--port", str(self.port),
            "--dir", str(self.root), "--save", "", "--appendonly", "yes", "--appendfsync", "always",
        ])
        _eventually(lambda: _wait_ready(self.client), description="the isolated AOF broker")
        assert process.poll() is None
        return process

    def worker(self):
        return self.spawn("worker", [
            sys.executable, "-m", "celery", "-A", "theorem_control", "worker",
            "--pool=solo", "-Q", self.queue, "-l", "INFO", "--without-gossip", "--without-mingle",
        ])

    def send(self, task, *args):
        self.sender.send_task(task, args=args, queue=self.queue, retry=False)

    @staticmethod
    def crash(process):
        assert process.poll() is None
        process.kill()
        assert process.wait(timeout=10) == -signal.SIGKILL

    def close(self):
        for process in reversed(self.processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        self.sender.close()
        self.client.close()


@pytest.fixture
def isolated_processes(tmp_path):
    server = os.environ.get("HG_A36_BROKER_SERVER") or shutil.which("valkey-server") or shutil.which("redis-server")
    assert server, "set HG_A36_BROKER_SERVER to an installed Valkey or Redis binary"
    db = connection.settings_dict
    assert connection.vendor == "postgresql" and db["HOST"] in {"127.0.0.1", "::1"}, "use disposable loopback PostgreSQL"
    assert db["NAME"].startswith("test_"), "use the pytest-created test database, not an application database"
    fixture = Processes(tmp_path, server, db["NAME"])
    try:
        yield fixture
    finally:
        fixture.close()


@pytest.mark.parametrize("phase,cancel", [
    ("before_launch", False),
    ("lost_ack", False),
    ("lost_ack", True),
    ("before_publication", False),
])
@override_settings(ROOT_URLCONF="apps.harness_generations.urls", HARNESS_EVOLUTION_PROVIDER_FACTORY="",
                   HARNESS_EVOLUTION_PROFILE_DIR="", HARNESS_EVOLUTION_LOCAL_DEPLOYMENT=False)
def test_worker_process_and_broker_crashes_reconcile_without_relaunch(isolated_processes, phase, cancel):
    processes = isolated_processes
    tenant = Tenant.objects.create(slug="a36-process", display_name="Process crash witness")
    job = _create_job(tenant, phase)
    job_id = str(job.pk)
    stage = processes.root / f"{job_id}.{phase}.arm"
    stage.touch()

    broker = processes.broker()
    worker = processes.worker()
    processes.send(RUN, job_id)
    _eventually(lambda: stage.with_suffix(".entered").exists(), description=phase)
    processes.crash(worker)

    def status():
        job.refresh_from_db()
        return job.status

    assert status() == {
        "before_launch": "queued",
        "lost_ack": "launch_outcome_unknown",
        "before_publication": "launch_accepted_unacked",
    }[phase]
    assert not job.artifact_handle and job.artifacts.count() == 0
    ledger = processes.root / "provider.jsonl"
    assert ledger.exists() == (phase != "before_launch")
    if phase == "lost_ack":
        assert not job.provider_launch_token and job.launch_count == 0

    if cancel:
        key = mint_api_key(tenant, scopes=[EVOLUTION_WILDCARD_SCOPE], label="process cancellation")
        response = Client().post(
            f"/api/v1/harness-generations/experiments/{job.experiment_id}/cancel/",
            data=json.dumps({"reason": "cancel while provider acceptance is unknown"}),
            content_type="application/json", HTTP_AUTHORIZATION=f"Bearer {key.plaintext}",
        )
        assert response.status_code == 200
        assert response.json()["status"] == "cancelled"
        assert response.json()["budget_spent_units"] is None

    # Queue a real production reconciliation task, then abruptly restart the broker itself.
    processes.send(SWEEP)
    assert processes.client.llen(processes.queue) >= 1
    processes.crash(broker)
    processes.broker()
    assert processes.client.llen(processes.queue) >= 1
    processes.worker()

    if phase == "lost_ack":
        _eventually(lambda: (processes.root / f"{job_id}.reconciled").exists(), description="read-only unknown acceptance reconciliation")
        assert status() == ("cancelled" if cancel else "launch_outcome_unknown")
        assert not job.provider_launch_token and job.artifacts.count() == 0
        (processes.root / f"{job_id}.allow_reconcile").touch()
        processes.send(RUN, job_id)

    def settled():
        return status() == ("cancelled" if cancel else "completed") and job.budget_spent_units == 0.0

    _eventually(settled, description="terminal metered result")
    for _ in range(2):
        processes.send(RUN, job_id)
    # A barrier from the same FIFO consumer proves both repeat messages completed.
    done_key = f"celery-task-meta-{job_id}"
    processes.sender.send_task("theorem_control.debug_task", task_id=job_id, queue=processes.queue, retry=False)
    _eventually(lambda: processes.client.exists(done_key), description="repeat-delivery barrier")

    job.refresh_from_db()
    assert job.launch_count == 1
    assert job.provider_launch_token == f"fixture-{job_id}"
    assert [json.loads(line) for line in ledger.read_text().splitlines()] == [
        {"job_id": job_id, "token": f"fixture-{job_id}"},
    ]
    if cancel:
        assert job.artifacts.count() == 0 and not job.artifact_handle
    else:
        artifact = job.artifacts.get()
        assert bytes(artifact.payload_bytes) == RESULT
        assert job.artifact_sha256 == sha256_prefixed(RESULT)
