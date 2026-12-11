"""Nonbillable provider in the opt-in real Celery process witness."""

import json
import os
import time
from pathlib import Path

from apps.harness_generations.worker import ProviderLaunchResult, record_provider_acceptance


def state_root() -> Path:
    return Path(os.environ["HG_A36_PROVIDER_DIR"])


def pause_at(job, phase):
    armed = state_root() / f"{job.pk}.{phase}.arm"
    if armed.exists():
        armed.rename(armed.with_suffix(".entered"))
        while True:
            time.sleep(1)


def _result(job_id):
    return ProviderLaunchResult(
        f"fixture-{job_id}", b'{"candidate":"controlled-provider-result"}', 0.0,
    )


class ControlledProvider:
    def launch(self, job):
        result = _result(job.pk)
        with (state_root() / "provider.jsonl").open("a", encoding="utf-8") as ledger:
            ledger.write(json.dumps({"job_id": str(job.pk), "token": result.launch_token}) + "\n")
            ledger.flush()
            os.fsync(ledger.fileno())
        pause_at(job, "lost_ack")
        if (state_root() / f"{job.pk}.before_publication.arm").exists():
            record_provider_acceptance(str(job.pk), result)
            pause_at(job, "before_publication")
        return result

    def reconcile_accepted(self, job):
        (state_root() / f"{job.pk}.reconciled").touch()
        if not (state_root() / f"{job.pk}.allow_reconcile").exists():
            return None
        ledger = state_root() / "provider.jsonl"
        if not ledger.exists():
            return None
        match = any(json.loads(line)["job_id"] == str(job.pk) for line in ledger.read_text().splitlines())
        return _result(job.pk) if match else None

    def poll_existing(self, token):
        return _result(token.removeprefix("fixture-"))


def controlled_provider(job):
    pause_at(job, "before_launch")
    return ControlledProvider()
