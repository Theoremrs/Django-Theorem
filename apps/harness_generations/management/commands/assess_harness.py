"""Operator-only launch of the protected evaluator, outside optimizer workers."""
import json
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from django.core.management.base import BaseCommand, CommandError

from ...native_trials import EvidenceLookupTask, ExactTextTask, assess_native
from ...protected_report import Deployment, EvaluationBinding, ReportOutbox


class Command(BaseCommand):
    help = "Run a frozen protected assessment against native Theorem."
    task_types = {task.family: task for task in (ExactTextTask, EvidenceLookupTask)}

    def add_arguments(self, parser):
        parser.add_argument("--assessment", type=Path, required=True)
        parser.add_argument("--signing-seed-file", type=Path, required=True)
        parser.add_argument("--outbox", type=Path, required=True)

    def handle(self, *args, assessment, signing_seed_file, outbox, **options):
        try:
            config = json.loads(assessment.read_text(encoding="utf-8"))
            origin = urlsplit(config["native_origin"])
            if (not origin.hostname or origin.username is not None or origin.password is not None
                or origin.path not in ("", "/") or origin.query or origin.fragment
                or not (origin.scheme == "https"
                        or origin.scheme == "http" and origin.hostname in {"127.0.0.1", "::1"})):
                raise ValueError("native origin must be HTTPS or literal loopback HTTP")
            identity = dict(config["binding"])
            for side in ("incumbent", "candidate"):
                identity[side] = Deployment(**identity[side])
            binding = EvaluationBinding(**identity)
            task_type = self.task_types[config["plan"]["task_family"]]
            tasks = {lineage: task_type(**task) for lineage, task in config["tasks"].items()}
            seed = bytes.fromhex(signing_seed_file.read_text(encoding="ascii").strip())
            key = Ed25519PrivateKey.from_private_bytes(seed)
            if not outbox.is_dir():
                raise ValueError("provision the evaluator-private outbox directory before launch")
            with httpx.Client(base_url=config["native_origin"], trust_env=False) as client:
                assess_native(client, binding, config["plan"], key=key, tasks=tasks,
                              outbox=ReportOutbox(outbox))
        except httpx.HTTPError as exc:
            # Do not print request bodies, scorer answers or provider diagnostics.
            raise CommandError("native assessment unavailable or refused; reconcile its private outbox") from exc
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise CommandError("invalid or unresolved private assessment configuration") from exc
        self.stdout.write("Protected evaluation report submitted.")
