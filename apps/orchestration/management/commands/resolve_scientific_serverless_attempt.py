"""Resolve a scientific RunPod Serverless attempt from an audited receipt."""

import hashlib
import json
from pathlib import Path
from uuid import UUID

from django.core.management.base import BaseCommand, CommandError

from apps.orchestration.models import ScientificAttempt
from apps.orchestration.serverless_attempts import ResolutionConflict, resolve_from_receipt


class Command(BaseCommand):
    help = "Resolve one scientific Serverless attempt using an operator-verified receipt."

    def add_arguments(self, parser):
        parser.add_argument("attempt_id", type=UUID)
        parser.add_argument("receipt", type=Path)

    def handle(self, *args, attempt_id, receipt, **options):
        try:
            with receipt.open("rb") as source:
                data = source.read(16_385)
            if len(data) > 16_384:
                raise ValueError("receipt is larger than 16 KiB")
            evidence = json.loads(data)
            if not isinstance(evidence, dict):
                raise ValueError("receipt must be a JSON object")
        except (ValueError, OSError) as exc:
            raise CommandError(f"Unable to read receipt: {exc}") from exc
        try:
            attempt = ScientificAttempt.objects.get(pk=attempt_id)
            digest = hashlib.sha256(data).hexdigest()
            resolve_from_receipt(attempt, evidence, digest)
        except ScientificAttempt.DoesNotExist as exc:
            raise CommandError("Scientific attempt was not found") from exc
        except ResolutionConflict as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(f"Scientific attempt {attempt_id} settled with receipt SHA-256 {digest}")
