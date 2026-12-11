"""Worker-side provider for registered, digest-pinned optimizer workloads."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from django.conf import settings
from django.db import transaction
from django.utils.module_loading import import_string

from .contract import DSPY_PIN, GEPA_PIN, OPENEVOLVE_PIN, canonical_json_bytes, sha256_prefixed
from .gepa_worker import SemanticCorpusSplit, run_live_gepa, verify_installed_dspy_gepa_pins
from .models import HarnessExperimentJob
from .openevolve_adapter import run_live_openevolve, verify_installed_openevolve_pin
from .sandbox import export_structural_output_policy
from .worker import ProviderAcceptance, ProviderLaunchResult, record_provider_acceptance

logger = logging.getLogger(__name__)
DETERMINISTIC_PIN = "theorem.deterministic-text/v1"
DETERMINISTIC_EVALUATOR = "theorem.duplicate-instructions/v1"
SEMANTIC_PIN = f"{DSPY_PIN}+{GEPA_PIN}"
MAX_INPUT_BYTES = 1024 * 1024

_PROFILE_FIELDS = (
    "experiment_id", "harness_id", "manifest_digest", "objective_digest",
    "incumbent_ordinal", "incumbent_composition_digest", "evaluator_pin", "optimizer_pin",
    "purpose", "locality", "budget_ceiling_units", "pinned_source_digests_json",
)


@dataclass(frozen=True)
class OptimizerAccess:
    """Authorization from the provider owner. Clients must use its hard per-run cap."""

    job_id: str
    hard_cap_units: float
    authorized_source_digests: dict[str, str]
    read_settled_cost: Callable[[], float | None]
    task_lm: Any = None
    reflection_lm: Any = None
    openevolve_config: bytes | None = None


def _read_bounded(path: Path) -> bytes:
    with path.open("rb") as f:
        raw = f.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("profile input exceeds the bounded worker input size")
    return raw


def _load_inputs(root: Path, files: dict) -> dict[str, bytes]:
    inputs = {}
    if not isinstance(files, dict) or len(files) > 16:
        raise ValueError("invalid profile input map")
    for name, ref in files.items():
        path = (root / ref["path"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("optimizer input is outside the registered profile root")
        raw = _read_bounded(path)
        if sha256_prefixed(raw) != ref["sha256"]:
            raise ValueError("optimizer input digest changed")
        inputs[name] = raw
    return inputs


def _load_profile(job: HarnessExperimentJob, root: Path) -> dict | None:
    digest = job.manifest_digest.removeprefix("sha256:")
    if re.fullmatch(r"[a-f0-9]{64}", digest) is None:
        return None
    profile_path = (root / f"{digest}.json").resolve(strict=True)
    if not profile_path.is_relative_to(root):
        raise ValueError("optimizer profile is outside the registered profile root")
    profile = json.loads(_read_bounded(profile_path))
    if (
        profile["tenant_id"] != (job.callback_tenant_id or job.tenant.slug)
        or any(profile[key] != getattr(job, key) for key in _PROFILE_FIELDS)
        or profile["component_role"] not in job.objective_json.get("permitted_component_roles", [])
        or not isinstance(profile["component_id"], str)
        or not profile["component_id"]
    ):
        raise ValueError("optimizer profile does not match the authorized frozen job")
    return profile


def _authorize_live_optimizer(job: HarnessExperimentJob) -> OptimizerAccess | None:
    factory = settings.HARNESS_EVOLUTION_OPTIMIZER_ACCESS_FACTORY
    if not factory:
        return None
    access = import_string(factory)(job)
    if not isinstance(access, OptimizerAccess):
        return None
    if (
        access.job_id != str(job.pk)
        or not math.isfinite(access.hard_cap_units)
        or not 0 < access.hard_cap_units <= job.budget_ceiling_units
        or access.authorized_source_digests != job.pinned_source_digests_json
    ):
        raise ValueError("provider access must cover the exact run, sources and bounded authorization")
    return access


@dataclass(frozen=True)
class RegisteredOptimizerProvider:
    profile: dict
    inputs: dict[str, bytes]
    access: OptimizerAccess | None
    source_event_count: int = 0

    def launch(self, job: HarnessExperimentJob) -> ProviderAcceptance:
        token = str(job.pk)
        current = record_provider_acceptance(token, ProviderAcceptance(token))
        if current.status == HarnessExperimentJob.Status.CANCELLED:
            result = ProviderLaunchResult(token, b"{}", 0.0)
            record_provider_acceptance(token, result)
            return result
        optimizer = job.optimizer_pin
        if optimizer == DETERMINISTIC_PIN:
            kind, text, receipt = self._deterministic()
        elif optimizer == SEMANTIC_PIN:
            kind, text, receipt = self._semantic(job.experiment_id)
        elif optimizer == OPENEVOLVE_PIN:
            kind, text, receipt = self._structural()
        else:
            raise ValueError("unregistered optimizer pin")
        cost = receipt["external_cost_units"]
        if not text.strip() or len(text.encode("utf-8")) > (16 * 1024 if kind == "semantic_instructions" else 256 * 1024):
            raise ValueError("optimizer result is outside the registered component bounds")
        artifact = {
            "schema": "theorem.harness.optimizer-candidate/v1",
            "component_id": self.profile["component_id"],
            "replacement_kind": kind,
            "replacement_text": text,
            "receipt": {
                **receipt,
                "optimizer_pin": optimizer,
                "evaluator_pin": job.evaluator_pin,
                "input_digests": {key: sha256_prefixed(raw) for key, raw in sorted(self.inputs.items())},
                "source_digests": job.pinned_source_digests_json,
            },
        }
        if cost is None:
            # Durable result bytes can await a provider-owned cost receipt.
            self._stage_unmetered(token, artifact)
            return ProviderAcceptance(token)
        return self._checkpoint_result(token, artifact, cost)

    @staticmethod
    @transaction.atomic
    def _stage_unmetered(token: str, artifact: dict) -> None:
        raw = canonical_json_bytes(artifact)
        if len(raw) > MAX_INPUT_BYTES:
            raise ValueError("unmetered result exceeds checkpoint bound")
        job = HarnessExperimentJob.objects.select_for_update().get(pk=token)
        if job.status == HarnessExperimentJob.Status.LAUNCH_ACCEPTED_UNACKED:
            job.checkpoint_json = {"unmetered_candidate": artifact}
            job.save(update_fields=["checkpoint_json", "updated_at"])

    @staticmethod
    def _checkpoint_result(token: str, artifact: dict, cost: float) -> ProviderLaunchResult:
        raw = canonical_json_bytes(artifact) if math.isfinite(cost) and cost >= 0 else b"{}"
        result = ProviderLaunchResult(token, raw, cost)
        # Store the exact receipt before returning to the broker coordinator.
        record_provider_acceptance(token, result)
        return result

    def reconcile_accepted(self, job: HarnessExperimentJob) -> None:
        # An absent recorded acceptance is not permission to start another run.
        return None

    def poll_existing(self, launch_token: str) -> ProviderLaunchResult | None:
        if self.access is None or self.access.job_id != launch_token:
            return None
        job = HarnessExperimentJob.objects.get(pk=launch_token)
        artifact = job.checkpoint_json.get("unmetered_candidate")
        if artifact is None and job.status != HarnessExperimentJob.Status.CANCELLED:
            return None
        cost = self.access.read_settled_cost()
        if cost is None:
            return None
        if artifact is None:
            return ProviderLaunchResult(launch_token, b"{}", cost)
        artifact["receipt"]["external_cost_units"] = cost
        return self._checkpoint_result(launch_token, artifact, cost)

    def _deterministic(self) -> tuple[str, str, dict]:
        lines = self.inputs["seed"].decode("utf-8").splitlines()
        unique = list(dict.fromkeys(lines))
        if not unique or len(lines) == len(unique):
            raise ValueError("registered fixture did not yield a distinct deterministic candidate")
        return "semantic_instructions", "\n".join(unique), {
            "external_cost_units": 0.0,
            "removed_duplicate_lines": len(lines) - len(unique),
            "source_event_count": self.source_event_count,
            "auto_activated": False,
        }

    def _semantic(self, experiment_id: str) -> tuple[str, str, dict]:
        assert self.access is not None
        corpus = json.loads(self.inputs["search_corpus"])
        split = SemanticCorpusSplit(
            frozenset(corpus["training_lineages"]),
            frozenset(corpus["validation_lineages"]),
            frozenset(corpus["withheld_assessment_lineages"]),
        )
        receipt = run_live_gepa(
            experiment_id=experiment_id,
            instructions=self.inputs["seed"].decode("utf-8"),
            split=split,
            examples_by_lineage=corpus["examples"],
            task_lm=self.access.task_lm,
            reflection_lm=self.access.reflection_lm,
            read_provider_cost=self.access.read_settled_cost,
            max_metric_calls=_bounded_limit(self.profile, "max_metric_calls", 1000),
            seed=int(self.profile["random_seed"]),
        )
        return "semantic_instructions", receipt.candidate_artifact["instructions"], asdict(receipt)

    def _structural(self) -> tuple[str, str, dict]:
        assert self.access is not None and self.access.openevolve_config is not None
        timeout = float(self.profile.get("timeout_seconds", 2.0))
        with tempfile.TemporaryDirectory(prefix="theorem-hg-search-") as work:
            root = Path(work)
            initial, evaluator, config = root / "seed.py", root / "evaluation.py", root / "config.yaml"
            initial.write_bytes(self.inputs["seed"])
            incumbent_policy = export_structural_output_policy(
                initial.read_text(encoding="utf-8"), timeout_seconds=timeout,
            )
            evaluator.write_bytes(self.inputs["search_evaluator"])
            config.write_bytes(self.access.openevolve_config)
            receipt = asyncio.run(run_live_openevolve(
                initial_program_path=initial,
                evaluator_path=evaluator,
                search_payload=json.loads(self.inputs["search_corpus"]),
                config_path=config,
                output_dir=root / "population",
                iterations=_bounded_limit(self.profile, "iterations", 50),
                read_provider_cost=self.access.read_settled_cost,
                timeout_seconds=timeout,
            ))
        best = next((c for c in receipt["population"] if c["id"] == receipt["best_program_id"]), None)
        if best is None:
            raise ValueError("structural optimization returned no sandbox-accepted candidate")
        policy = export_structural_output_policy(best["source"], timeout_seconds=timeout)
        return "structural_output_policy", canonical_json_bytes(policy).decode("utf-8"), {
            **receipt,
            "incumbent_output_policy": incumbent_policy,
            "optimizer_config_digest": sha256_prefixed(self.access.openevolve_config),
        }


def _bounded_limit(profile: dict, name: str, maximum: int) -> int:
    value = profile[name]
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"invalid registered {name}")
    return value


def _validated_terminal_journal_count(job: HarnessExperimentJob, inputs: dict[str, bytes]) -> int:
    sources = {
        f"experience:{source_id}": f"sha256:{digest.removeprefix('sha256:')}"
        for source_id, digest in job.pinned_source_digests_json.items()
    }
    if inputs.keys() != {"seed", *sources}:
        raise ValueError("deterministic profile must contain exactly the frozen journal sources")
    terminal = {"RUN.CLOSED", "RUN.FAILED", "RUN.CANCELLED"}
    total_events = 0
    for key, digest in sources.items():
        raw = inputs[key]
        if sha256_prefixed(raw) != digest:
            raise ValueError("terminal journal does not match the frozen native source digest")
        events = json.loads(raw)
        if not isinstance(events, list) or not events or any(not isinstance(event, dict) for event in events):
            raise ValueError("terminal journal must be a non-empty event array")
        event_types = [event.get("event_type") for event in events]
        if any(not isinstance(kind, str) for kind in event_types):
            raise ValueError("terminal journal contains an invalid event type")
        if event_types[-1] not in terminal or terminal.intersection(event_types[:-1]):
            raise ValueError("terminal journal must end at the first terminal event")
        total_events += len(event_types)
    return total_events


def registered_provider(job: HarnessExperimentJob) -> RegisteredOptimizerProvider | None:
    root_setting = settings.HARNESS_EVOLUTION_PROFILE_DIR
    if not root_setting or job.locality not in {"hosted_control_plane", "local_only"}:
        return None
    if job.locality == "local_only" and not settings.HARNESS_EVOLUTION_LOCAL_DEPLOYMENT:
        return None
    try:
        root = Path(root_setting).resolve(strict=True)
        profile = _load_profile(job, root)
        if profile is None:
            return None
        inputs = _load_inputs(root, profile["files"])
        optimizer = job.optimizer_pin
        access = None
        source_event_count = 0
        if optimizer == DETERMINISTIC_PIN:
            if job.evaluator_pin != DETERMINISTIC_EVALUATOR:
                return None
            source_event_count = _validated_terminal_journal_count(job, inputs)
        elif optimizer in {SEMANTIC_PIN, OPENEVOLVE_PIN}:
            if job.locality == "local_only":
                return None  # live model traffic requires a separately authorized locality
            access = _authorize_live_optimizer(job)
            if access is None:
                return None
            if optimizer == SEMANTIC_PIN:
                if job.purpose != "semantic_prompt_optimization" or not access.task_lm or not access.reflection_lm:
                    return None
                verify_installed_dspy_gepa_pins()
            else:
                if (
                    job.purpose != "hosted_structural_optimization"
                    or profile["component_id"] != "turn-output-policy"
                    or profile["component_role"] != "foreground-output-policy"
                    or not access.openevolve_config
                    or profile.get("optimizer_config_digest") != sha256_prefixed(access.openevolve_config)
                ):
                    return None
                verify_installed_openevolve_pin()
        else:
            return None
        return RegisteredOptimizerProvider(profile, inputs, access, source_event_count)
    except FileNotFoundError:
        return None
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError):
        logger.warning("registered optimizer job %s is unavailable or has inconsistent deployment inputs", job.pk)
        return None
