"""Opt-in A38/A40, real Celery and real self-hosted model. No production inputs."""

import json
import os
import secrets
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pytest
from celery.contrib.testing.worker import start_worker
from celery.signals import task_postrun

from apps.harness_generations import providers
from apps.harness_generations.contract import canonical_json_bytes, sha256_prefixed
from apps.harness_generations.models import HarnessExperimentJob
from apps.harness_generations.tasks import run_experiment
from apps.tenancy.models import Tenant
from theorem_control.celery import app as celery_app

pytestmark = [
    pytest.mark.live,
    pytest.mark.django_db(transaction=True),
    pytest.mark.skipif(
        not os.getenv("THEOREM_LOCAL_SEARCH_LM"),
        reason="requires a private local model",
    ),
]


@contextmanager
def metered_loopback_model():
    """A self-hosted model has zero per-call fees. Require actual usage for every request."""
    path = Path(os.environ["THEOREM_LOCAL_SEARCH_LM"])
    assert not path.stat().st_mode & 0o077
    config = json.loads(path.read_bytes())
    url = urlsplit(config["base_url"])
    assert url.scheme == "http" and url.hostname == "127.0.0.1" and url.path == "/v1"
    usage = []
    key = secrets.token_hex(24)

    class Proxy(BaseHTTPRequestHandler):
        def do_POST(self):
            if (
                self.path != "/v1/chat/completions"
                or self.headers.get("Authorization") != f"Bearer {key}"
                or len(usage) >= 24
            ):
                return self.send_error(403)
            message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if message.get("model") != config["model"] or message.get("stream"):
                return self.send_error(400)
            message["max_tokens"] = min(768, message.get("max_tokens", 768))
            usage.append(None)
            reply = httpx.post(
                config["base_url"] + "/chat/completions",
                headers={"Authorization": "Bearer " + config["api_key"]},
                json=message,
                timeout=120,
                trust_env=False,
            ).raise_for_status()
            usage[-1] = reply.json()["usage"]["total_tokens"]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(reply.content)

    with HTTPServer(("127.0.0.1", 0), Proxy) as proxy:
        thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        try:
            yield (
                {
                    "api_base": f"http://127.0.0.1:{proxy.server_port}/v1",
                    "api_key": key,
                    "model": config["model"],
                },
                usage,
            )
        finally:
            proxy.shutdown()
            thread.join()


def worker_job(settings, root, inputs, role, purpose, optimizer, params, access):
    tenant = Tenant.objects.create(
        slug="optimizer-qualification", display_name="Synthetic inputs"
    )
    files = {}
    for name, raw in inputs.items():
        (root / name).write_bytes(raw)
        files[name] = {"path": name, "sha256": sha256_prefixed(raw)}
    frozen = {
        "experiment_id": "synthetic-worker",
        "harness_id": "hrn-synthetic",
        "objective_digest": sha256_prefixed(canonical_json_bytes([role, purpose])),
        "incumbent_composition_digest": sha256_prefixed(inputs["seed"]),
        "incumbent_ordinal": 1,
        "evaluator_pin": "synthetic-search/v1",
        "optimizer_pin": optimizer,
        "purpose": purpose,
        "locality": "hosted_control_plane",
        "budget_ceiling_units": 1.0,
        "pinned_source_digests_json": {},
    }
    digest = sha256_prefixed(canonical_json_bytes([frozen, files, params]))
    frozen["manifest_digest"] = digest
    job = HarnessExperimentJob.objects.create(
        **frozen,
        tenant=tenant,
        callback_tenant_id=tenant.slug,
        idempotency_key="single-run",
        objective_json={"permitted_component_roles": [role]},
    )
    profile = {
        **frozen,
        **params,
        "files": files,
        "component_role": role,
        "tenant_id": tenant.slug,
    }
    (root / (digest[7:] + ".json")).write_bytes(canonical_json_bytes(profile))
    settings.HARNESS_EVOLUTION_PROVIDER_FACTORY = ""
    settings.HARNESS_EVOLUTION_PROFILE_DIR = str(root)
    settings.HARNESS_EVOLUTION_CALLBACKS = {}
    settings.HARNESS_EVOLUTION_OPTIMIZER_ACCESS_FACTORY = __name__ + ".authorized"
    settled = threading.Event()

    def authorized(requested):
        if requested.pk == job.pk:
            return access(str(job.pk))

    def on_completion(sender, args, **kwargs):
        if sender.name == run_experiment.name and list(args) == [str(job.pk)]:
            settled.set()

    namespace = sys.modules[__name__]
    namespace.authorized = authorized
    task_postrun.connect(on_completion)
    try:
        assert providers.registered_provider(job) is not None
        with start_worker(
            celery_app,
            queues=["harness.evolution"],
            perform_ping_check=False,
            pool="solo",
        ):
            run_experiment.delay(str(job.pk))
            assert settled.wait(600), (
                "optimizer exceeded the bounded qualification window"
            )
            job.refresh_from_db()
    finally:
        task_postrun.disconnect(on_completion)
        del namespace.authorized
    assert job.status == "completed", (job.status, job.error_detail)
    assert job.launch_count == 1 and job.budget_spent_units == 0
    data = bytes(job.artifacts.get().payload_bytes)
    assert sha256_prefixed(data) == job.artifact_sha256
    artifact = json.loads(data)
    receipt = artifact["receipt"]
    assert receipt["external_cost_units"] == 0 and receipt["auto_activated"] is False
    assert receipt["optimizer_pin"] == optimizer
    return artifact


def save_evidence(name, artifact, usage):
    assert usage and all(usage)
    if directory := os.getenv("THEOREM_LOCAL_SEARCH_RECEIPTS"):
        target = Path(directory)
        (target / f"{name}.json").write_bytes(canonical_json_bytes(artifact))
        (target / f"{name}-usage.json").write_bytes(canonical_json_bytes(usage))


def test_hg_a40_registered_gepa(settings, tmp_path):
    import dspy

    train, validation = (
        ["train-1", "train-2", "train-3"],
        ["validation-1", "validation-2"],
    )
    examples = {}
    for idx, name in enumerate(train + validation):
        examples[name] = {
            "causal_lineage_id": name,
            "question": f"Calibration sample: {idx + 6}.",
            "answer": str(2 * (idx + 6)),
            "diagnostic": "The required calibration multiplies the sample by two. Return only the resulting integer, without prose.",
        }
    seed = b"Read the input and return the calibration result."
    inputs = {
        "seed": seed,
        "search_corpus": canonical_json_bytes(
            {
                "examples": examples,
                "training_lineages": train,
                "validation_lineages": validation,
                "withheld_assessment_lineages": ["private-assessment"],
            }
        ),
    }
    with metered_loopback_model() as (connection, usage):
        model = connection.pop("model")

        def access(job_id):
            def lm():
                return dspy.LM(
                    f"openai/{model}",
                    **connection,
                    model_type="chat",
                    cache=False,
                    num_retries=0,
                    max_tokens=512,
                    temperature=0,
                    timeout=120,
                )

            return providers.OptimizerAccess(
                job_id,
                1.0,
                {},
                lambda: 0.0 if usage and all(usage) else None,
                task_lm=lm(),
                reflection_lm=lm(),
            )

        artifact = worker_job(
            settings,
            tmp_path,
            inputs,
            "foreground",
            "semantic_prompt_optimization",
            providers.SEMANTIC_PIN,
            {
                "component_id": "turn-instructions",
                "max_metric_calls": 10,
                "random_seed": 7,
            },
            access,
        )
    save_evidence("gepa", artifact, usage)
    receipt = artifact["receipt"]
    assert receipt["feedback_diagnostics_consumed"] > 0
    assert receipt["assessment_corpus_withheld"] and "private-assessment" not in str(
        receipt
    )
    assert artifact["replacement_text"] != seed.decode()
    assert receipt["candidate_program_digest"] != receipt["parent_program_digest"]
    provenance = receipt["search_provenance"]
    assert (
        provenance["population"][provenance["selection"]]["digest"]
        == receipt["candidate_program_digest"]
    )


def test_hg_a38_registered_openevolve(settings, tmp_path):
    seed = b"""def output_policy():
    # EVOLVE-BLOCK-START
    return {"short_task_max_bytes": 12, "short_task_max_output_tokens": 25, "long_task_max_output_tokens": 75}
    # EVOLVE-BLOCK-END
"""
    evaluator = b"""def evaluate(candidate, corpus):
    policy = candidate.output_policy()
    score = 0.0
    if (isinstance(policy, dict) and policy.get("short_task_max_bytes") == 12
            and policy.get("short_task_max_output_tokens") == 25
            and type(policy.get("long_task_max_output_tokens")) is int):
        score = 1 / (1 + abs(corpus["target"] - policy["long_task_max_output_tokens"]))
    return {"score": score}
"""
    inputs = {
        "seed": seed,
        "search_evaluator": evaluator,
        "search_corpus": b'{"target":50}',
    }
    with metered_loopback_model() as (connection, usage):
        model = connection.pop("model")
        config = canonical_json_bytes(
            {
                "llm": {
                    **connection,
                    "models": [{"name": model, "weight": 1.0}],
                    "temperature": 0.3,
                    "max_tokens": 512,
                    "timeout": 120,
                    "retries": 1,
                },
                "prompt": {
                    "system_message": (
                        "Improve the Python function. Reduce long_task_max_output_tokens by 5 relative to the current implementation. "
                        "Keep short_task_max_bytes and short_task_max_output_tokens unchanged. "
                        "Return the complete function in a python code fence, preserving both EVOLVE-BLOCK markers."
                    )
                },
                "database": {"num_islands": 1},
                "checkpoint_interval": 1,
                "diff_based_evolution": False,
                "enforce_evolve_blocks": True,
                "evaluator": {"parallel_evaluations": 1, "cascade_evaluation": False},
            }
        )

        def access(job_id):
            return providers.OptimizerAccess(
                job_id,
                1.0,
                {},
                lambda: 0.0 if usage and all(usage) else None,
                openevolve_config=config,
            )

        artifact = worker_job(
            settings,
            tmp_path,
            inputs,
            "foreground-output-policy",
            "hosted_structural_optimization",
            providers.OPENEVOLVE_PIN,
            {
                "component_id": "turn-output-policy",
                "optimizer_config_digest": sha256_prefixed(config),
                "iterations": 3,
                "restart_after": 1,
                "timeout_seconds": 10,
            },
            access,
        )
    save_evidence("openevolve", artifact, usage)
    receipt = artifact["receipt"]
    assert {a["id"] for a in receipt["alternatives"]} == {"no_op", "remove"}
    assert receipt["resumed_checkpoint"]["population"]
    assert any(member["iteration"] > 1 for member in receipt["population"])
    best = next(
        member
        for member in receipt["population"]
        if member["id"] == receipt["best_program_id"]
    )
    assert (
        best["parent_id"] and best["source_digest"] != receipt["initial_source_digest"]
    )
    assert (
        json.loads(artifact["replacement_text"]) != receipt["incumbent_output_policy"]
    )
