"""The evaluator signs only after native plan registration and real paired invocations."""
import json
from dataclasses import replace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from apps.harness_generations.protected_report import (
    Deployment, EvaluationBinding, TrialResult, evaluate_and_publish,
)


def test_protected_report_plan_precedes_trials_and_regression_survives_signing():
    key = Ed25519PrivateKey.generate()
    old = Deployment(ordinal=4, digest="sha256:" + "a" * 64)
    new = Deployment(ordinal=5, digest="sha256:" + "b" * 64)
    binding = EvaluationBinding("deployment", "tenant", "harness", old, new)
    plan = {
        "plan_id": "trial-1", "task_family": "coding", "model_binding_key": "example/model",
        "holdout_lineage_ids": ["unseen"], "training_lineage_ids": ["used"],
    }
    events = []

    def publish(kind, envelope):
        payload = envelope["payload_utf8"].encode()
        key.public_key().verify(
            bytes.fromhex(envelope["signature_hex"]),
            f"theorem.generations.evaluation-{kind}/v1\n".encode() + payload,
        )
        events.append((kind, json.loads(payload)))

    def run(scope, frozen_plan):
        assert events[0][0] == "plan"
        assert scope.deployment_id == "deployment" and scope.causal_lineage_id == "unseen"
        assert scope.model_binding_key == frozen_plan["model_binding_key"] == "example/model"
        events.append(("trial", scope.revision))
        return TrialResult(scope, "success", True, scope.revision == old)

    evaluate_and_publish(binding, plan, key=key, publish=publish, run_trial=run)
    assert [event[0] for event in events] == ["plan", "trial", "trial", "report"]
    report = events[-1][1]
    assert report["deployment_id"] == events[0][1]["deployment_id"] == "deployment"
    assert report["candidate_digest"] == new.digest and report["incumbent_ordinal"] == old.ordinal
    assert report["observations"][0]["hard_gates"] == [
        {"gate_name": "authority", "passed": True},
        {"gate_name": "correctness", "passed": False},
    ]

    with pytest.raises(ValueError, match="deployment"):
        evaluate_and_publish(
            binding, plan, key=key, publish=publish,
            run_trial=lambda scope, *_: TrialResult(replace(scope, deployment_id="another"),
                                                    "success", True, True),
        )
    assert events[-1][0] == "plan"


def test_native_publisher_scopes_path_and_propagates_rejected_plan():
    import httpx

    from apps.harness_generations.protected_report import NativeEvaluationPublisher

    old = Deployment(ordinal=4, digest="sha256:" + "a" * 64)
    new = Deployment(ordinal=5, digest="sha256:" + "b" * 64)
    binding = EvaluationBinding("deployment", "tenant", "some/harness", old, new)

    def check(request):
        assert request.url.raw_path.endswith(
            f"/some%2Fharness/candidates/sha256%3A{'b' * 64}/evaluation-plan".encode()
        )
        assert request.headers["authorization"] == "Bearer fixture"
        assert request.headers["idempotency-key"].startswith("eval-plan-")
        return httpx.Response(409)

    with httpx.Client(base_url="https://native.example", transport=httpx.MockTransport(check),
                      headers={"authorization": "Bearer fixture"}) as client:
        publisher = NativeEvaluationPublisher(client, binding)
        with pytest.raises(httpx.HTTPStatusError):
            publisher("plan", {"payload_utf8": "example", "signature_hex": "signed"})
