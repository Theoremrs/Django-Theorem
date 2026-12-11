"""Protected trial producer contract at Django's native execution boundary."""
import hashlib
import json

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from apps.harness_generations.native_trials import ExactTextTask, NativeTrials
from apps.harness_generations.protected_report import Deployment, EvaluationBinding, TrialScope


@pytest.mark.parametrize("tamper", [False, True])
def test_native_trial_scores_only_protected_answer_and_binds_receipt(tamper):
    key = Ed25519PrivateKey.generate()
    baseline = Deployment(1, "sha256:" + "a" * 64)
    candidate = Deployment(2, "sha256:" + "b" * 64)
    binding = EvaluationBinding("deployment", "tenant", "harness", baseline, candidate)
    scope = TrialScope("deployment", "tenant", "harness", candidate, "plan", "episode",
                       "exact_text", "fixture/model")
    task = ExactTextTask("private prompt", "protected answer")

    def execute(request):
        assert request.url.path.endswith("/evaluation-trial")
        envelope = json.loads(request.content)
        raw = envelope["payload_utf8"]
        key.public_key().verify(bytes.fromhex(envelope["signature_hex"]),
                                ("theorem.generations.evaluation-trial/v1\n" + raw).encode())
        assert "protected answer" not in raw
        body = json.loads(raw)
        assert body["task"] == task.prompt
        assert body["side"] == "candidate"
        body["prompt_sha256"] = hashlib.sha256(body.pop("task").encode()).hexdigest()
        return httpx.Response(200, json={
            "execution": {**body, "side": "incumbent"} if tamper else body,
            "run_id": "harness-evaluation:trial:" + "c" * 64,
            "composition_digest": candidate.digest,
            "outcome": "success", "authority": True,
            "correctness": True,
            "answer_sha256": hashlib.sha256(b'{"authority":true,"correctness":true}').hexdigest(),
            "usage": {"total_tokens": 11}, "latency_ms": 17,
        })

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(execute)) as client:
        runner = NativeTrials(client, binding, key, {"episode": task})
        plan = {"plan_id": "plan", "task_family": "exact_text", "model_binding_key": "fixture/model"}
        if tamper:
            with pytest.raises(ValueError, match="scope"):
                runner(scope, plan)
        else:
            result = runner(scope, plan)
            assert result.authority and result.correctness
            assert result.outcome == "failure"
            assert result.cost_units == 11 and result.latency_ms == 17
            assert result.run_id == "harness-evaluation:trial:" + "c" * 64


def test_paired_conductor_preserves_an_incorrect_incumbent_as_a_scored_loss(tmp_path):
    from apps.harness_generations.native_trials import assess_exact_text
    from apps.harness_generations.protected_report import ReportOutbox

    key = Ed25519PrivateKey.generate()
    old = Deployment(1, "sha256:" + "a" * 64)
    new = Deployment(2, "sha256:" + "b" * 64)
    binding = EvaluationBinding("deployment", "tenant", "harness", old, new)
    task = ExactTextTask("independent prompt", "deduplicated")
    plan = {"plan_id": "plan", "task_family": "exact_text", "model_binding_key": "fixture/model",
            "holdout_lineage_ids": ["unused"], "training_lineage_ids": ["earlier"]}
    order = []

    def native(request):
        kind = request.url.path.rsplit("/", 1)[-1]
        order.append(kind)
        envelope = json.loads(request.content)
        payload = json.loads(envelope["payload_utf8"])
        if kind == "evaluation-plan":
            assert payload["trial_manifest"] == {"unused": task.commitment()}
            assert task.expected not in envelope["payload_utf8"]
            return httpx.Response(201)
        if kind == "evaluation-trial":
            side = payload["side"]
            assert payload.pop("task") == task.prompt
            assert task.expected not in envelope["payload_utf8"]
            payload["prompt_sha256"] = task.commitment()["prompt_sha256"]
            incumbent = side == "incumbent"
            return httpx.Response(200, json={
                "execution": payload, "composition_digest": old.digest if incumbent else new.digest,
                "run_id": "harness-evaluation:trial:" + ("a" if incumbent else "b") * 64,
                "outcome": "success", "authority": True, "correctness": True,
                "answer_sha256": hashlib.sha256(
                    b"duplicate" if incumbent else b"deduplicated"
                ).hexdigest(),
                "usage": {"total_tokens": 7}, "latency_ms": 1,
            })
        assert kind == "evaluate"
        [observed] = payload["observations"]
        assert observed["incumbent_outcome"] == "failure"
        assert observed["candidate_outcome"] == "success"
        assert all(gate["passed"] for gate in observed["hard_gates"])
        assert payload["scorer_expected"] == {"unused": task.expected}
        assert payload["trial_runs"]["unused"]["incumbent"].endswith("a" * 64)
        return httpx.Response(200)

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(native)) as client:
        assess_exact_text(client, binding, plan, key=key, tasks={"unused": task},
                          outbox=ReportOutbox(tmp_path))

    assert order == ["evaluation-plan", "evaluation-trial", "evaluation-trial", "evaluate"]
