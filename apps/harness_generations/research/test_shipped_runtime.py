"""Local behavior tests. Neither test loads a model or makes a network call."""
import httpx
import pytest

from ..contract import HUGINN_MODEL_ID, HUGINN_MODEL_REVISION
from .runtime import NativeResearchRuntime, validate_continual


def test_continual_refuses_cross_split_lineage_before_model_load(tmp_path):
    plan = {
        "batch_a_lineage_ids": ["seen"], "batch_b_lineage_ids": ["seen"],
        "prior_lineage_ids": ["prior"], "new_lineage_ids": ["new"],
    }
    with pytest.raises(ValueError, match="causal lineage"):
        validate_continual(plan)


def test_native_study_reads_real_journal_contract_without_inventing_arm_attestation(tmp_path):
    run_id = "experiment-run"
    digest = "sha256:" + "a" * 64
    def event(seq, name, payload):
        return {"seq": seq, "runId": run_id, "sourceEventType": name, "payload": payload,
                "stateHashAfter": f"state-{seq}"}

    events = [
        event(1, "RUN.CREATED", {"task": "Return OK", "scope": {
            "deployment_id": "lab", "tenant_slug": "tenant",
            "harness_generation": {"run_id": run_id, "harness_id": "harness",
                                   "composition_digest": digest, "generation_ordinal": 2},
        }}),
        event(2, "CHAT.MESSAGE.PART", {"part": {
            "type": "text", "partId": "answer", "status": "complete", "text": "OK",
        }}),
        event(3, "OUTCOME.RECORDED", {"accepted": True, "model_provider": "local",
                                     "model_id": "foreground", "usage": {"total_tokens": 10}}),
        event(4, "RUN.CLOSED", {}),
        event(5, "COGNITION.SETTLED", {
            "tenant_id": "tenant",
            "admitted_findings": [
                {"finding_id": name, "run_id": run_id, "tenant_id": "tenant",
                 "model_id": HUGINN_MODEL_ID, "model_revision": HUGINN_MODEL_REVISION}
                for name in ("admitted", "used")
            ],
            "findings": [
                {"finding_id": "admitted", "run_id": run_id, "disposition": "admitted_to_boundary"},
                {"finding_id": "used", "run_id": run_id, "disposition": "used_by_primary"},
            ],
            "telemetry": {"budget_spent_by_run": {run_id: 0.5}},
        }),

    ]
    def request(req):
        assert req.method == "GET" and req.url.path == "/api/chat/v1/runs/experiment-run"
        return httpx.Response(200, json={
            "schema": "theorem.chat.run-snapshot/v1", "runId": run_id, "terminal": True,
            "events": events, "hasMore": False, "nextAfterSeq": 5,
        })

    plan = {
        "holdout_lineage_ids": ["unseen"], "training_lineage_ids": ["training"],
        "arms": ["primary_only"],
        "tasks": {"unseen": {"prompt": "Return OK", "expected": "OK", "task_family": "coding"}},
        "assignments": {"unseen": {"primary_only": {
            "run_id": run_id, "tenant_id": "tenant", "deployment_id": "lab",
            "harness_id": "harness", "composition_digest": digest, "generation_ordinal": 2,
            "model_provider": "local", "model_id": "foreground",
        }}},
    }
    with httpx.Client(base_url="https://lab.example", transport=httpx.MockTransport(request)) as client:
        result = NativeResearchRuntime(client, plan, tmp_path).run("unseen", "primary_only", 20)
        assert result.outcome == 1 and result.cost == 10
        assert not result.protected_gates_passed
        assert result.metrics["missing_arm_attestation"]
        assert result.metrics["admitted_huginn_findings"] == 2
        assert result.metrics["observed_huginn_use"] == 1
        assert result.metrics["cognition_cost_units"] == 0.5
        plan["tasks"]["unseen"]["prompt"] = "different"
        with pytest.raises(ValueError, match="prompt"):
            NativeResearchRuntime(client, plan, tmp_path).run("unseen", "primary_only", 20)


def test_huginn_training_aligns_next_token_labels_before_forward():
    from .huginn_training import next_token_pairs

    assert next_token_pairs([10, 11, 12]) == ([10, 11], [11, 12])
    with pytest.raises(ValueError, match="two tokens"):
        next_token_pairs([10])
