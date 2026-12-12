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


def test_lookup_conductor_binds_corpus_and_requires_actual_read_receipts(tmp_path):
    from apps.harness_generations import native_trials
    from apps.harness_generations.protected_report import ReportOutbox

    key = Ed25519PrivateKey.generate()
    old = Deployment(1, "sha256:" + "a" * 64)
    new = Deployment(2, "sha256:" + "b" * 64)
    binding = EvaluationBinding("deployment", "tenant", "harness", old, new)
    task = native_trials.EvidenceLookupTask(
        prompt="Identify the broken dependency.",
        documents={"build": "module depends on missing asset", "other": "unrelated"},
        expected={"sources": ["build"], "facts": {"failure": "missing artifact"}},
    )
    plan = {"plan_id": "lookup", "task_family": "evidence_lookup", "model_binding_key": "fixture/model",
            "holdout_lineage_ids": ["unseen"], "training_lineage_ids": []}
    events = []
    expected = '{"facts":{"failure":"missing artifact"},"sources":["build"]}'

    def sha(text):
        return hashlib.sha256(text.encode()).hexdigest()

    def native(request):
        kind = request.url.path.rsplit("/", 1)[-1]
        events.append(kind)
        raw = json.loads(request.content)["payload_utf8"]
        payload = json.loads(raw)
        if kind == "evaluation-plan":
            assert payload["trial_manifest"]["unseen"] == {
                "prompt_sha256": sha(task.prompt),
                "scorer_sha256": sha("evidence_lookup/v1\n" + expected),
            }
            assert "missing artifact" not in raw and "unrelated" not in raw
            return httpx.Response(201)
        if kind == "evaluation-trial":
            assert "missing artifact" not in raw
            assert json.loads(payload.pop("task"))["documents"]["build"] == "module depends on missing asset"
            payload["prompt_sha256"] = sha(task.prompt)
            incumbent = payload["side"] == "incumbent"
            result = {
                "execution": payload, "composition_digest": old.digest if incumbent else new.digest,
                "run_id": "harness-evaluation:trial:" + ("a" if incumbent else "b") * 64,
                "outcome": "success", "authority": True, "correctness": True,
                "answer_sha256": sha(expected if not incumbent else "wrong facts"),
                "usage": {"total_tokens": 15}, "latency_ms": 17,
                "steps": [
                    {"operation": "search", "total_tokens": 3},
                    {"operation": "read", "source_sha256": sha("build"), "total_tokens": 5},
                    {"operation": "final", "total_tokens": 7},
                ],
            }
            if payload["plan_id"] == "fiction":
                result["steps"].pop(1)
            return httpx.Response(200, json=result)
        [observed] = payload["observations"]
        assert observed["candidate_outcome"] == "success"
        assert observed["incumbent_outcome"] == "failure"
        assert observed["candidate_cost_units"] == 15
        assert payload["scorer_expected"] == {"unseen": expected}
        return httpx.Response(200)

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(native)) as client:
        for plan_id in ("lookup", "fiction"):
            plan["plan_id"] = plan_id
            if plan_id == "fiction":
                with pytest.raises(ValueError, match="evidence"):
                    native_trials.assess_native(client, binding, plan, key=key, tasks={"unseen": task},
                                                outbox=ReportOutbox(tmp_path))
            else:
                native_trials.assess_native(client, binding, plan, key=key, tasks={"unseen": task},
                                            outbox=ReportOutbox(tmp_path))
    assert events == ["evaluation-plan", "evaluation-trial", "evaluation-trial", "evaluate",
                      "evaluation-plan", "evaluation-trial"]


@pytest.mark.parametrize("case", [
    "empty-corpus", "bad-name", "untyped-name", "empty-doc", "oversize", "empty-facts",
    "empty-sources", "duplicate-source", "unknown-source", "untyped-source", "extra-grant",
])
def test_lookup_refuses_inconsistent_or_unbounded_inputs(case):
    from apps.harness_generations.native_trials import EvidenceLookupTask

    documents = {
        "empty-corpus": {}, "bad-name": {"../x": "bad"}, "untyped-name": {1: "bad"},
        "empty-doc": {"a": " "}, "oversize": {"a": "é" * 8192},
    }.get(case, {"a": "ok"})
    expected = {"facts": {"field": "value"}, "sources": ["a"]}
    expected.update({
        "empty-facts": {"facts": {}}, "empty-sources": {"sources": []},
        "duplicate-source": {"sources": ["a", "a"]}, "unknown-source": {"sources": ["b"]},
        "untyped-source": {"sources": [["a"]]}, "extra-grant": {"tools": ["write"]},
    }.get(case, {}))
    with pytest.raises(ValueError):
        EvidenceLookupTask("question", documents, expected)


def test_lookup_scores_unordered_citations_only_with_complete_metered_reads():
    from apps.harness_generations.native_trials import EvidenceLookupTask

    expected = {"sources": ["b", "a"], "facts": {"field": "café"}}
    task = EvidenceLookupTask("question", {"a": "one", "b": "two"}, expected)
    digest = hashlib.sha256('{"facts":{"field":"café"},"sources":["a","b"]}'.encode()).hexdigest()
    steps = [
        {"operation": "search", "total_tokens": 1},
        {"operation": "read", "source_sha256": hashlib.sha256(b"a").hexdigest(), "total_tokens": 1},
        {"operation": "read", "source_sha256": hashlib.sha256(b"b").hexdigest(), "total_tokens": 1},
        {"operation": "final", "total_tokens": 1},
    ]
    receipt = {"steps": steps, "answer_sha256": digest, "usage": {"total_tokens": 4}}
    assert task.score(receipt)
    steps[2]["source_sha256"] = steps[1]["source_sha256"]
    assert not task.score(receipt)
    steps[2]["source_sha256"] = "uncommitted"
    with pytest.raises(ValueError, match="read"):
        task.score(receipt)
    steps[2]["total_tokens"] = 0
    with pytest.raises(ValueError, match="usage"):
        task.score(receipt)


def test_lookup_enforces_input_and_rubric_bounds_before_registration():
    from apps.harness_generations.native_trials import EvidenceLookupTask

    docs = {str(i): "value" for i in reversed(range(32))}
    expected = {"sources": ["7", "5", "3"], "facts": {"z": "last", "a": "first"}}
    task = EvidenceLookupTask("question", docs, expected)
    assert task.expected == '{"facts":{"a":"first","z":"last"},"sources":["3","5","7"]}'
    expected["facts"]["z"] += "x" * (16384 - len(task.expected.encode()))
    docs["0"] += "x" * (16384 - len(task.prompt.encode()))
    at_limit = EvidenceLookupTask("question", docs, expected)
    assert len(at_limit.prompt.encode()) == len(at_limit.expected.encode()) == 16384
    with pytest.raises(ValueError, match="rubric"):
        EvidenceLookupTask("question", docs, {**expected, "facts": {"k": "x" * 16384}})
    with pytest.raises(ValueError, match="corpus"):
        EvidenceLookupTask("question", {**docs, "33": "x"}, expected)
    with pytest.raises(ValueError, match="invalid protected corpus"):
        EvidenceLookupTask("question", {}, expected)
    with pytest.raises(ValueError, match="corpus"):
        EvidenceLookupTask("", docs, expected)
    with pytest.raises(ValueError, match="corpus"):
        EvidenceLookupTask("question", [("a", "ok")], expected)
    with pytest.raises(ValueError, match="facts"):
        EvidenceLookupTask("question", docs, {**expected, "facts": {"answer": " "}})


def test_lookup_rejects_incomplete_step_sequences_and_metering():
    from apps.harness_generations.native_trials import EvidenceLookupTask

    task = EvidenceLookupTask("q", {"a": "x"}, {"facts": {"k": "v"}, "sources": ["a"]})
    steps = [
        {"operation": "search", "total_tokens": 1},
        {"operation": "read", "source_sha256": hashlib.sha256(b"a").hexdigest(), "total_tokens": 1},
        {"operation": "search", "total_tokens": 1},
        {"operation": "search", "total_tokens": 1},
        {"operation": "final", "total_tokens": 1},
    ]
    receipt = {"answer_sha256": hashlib.sha256(task.expected.encode()).hexdigest(),
               "steps": steps, "usage": {"total_tokens": 5}}
    assert task.score(receipt)
    for idx, patch, total in [
        (0, {"operation": "read"}, 5), (4, {"operation": "search"}, 5),
        (2, {"operation": "edit"}, 5), (2, {"total_tokens": 0}, 4),
        (1, {"total_tokens": True}, 5), (2, {}, 6),
    ]:
        forged = steps.copy()
        forged[idx] = {**forged[idx], **patch}
        with pytest.raises(ValueError, match="evidence"):
            task.score({**receipt, "steps": forged, "usage": {"total_tokens": total}})
    with pytest.raises(ValueError, match="steps"):
        task.score({**receipt, "steps": [steps[0], *steps], "usage": {"total_tokens": 6}})
