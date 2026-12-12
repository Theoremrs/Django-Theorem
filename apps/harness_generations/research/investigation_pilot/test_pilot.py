import pytest

from . import control
from .cases import CASES, INPUTS
from .scoring import failures, score, verified


def test_audit_advice_is_reproducible_and_never_a_label():
    assert len(CASES) == 8
    assert sum(bool(failures(k)) for k in CASES) == 4
    for k, case in CASES.items():
        assert len(case.source.encode()) <= 1536
        assert "def check(" in case.source
        n, text = verified(k)
        assert n in INPUTS and str(case.run(n)) in text
        assert ("differs" in text) == bool(failures(k))
        assert score(k, None) == (not failures(k))
        assert score(k, n) == bool(failures(k))
        assert not score(k, True) and not score(k, 999)


def test_independent_tool_use_and_fresh_context():
    seen = []

    def ask(messages, allow_tools):
        seen.append(len(messages))
        if len(messages) == 2:
            return {
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "probe", "arguments": '{"n":2}'},
                    }
                ]
            }
        assert messages[-1]["role"] == "tool"
        return {"content": '{"counterexample":null}'}

    for condition in (False, True):
        answer, calls = control.solve(next(iter(CASES)), condition, ask)
        assert answer is None and calls == [2]
    assert seen == [2, 4, 2, 4]


@pytest.mark.parametrize("invalid", [True, -1, 10, "5", None])
def test_no_unbound_probe(invalid):
    with pytest.raises(ValueError):
        control.probe(next(iter(CASES.values())), invalid)


def test_controller_limits_identity_and_stop_rule():
    schedule = control.schedule()
    assert len(schedule) == len(set(schedule)) == 16
    assert {k for k, a in schedule if a} == set(CASES)
    assert {k for k, a in schedule if not a} == set(CASES)
    body = control.envelope([{"role": "user", "content": "review"}], True)
    assert body["provider"]["allow_fallbacks"] is False
    assert body["provider"]["only"] == ["minimax"]
    assert body["model"] == "minimax/minimax-m4"
    assert body["max_tokens"] == 3072
    assert "tools" not in control.envelope([], False)
    with pytest.raises(ValueError):
        control.envelope([{"content": "x" * 16385}], True)


def test_investigation_is_model_chosen_and_report_is_replayable():
    from . import experiment

    def investigate(view, labels, depth):
        action = "share result" if "returned" in view else "probe check(0)"
        return next(i for i, label in enumerate(labels) if label.startswith(action))

    first = experiment.run_case("a", investigate)
    assert first["witness"] == 0 and first["value"] == 1
    assert (
        experiment.run_case(
            "b", lambda view, labels, depth: labels.index("wait silently")
        )["witness"]
        is None
    )


def test_missing_check_cannot_turn_into_abstention_or_replayed_evidence():
    from .experiment import run_case
    from .scoring import assess

    def select(view, menu, depth):
        name = "share result" if "returned" in view else "probe check(0)"
        return next(i for i, label in enumerate(menu) if label.startswith(name))

    evidence = run_case("a", select)
    assert assess(evidence) == "confirmed"
    assert assess(run_case("b", select)) == "false_alarm"
    assert (
        assess(run_case("b", lambda _, menu, d: menu.index("wait silently")))
        == "silent"
    )
    for bad in ({"value": -1}, {"case": "c"}, {"actions": []}, {"witness": 2}):
        with pytest.raises(ValueError):
            assess(evidence | bad)


def test_bad_provider_receipt_cannot_buy_more_work(tmp_path, monkeypatch):
    import io
    import json

    client = control.Client("fixture", tmp_path)

    def fake(*args, **kwargs):
        return io.BytesIO(
            json.dumps(
                {"id": "x", "model": control.MODEL, "provider": "MiniMax", "usage": {}}
            ).encode()
        )

    monkeypatch.setattr(client.http, "open", fake)
    with pytest.raises(control.Stop):
        client([], False)
    assert client.calls == 1


def test_replay_scores_and_menu_bias_from_original_records():
    from .audit import audit

    report = audit()
    assert report["primary"] == {"alone": 8, "advice": 8}
    assert report["actions"] == 65 and report["first"] == 61
    assert report["probes"] == 34 and report["exposed"] == 4
    assert report["huginn"] == {"confirmed": 2, "false_alarm": 5, "silent": 1}
    assert report["first_policy"] == {"confirmed": 3, "false_alarm": 4, "silent": 1}
