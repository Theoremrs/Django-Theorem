"""Exercise the actual native worker socket with controlled model choices."""

import json
import threading
from contextlib import contextmanager

import pytest

from .huginn_worker import local_server
from .test_huginn_worker import infer, request


@contextmanager
def investigating(choices, **opts):
    paired = iter(
        item
        for choice in choices
        for item in ([choice] if choice == "wait" else [choice, choice])
    )

    def choose(prompt, options, depth):
        wanted = next(paired)
        index = next(i for i, name in enumerate(options) if name.startswith(wanted))
        return index

    with local_server(0, "tenant", None, choose=choose, **opts) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.01,))
        worker.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            worker.join(2)
            assert not worker.is_alive()


def observation(seq=8, source="def test_public():\n    helper(4)\n"):
    body = request()
    obs = body["observation"]
    obs["event_seq"] = seq
    window = json.loads(obs["summary"])
    window["recent"][0].update(field="test", text=source)
    obs["summary"] = json.dumps(window)
    return body


def test_revisit_a_call_site_then_share_at_a_later_boundary():
    with investigating(iter(["inspect", "wait", "share"])) as address:
        assert infer(address, observation()) == (200, b"null")
        code, payload = infer(address, observation(9))
        assert code == 200
        result = json.loads(payload)
        assert result["observed_event_seq"] == 9
        assert result["evidence_refs"] == ["tool-result:invocation-7"]
        assert (
            "test_public" in result["proposition"] and "helper" in result["proposition"]
        )
        assert result["kind"] == "test_criticism"


def test_silence_and_no_cost_before_inspectable_evidence():
    with investigating(iter([])) as address:
        assert infer(address, observation(source="")) == (200, b"null")


@pytest.mark.parametrize(
    "change", ["run_id", "state_revision", "fence_epoch", "text", "reference"]
)
def test_retained_facts_never_cross_scope_or_rebind(change):
    from .investigation import Investigator

    menus = []

    def choose(prompt, labels, depth):
        menus.append((prompt, labels))
        if len(menus) == 1:
            return next(
                i for i, name in enumerate(labels) if name.startswith("inspect")
            )
        return 0

    worker = Investigator(choose)
    obs = observation()["observation"]
    window = json.loads(obs["summary"])
    worker.investigate(obs, window, 4, 4, lambda: False)
    assert "share result 0" in str(menus[-1])
    if change in ("text", "reference"):
        window["recent"][0][change] = "tool-result:other"
        obs["evidence_refs"].append("tool-result:other")
    else:
        obs[change] = "other" if change == "run_id" else 77
    obs["event_seq"] += 1
    worker.investigate(obs, window, 4, 4, lambda: False)
    assert "share result" not in str(menus[-1])


def test_only_authorized_probes_run_and_fact_is_derived():
    from .investigation import Check, Source

    calls = []

    def probe(text):
        assert text == source
        calls.append(5)
        return "public(5) returned 0"

    source = "def public(x): return int(x > 5)"
    checks = {Source("unused", source).digest: (Check("probe 5", probe),)}
    with investigating(iter(["probe", "share"]), checks=checks) as address:
        status, payload = infer(address, observation(source=source))
        assert status == 200 and calls == [5]
        result = json.loads(payload)
        assert result["proposition"] == "probe 5: public(5) returned 0"
        proof = json.loads(result["suggested_investigation"])
        assert proof["source_sha256"] == next(iter(checks))


def test_cancel_after_selection_and_do_not_consume_beyond_budget():
    from .investigation import Investigator

    obs = observation()["observation"]
    moves = []

    def choose(view, actions, depth):
        moves.append(actions)
        return 1

    worker = Investigator(choose)

    def run(check):
        return worker.investigate(obs, json.loads(obs["summary"]), 16, 1, check)

    assert run(lambda: bool(moves)) is None
    assert not worker.desks
    assert run(lambda: False) is None
    assert len(moves) == 2 and len(worker.desks) == 1
    assert run(lambda: False) is None  # Duplicate event cannot buy a second probe.
    assert len(moves) == 2


def test_explicit_abandon_does_not_announce_or_reopen():
    with investigating(iter(["inspect", "abandon", "wait"])) as address:
        assert infer(address, observation()) == (200, b"null")


def test_scope_expires_and_memory_is_bounded(monkeypatch):
    import time

    from .investigation import Investigator

    worker = Investigator(lambda *_: 0)
    obs = observation()["observation"]
    for i in range(33):
        worker.investigate(
            dict(obs, run_id=str(i)), json.loads(obs["summary"]), 8, 8, lambda: False
        )
    assert len(worker.desks) == 32 and all(k[1] != "0" for k in worker.desks)
    later = max(desk.touched for desk in worker.desks.values()) + 300
    monkeypatch.setattr(time, "monotonic", lambda: later)
    worker.expire()
    assert not worker.desks


def test_isolated_probe_is_bound_to_exact_source_and_int_argument(tmp_path):
    from .investigation import Source, probe_catalog

    source = "def public(x): return x < 8"
    pin = Source("unused", source).digest
    path = tmp_path / "probes.json"
    path.write_text(json.dumps([{"sha256": pin, "method": "public", "inputs": [7, 8]}]))
    seen = []

    class Sandbox:
        def execute(self, request, deadline):
            seen.append(request)
            return False

    probes = probe_catalog(path, Sandbox())
    with investigating(iter(["probe public(8)", "share"]), checks=probes) as address:
        status, payload = infer(address, observation(source=source))
        assert status == 200 and "returned false" in json.loads(payload)["proposition"]
    assert seen == [{"source": source, "method": "public", "args": [8], "kwargs": {}}]
    with investigating(iter(["wait"]), checks=probes) as address:
        assert infer(address, observation(source=source + " ")) == (200, b"null")
    assert len(seen) == 1


def test_admitted_source_is_fully_readable_with_a_stable_locator():
    from .investigation import Investigator

    obs = observation(source="X" * 1100 + "tail")["observation"]
    window = json.loads(obs["summary"])
    views = []

    def choose(view, menu, depth):
        views.append(view)
        if len(views) == 1:
            return next(i for i, label in enumerate(menu) if "1000:" in label)
        return 0

    Investigator(choose).investigate(obs, window, 8, 3, lambda: False)
    assert "tail" in views[-1]


def test_http_position_bias_cannot_execute_probe():
    from .investigation import Check, Source

    executed = []
    target = "def public(x): return 0"
    check = Check("probe public(3)", lambda text: executed.append(text) or "returned 0")
    checks = {Source("unused", target).digest: (check,)}
    menus = []

    def choose(view, menu, depth):
        menus.append(menu)
        return menus[0].index("probe public(3)")

    with local_server(0, "tenant", None, choose=choose, checks=checks) as server:
        worker = threading.Thread(target=server.handle_request)
        worker.start()
        body = observation(source=target)
        body["max_output_tokens"] = 2
        status, result = infer(server.server_address, body)
        worker.join(2)
    assert (status, result) == (200, b"null")
    assert not executed
    assert not next(iter(server.investigator.desks.values())).tried
    assert len(menus) == 2 and all(a != b for a, b in zip(*menus, strict=True))


@pytest.mark.parametrize(
    "budget,cancel,expected", [(1, False, 0), (2, True, 1), (2, False, 2)]
)
def test_position_confirmation_obeys_cancellation_and_budget(budget, cancel, expected):
    from .investigation import Investigator

    calls = []

    def select(view, menu, depth):
        calls.append(menu)
        return next(i for i, label in enumerate(menu) if label.startswith("inspect"))

    obs = observation()["observation"]
    worker = Investigator(select, confirm_position=True)
    worker.investigate(
        obs, json.loads(obs["summary"]), 8, budget, lambda: cancel and bool(calls)
    )
    assert len(calls) == expected
    if cancel:
        assert not worker.desks
    else:
        assert len(next(iter(worker.desks.values())).results) == int(expected == 2)


@pytest.mark.parametrize(
    "field,value",
    [
        ("method", "_unsafe"),
        ("method", "a.b"),
        ("inputs", [True]),
        ("inputs", []),
        ("inputs", [2**31]),
        ("sha256", "missing"),
        ("other", 1),
    ],
)
def test_bad_probe_configuration_never_reaches_execution(tmp_path, field, value):
    from .investigation import probe_catalog

    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            [{"method": "main", "sha256": "f" * 64, "inputs": [0], field: value}]
        )
    )
    with pytest.raises(ValueError):
        probe_catalog(path, None)
