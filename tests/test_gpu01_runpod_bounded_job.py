"""GPU-01: RunPod REST v2 transport, bounded GPU job contract, and lifecycle tests.

All tests are CPU-only with mocked HTTP transports (zero live RunPod calls,
zero paid allocations, zero secret reads).
"""

from __future__ import annotations

import json

import httpx
import pytest

from apps.orchestration.runpod import (
    RunpodApiError,
    RunpodConfigurationError,
    RunpodServerlessClient,
)
from theorem_control.rl.runpod import (
    RunpodPodApiError,
    RunpodPodClient,
    RunpodPodConfigurationError,
)


# ---------------------------------------------------------------------------
# Unit 1: RunPod REST v2 client transport guarantees
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "retired_url",
    [
        "https://rest.runpod.io/v1",
        "https://rest.runpod.io/v1/",
        "https://api.runpod.io/v1",
    ],
)
def test_pod_client_rejects_retired_v1_base_url(retired_url: str):
    with pytest.raises(RunpodPodConfigurationError, match="v1 is retired"):
        RunpodPodClient(api_key="test-key", base_url=retired_url)


@pytest.mark.parametrize(
    "retired_url",
    [
        "https://rest.runpod.io/v1",
        "https://api.runpod.ai/v1",
    ],
)
def test_serverless_client_rejects_retired_v1_base_url(retired_url: str):
    with pytest.raises(RunpodConfigurationError, match="v1 is retired"):
        RunpodServerlessClient(
            api_key="test-key",
            endpoint_id="ep-1",
            base_url=retired_url,
        )


def test_pod_client_parses_v2_403_missing_scope_without_retrying():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.method == "GET"
        assert request.url.path == "/v2/pods"
        return httpx.Response(
            403,
            json={
                "title": "Forbidden",
                "status": 403,
                "code": "insufficient_scope",
                "detail": "API key is missing required scope: pods:read",
            },
        )

    client = RunpodPodClient(
        api_key="test-key",
        max_retries=3,
        sleep_fn=lambda _s: None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(RunpodPodApiError) as exc_info:
        client.find_owned_pod("bounded-job-1")

    err = exc_info.value
    assert calls == 1
    assert err.status_code == 403
    assert err.error_code == "insufficient_scope"
    assert err.missing_scope == "pods:read"
    assert err.is_auth_refusal is True
    assert err.is_transient is False
    assert err.is_pre_allocation_refusal is True


def test_pod_client_retries_transient_idempotent_reads_and_deletes_but_never_create():
    get_attempts = 0
    delete_attempts = 0
    create_attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal get_attempts, delete_attempts, create_attempts
        if request.method == "POST" and request.url.path == "/v2/pods":
            create_attempts += 1
            raise httpx.ReadTimeout("lost create reply", request=request)
        if request.method == "GET" and request.url.path == "/v2/pods/pod-1":
            get_attempts += 1
            if get_attempts < 3:
                return httpx.Response(503, json={"title": "Unavailable", "status": 503, "detail": "try again"})
            return httpx.Response(200, json={"id": "pod-1", "status": "RUNNING", "cost": 0.5})
        if request.method == "DELETE" and request.url.path == "/v2/pods/pod-1":
            delete_attempts += 1
            if delete_attempts == 1:
                return httpx.Response(429, json={"title": "Too Many Requests", "status": 429, "detail": "slow down"})
            return httpx.Response(204)
        return httpx.Response(404, json={"title": "Not Found", "status": 404, "detail": "not found"})

    client = RunpodPodClient(
        api_key="test-key",
        max_retries=2,
        sleep_fn=sleeps.append,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    # Non-idempotent POST /v2/pods MUST NEVER retry automatically on lost response.
    with pytest.raises(RunpodPodApiError) as create_err:
        client.create({"name": "job-pod-1", "image": "ghcr.io/theorem/w@sha256:" + "a" * 64})
    assert create_attempts == 1
    assert create_err.value.is_transient is True

    # Idempotent GET retries up to max_retries and succeeds.
    pod = client.get("pod-1")
    assert pod["status"] == "RUNNING"
    assert get_attempts == 3

    # Idempotent DELETE retries on 429 and observes 204 release.
    release = client.terminate_and_observe("pod-1", verify_get=False)
    assert delete_attempts == 2
    assert release == {
        "pod_id": "pod-1",
        "released": True,
        "verification": "delete_204",
        "status": "TERMINATED",
    }
    assert len(sleeps) == 3


def test_pod_client_supports_v2_action_serverless_inspect_and_credential_free_log_refs():
    seen: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.method == "POST" and request.url.path == "/v2/pods/pod-9/action":
            return httpx.Response(200, json={"id": "pod-9", "status": "EXITED"})
        if request.method == "GET" and request.url.path == "/v2/serverless/ep-gpu":
            return httpx.Response(
                200,
                json={
                    "id": "ep-gpu",
                    "name": "cuda-batch",
                    "workers": {"min": 0, "max": 1, "idleTimeout": 5},
                    "gpu": {"pools": ["ADA_24"], "count": 1},
                },
            )
        if request.method == "DELETE" and request.url.path == "/v2/pods/pod-9":
            return httpx.Response(204)
        if request.method == "GET" and request.url.path == "/v2/pods/pod-9":
            return httpx.Response(404, json={"title": "Not Found", "status": 404, "detail": "pod not found"})
        return httpx.Response(404)

    client = RunpodPodClient(
        api_key="super-secret-token",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    stopped = client.stop("pod-9")
    assert stopped["status"] == "EXITED"
    endpoint = client.get_serverless_endpoint("ep-gpu")
    assert endpoint["workers"] == {"min": 0, "max": 1, "idleTimeout": 5}
    observed = client.terminate_and_observe("pod-9", verify_get=True)
    assert observed["released"] is True
    assert observed["verification"] == "get_404"

    pod_log_ref = client.logs_url("pod-9")
    worker_log_ref = client.serverless_worker_logs_url("ep-gpu", "wrk-1")
    assert pod_log_ref == "https://api.runpod.io/v2/pods/pod-9/logs"
    assert worker_log_ref == "https://api.runpod.io/v2/serverless/ep-gpu/workers/wrk-1/logs"
    assert "super-secret-token" not in pod_log_ref
    assert "super-secret-token" not in worker_log_ref
    assert seen[0] == ("POST", "/v2/pods/pod-9/action", {"action": "stop"})


def test_serverless_client_retries_status_and_cancel_never_submit_and_supports_health_and_cancel():
    submit_calls = 0
    status_calls = 0
    cancel_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal submit_calls, status_calls, cancel_calls
        if request.url.path == "/v2/ep-1/run":
            submit_calls += 1
            raise httpx.ReadTimeout("lost submit ack", request=request)
        if request.url.path == "/v2/ep-1/health":
            return httpx.Response(200, json={"workers": {"idle": 0, "running": 0}, "jobs": {"inQueue": 0}})
        if request.url.path == "/v2/ep-1/status/job-1":
            status_calls += 1
            if status_calls == 1:
                return httpx.Response(503, json={"error": "temporary"})
            return httpx.Response(200, json={"id": "job-1", "status": "IN_PROGRESS"})
        if request.url.path == "/v2/ep-1/cancel/job-1":
            cancel_calls += 1
            if cancel_calls == 1:
                return httpx.Response(502, json={"error": "gateway"})
            return httpx.Response(200, json={"id": "job-1", "status": "CANCELLED"})
        return httpx.Response(404)

    client = RunpodServerlessClient(
        api_key="test-key",
        endpoint_id="ep-1",
        max_retries=2,
        sleep_fn=lambda _s: None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(RunpodApiError) as submit_err:
        client.submit({"hello": "world"})
    assert submit_calls == 1
    assert submit_err.value.is_transient is True

    assert client.health()["jobs"]["inQueue"] == 0
    assert client.status("job-1")["status"] == "IN_PROGRESS"
    assert status_calls == 2

    canceled_state = client.wait(
        "job-1",
        timeout_seconds=10,
        poll_interval_seconds=0.1,
        canceled=lambda: True,
        sleep_fn=lambda _s: None,
    )
    assert canceled_state["status"] == "CANCELLED"
    assert cancel_calls == 2
