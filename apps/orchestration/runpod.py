"""RunPod Serverless v2 lifecycle client for data-science offload jobs.

The control plane submits asynchronous jobs, records the opaque RunPod job id
on ``control_job``, then polls the endpoint until it reaches a terminal state.
Payload bytes never pass through this client: the endpoint receives the
content-addressed Arrow descriptor and is responsible for its object-store
handoff.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from time import monotonic, sleep
from typing import Any
from urllib.parse import quote, urlparse

import httpx

TRANSIENT_HTTP_STATUSES = frozenset({429, 502, 503, 504})
AUTH_REFUSAL_HTTP_STATUSES = frozenset({401, 403})
PRE_ALLOCATION_HTTP_STATUSES = frozenset({400, 401, 403, 404, 413, 422})
_SCOPE_RE = re.compile(
    r"\b([a-z][a-z0-9_-]*:(?:read|write|admin|create|delete|exec|logs))\b",
    re.IGNORECASE,
)


def is_retired_runpod_v1_url(base_url: str) -> bool:
    """Return True when ``base_url`` targets RunPod's retired REST API v1."""
    parsed = urlparse(base_url.strip())
    host = (parsed.hostname or "").lower()
    path = parsed.path.rstrip("/").lower()
    return host == "rest.runpod.io" or path == "/v1" or path.endswith("/v1")


def parse_runpod_error(response: httpx.Response) -> tuple[str, str, str, tuple[str, ...]]:
    """Extract ``(error_code, detail, missing_scope, errors)`` from a RunPod response."""
    raw_text = response.text.strip()[:500]
    error_code = ""
    detail = raw_text
    errors: tuple[str, ...] = ()
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        raw_code = payload.get("code")
        if isinstance(raw_code, str):
            error_code = raw_code.strip()
        raw_detail = payload.get("detail") or payload.get("error") or payload.get("title")
        if isinstance(raw_detail, str) and raw_detail.strip():
            detail = raw_detail.strip()[:500]
        raw_errors = payload.get("errors")
        if isinstance(raw_errors, list):
            errors = tuple(str(item) for item in raw_errors if item is not None)
    missing_scope = ""
    if response.status_code == 403:
        match = _SCOPE_RE.search(f"{detail} {' '.join(errors)}")
        if match:
            missing_scope = match.group(1).lower()
    return error_code, detail, missing_scope, errors


class RunpodConfigurationError(RuntimeError):
    """The deployment opted into RunPod without its required configuration."""


class RunpodApiError(RuntimeError):
    """RunPod rejected a request or returned an invalid response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str = "",
        detail: str = "",
        missing_scope: str = "",
        errors: tuple[str, ...] = (),
        is_transient: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.detail = detail
        self.missing_scope = missing_scope
        self.errors = errors
        self.is_transient = is_transient

    @property
    def is_auth_refusal(self) -> bool:
        return self.status_code in AUTH_REFUSAL_HTTP_STATUSES

    @property
    def is_pre_allocation_refusal(self) -> bool:
        return self.status_code in PRE_ALLOCATION_HTTP_STATUSES


class RunpodTimeoutError(RuntimeError):
    """The control-plane deadline elapsed before the job reached a terminal state."""


@dataclass(frozen=True)
class SubmittedRunpodJob:
    job_id: str
    status: str


class RunpodServerlessClient:
    """Minimal client for a single queue-based RunPod Serverless endpoint."""

    SUCCESS = "COMPLETED"
    FAILURE_STATUSES = frozenset({"ERROR", "FAILED", "CANCELLED", "TIMED_OUT"})

    def __init__(
        self,
        *,
        api_key: str,
        endpoint_id: str,
        base_url: str = "https://api.runpod.ai/v2",
        timeout_seconds: float = 30.0,
        max_retries: int = 0,
        retry_backoff_seconds: float = 0.25,
        sleep_fn: Callable[[float], None] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.endpoint_id = endpoint_id.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self._sleep = sleep_fn or sleep
        self._client = client
        if not self.api_key:
            raise RunpodConfigurationError("RUNPOD_API_KEY is required for RunPod execution")
        if not self.endpoint_id:
            raise RunpodConfigurationError(
                "RUNPOD_SERVERLESS_ENDPOINT_ID is required for RunPod execution"
            )
        if is_retired_runpod_v1_url(self.base_url):
            raise RunpodConfigurationError(
                "RunPod REST API v1 is retired; use RunPod v2 endpoints (https://api.runpod.ai/v2)"
            )

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def _url(self, *parts: str) -> str:
        encoded = "/".join(quote(part, safe="") for part in parts)
        return f"{self.base_url}/{quote(self.endpoint_id, safe='')}/{encoded}"

    def _send_once(self, client: httpx.Client, method: str, url: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = client.request(method, url, headers=self._headers, **kwargs)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            error_code, detail, missing_scope, errors = parse_runpod_error(exc.response)
            raise RunpodApiError(
                f"RunPod {method} {url} returned HTTP {status}",
                status_code=status,
                error_code=error_code,
                detail=detail,
                missing_scope=missing_scope,
                errors=errors,
                is_transient=status in TRANSIENT_HTTP_STATUSES,
            ) from exc
        except httpx.HTTPError as exc:
            raise RunpodApiError(
                f"RunPod {method} {url} failed: {exc}",
                is_transient=True,
            ) from exc
        try:
            payload = response.json()
        except ValueError as exc:
            raise RunpodApiError("RunPod returned a non-JSON response") from exc
        if not isinstance(payload, dict):
            raise RunpodApiError("RunPod returned a non-object JSON response")
        return payload

    def _request(
        self,
        method: str,
        url: str,
        *,
        idempotent: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        attempts = 1 + (self.max_retries if idempotent else 0)
        for attempt in range(attempts):
            try:
                if self._client is not None:
                    return self._send_once(self._client, method, url, **kwargs)
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    return self._send_once(client, method, url, **kwargs)
            except RunpodApiError as exc:
                if not idempotent or not exc.is_transient or attempt + 1 >= attempts:
                    raise
                self._sleep(self.retry_backoff_seconds * (2**attempt))
        raise AssertionError("unreachable")

    def submit(
        self,
        payload: Mapping[str, Any],
        *,
        policy: Mapping[str, Any] | None = None,
    ) -> SubmittedRunpodJob:
        """Queue a job; non-idempotent so transient failures are never blindly retried."""
        body: dict[str, Any] = {"input": dict(payload)}
        if policy:
            body["policy"] = dict(policy)
        response = self._request("POST", self._url("run"), idempotent=False, json=body)
        job_id = response.get("id")
        if not isinstance(job_id, str) or not job_id or job_id != job_id.strip() or len(job_id) > 128:
            raise RunpodApiError("RunPod /run response did not include a valid job id")
        status = str(response.get("status") or "").strip().upper()
        return SubmittedRunpodJob(job_id=job_id, status=status or "UNKNOWN")

    def health(self) -> dict[str, Any]:
        return self._request("GET", self._url("health"), idempotent=True)

    def status(self, job_id: str) -> dict[str, Any]:
        payload = self._request("GET", self._url("status", job_id), idempotent=True)
        if "id" in payload and payload["id"] != job_id:
            raise RunpodApiError("RunPod /status returned a conflicting job id")
        status = str(payload.get("status") or "").strip().upper()
        if not status:
            raise RunpodApiError("RunPod /status response did not include status")
        payload["status"] = status
        return payload

    def cancel(self, job_id: str) -> dict[str, Any]:
        return self._request("POST", self._url("cancel", job_id), idempotent=True)

    def wait(
        self,
        job_id: str,
        *,
        timeout_seconds: float,
        poll_interval_seconds: float,
        canceled: Callable[[], bool] | None = None,
        on_update: Callable[[Mapping[str, Any]], None] | None = None,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        now = clock or monotonic
        wait_step = sleep_fn or self._sleep
        deadline = now() + timeout_seconds
        interval = max(poll_interval_seconds, 0.1)
        while True:
            if canceled is not None and canceled():
                return self.cancel(job_id)
            state = self.status(job_id)
            if on_update is not None:
                on_update(state)
            if state["status"] == self.SUCCESS or state["status"] in self.FAILURE_STATUSES:
                return state
            if now() >= deadline:
                try:
                    self.cancel(job_id)
                except RunpodApiError:
                    # The timeout is still authoritative even if the cancel request
                    # races an endpoint failure or a network interruption.
                    pass
                raise RunpodTimeoutError(
                    f"RunPod job {job_id} exceeded the {timeout_seconds:g}s control-plane deadline"
                )
            wait_step(interval)
