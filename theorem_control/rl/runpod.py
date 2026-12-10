"""RunPod Pod client (REST API v2) for prime-rl training and scientific jobs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from time import monotonic, sleep
from typing import Any, Literal
from urllib.parse import quote

import httpx

from apps.orchestration.runpod import (
    AUTH_REFUSAL_HTTP_STATUSES,
    PRE_ALLOCATION_HTTP_STATUSES,
    TRANSIENT_HTTP_STATUSES,
    is_retired_runpod_v1_url,
    parse_runpod_error,
)

PodActionName = Literal["start", "stop", "restart", "terminate"]


class RunpodPodConfigurationError(RuntimeError):
    """The control plane lacks a usable Pod API configuration."""


class RunpodPodApiError(RuntimeError):
    """The RunPod Pod API rejected a request or returned an invalid response."""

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


class RunpodPodTimeoutError(RuntimeError):
    """A Pod did not reach a terminal state before its deadline."""


@dataclass(frozen=True)
class CreatedPod:
    pod_id: str
    status: str


class RunpodPodClient:
    """Small client for ``https://api.runpod.io/v2/pods``; REST v1 is retired."""

    TERMINAL_STATUSES = frozenset({"EXITED", "ERROR", "TERMINATED"})
    LIST_MAX_PAGES = 5

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.runpod.io/v2",
        timeout_seconds: float = 30.0,
        max_retries: int = 0,
        retry_backoff_seconds: float = 0.25,
        sleep_fn: Callable[[float], None] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self._sleep = sleep_fn or sleep
        self._client = client
        if not self.api_key:
            raise RunpodPodConfigurationError(
                "RUNPOD_API_KEY is required for prime-rl training"
            )
        if is_retired_runpod_v1_url(self.base_url):
            raise RunpodPodConfigurationError(
                "RunPod REST API v1 is retired; use https://api.runpod.io/v2"
            )

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def _send_once(self, client: httpx.Client, method: str, url: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = client.request(method, url, headers=self._headers, **kwargs)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            # RunPod's body says why (a 422 names the field it refused; 403 names missing scopes).
            error_code, detail, missing_scope, errors = parse_runpod_error(exc.response)
            raw_detail = exc.response.text.strip()[:500]
            raise RunpodPodApiError(
                f"RunPod {method} {url} failed: {status} {raw_detail}",
                status_code=status,
                error_code=error_code,
                detail=detail,
                missing_scope=missing_scope,
                errors=errors,
                is_transient=status in TRANSIENT_HTTP_STATUSES,
            ) from exc
        except httpx.HTTPError as exc:
            raise RunpodPodApiError(
                f"RunPod {method} {url} failed: {exc}",
                is_transient=True,
            ) from exc
        if response.status_code == 204 or not response.content:
            return {}
        try:
            payload = response.json()
        except ValueError as exc:
            raise RunpodPodApiError("RunPod returned a non-JSON response") from exc
        if not isinstance(payload, dict):
            raise RunpodPodApiError("RunPod returned a non-object JSON response")
        return payload

    def _request(
        self,
        method: str,
        path: str,
        *,
        idempotent: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        attempts = 1 + (self.max_retries if idempotent else 0)
        for attempt in range(attempts):
            try:
                if self._client is not None:
                    return self._send_once(self._client, method, url, **kwargs)
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    return self._send_once(client, method, url, **kwargs)
            except RunpodPodApiError as exc:
                if not idempotent or not exc.is_transient or attempt + 1 >= attempts:
                    raise
                self._sleep(self.retry_backoff_seconds * (2**attempt))
        raise AssertionError("unreachable")

    def create(self, payload: Mapping[str, Any]) -> CreatedPod:
        """Create a Pod via POST /v2/pods; non-idempotent so never retried automatically."""
        response = self._request("POST", "pods", idempotent=False, json=dict(payload))
        pod_id = str(response.get("id") or "").strip()
        status = str(response.get("status") or "").strip().upper()
        if not pod_id:
            raise RunpodPodApiError("RunPod create response did not include id")
        return CreatedPod(pod_id=pod_id, status=status)

    def get(self, pod_id: str) -> dict[str, Any]:
        return self._request("GET", f"pods/{quote(pod_id, safe='')}", idempotent=True)

    def get_serverless_endpoint(self, endpoint_id: str) -> dict[str, Any]:
        """Read-only inspection of a Serverless endpoint via GET /v2/serverless/{id}."""
        return self._request("GET", f"serverless/{quote(endpoint_id, safe='')}", idempotent=True)

    def action(
        self,
        pod_id: str,
        action: PodActionName,
        *,
        stop_at: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"action": action}
        if stop_at is not None:
            body["stopAt"] = stop_at
        return self._request(
            "POST",
            f"pods/{quote(pod_id, safe='')}/action",
            idempotent=(action in ("stop", "terminate")),
            json=body,
        )

    def stop(self, pod_id: str) -> dict[str, Any]:
        return self.action(pod_id, "stop")

    def logs_url(self, pod_id: str) -> str:
        """Credential-free RunPod REST v2 pod log stream reference."""
        return f"{self.base_url}/pods/{quote(pod_id, safe='')}/logs"

    def serverless_worker_logs_url(self, endpoint_id: str, worker_id: str) -> str:
        """Credential-free RunPod REST v2 serverless worker log stream reference."""
        return (
            f"{self.base_url}/serverless/{quote(endpoint_id, safe='')}"
            f"/workers/{quote(worker_id, safe='')}/logs"
        )

    def find_owned_pod(self, name: str) -> dict[str, Any] | None:
        """Find a unique exact name among a bounded listing of account-owned Pods."""
        params: dict[str, str | int] = {"limit": 100}
        match = None
        cursors = set()
        for _ in range(self.LIST_MAX_PAGES):
            page = self._request("GET", "pods", idempotent=True, params=params)
            pods, pagination = page.get("pods"), page.get("pagination")
            if not isinstance(pods, list) or not isinstance(pagination, dict):
                raise RunpodPodApiError("RunPod did not return a paginated Pod list")
            for pod in pods:
                if not isinstance(pod, dict) or not isinstance(pod.get("name"), str):
                    raise RunpodPodApiError("RunPod returned an invalid listed Pod")
                if pod["name"] != name:
                    continue
                if match is not None or not isinstance(pod.get("id"), str) or not pod["id"]:
                    raise RunpodPodApiError("The persisted Pod name did not identify one resource")
                match = {"id": pod["id"], "name": name, "cost": pod.get("cost")}
            if pagination.get("hasNextPage") is False:
                return match
            cursor = pagination.get("nextCursor")
            if (
                pagination.get("hasNextPage") is not True
                or not isinstance(cursor, str)
                or not cursor
                or cursor in cursors
            ):
                raise RunpodPodApiError("RunPod returned an invalid Pod list cursor")
            cursors.add(cursor)
            params["cursor"] = cursor
        raise RunpodPodApiError("RunPod account Pod listing exceeded the recovery limit")

    def terminate(self, pod_id: str) -> None:
        self._request("DELETE", f"pods/{quote(pod_id, safe='')}", idempotent=True)

    def terminate_and_observe(self, pod_id: str, *, verify_get: bool = False) -> dict[str, Any]:
        """Terminate a Pod and report how release was observed."""
        verification = "delete_204"
        try:
            self.terminate(pod_id)
        except RunpodPodApiError as exc:
            if exc.status_code != 404:
                raise
            verification = "already_absent_404"
        if not verify_get:
            return {
                "pod_id": pod_id,
                "released": True,
                "verification": verification,
                "status": "TERMINATED",
            }
        try:
            state = self.get(pod_id)
        except RunpodPodApiError as exc:
            if exc.status_code == 404:
                return {
                    "pod_id": pod_id,
                    "released": True,
                    "verification": "get_404",
                    "status": "TERMINATED",
                }
            raise
        status = str(state.get("status") or "").upper()
        return {
            "pod_id": pod_id,
            "released": status == "TERMINATED",
            "verification": "pod_status_terminated" if status == "TERMINATED" else "delete_pending_observation",
            "status": status or "UNKNOWN",
        }

    def wait(
        self,
        pod_id: str,
        *,
        timeout_seconds: float,
        poll_interval_seconds: float,
        canceled: Callable[[], bool] | None = None,
        on_update: Callable[[Mapping[str, Any]], None] | None = None,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        now = clock or monotonic
        wait_step = sleep_fn or sleep
        deadline = now() + timeout_seconds
        interval = max(poll_interval_seconds, 0.1)
        while True:
            if canceled is not None and canceled():
                self.terminate(pod_id)
                return {"id": pod_id, "status": "CANCELED"}
            state = self.get(pod_id)
            if on_update is not None:
                on_update(state)
            status = str(state.get("status") or "").upper()
            if status in self.TERMINAL_STATUSES:
                return state
            if now() >= deadline:
                try:
                    self.terminate(pod_id)
                except RunpodPodApiError:
                    pass
                raise RunpodPodTimeoutError(
                    f"RunPod Pod {pod_id} exceeded the {timeout_seconds:g}s deadline"
                )
            wait_step(interval)
