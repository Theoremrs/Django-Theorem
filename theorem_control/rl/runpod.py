"""RunPod Pod client (REST API v2) for prime-rl training and scientific jobs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from time import monotonic, sleep
from typing import Any
from urllib.parse import quote

import httpx


class RunpodPodConfigurationError(RuntimeError):
    """The control plane lacks a usable Pod API configuration."""


class RunpodPodApiError(RuntimeError):
    """The RunPod Pod API rejected a request or returned an invalid response."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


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
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._client = client
        if not self.api_key:
            raise RunpodPodConfigurationError(
                "RUNPOD_API_KEY is required for prime-rl training"
            )

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"

        def send(client: httpx.Client) -> dict[str, Any]:
            try:
                response = client.request(method, url, headers=self._headers, **kwargs)
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                # RunPod's body says why (a 422 names the field it refused).
                detail = exc.response.text.strip()[:500]
                raise RunpodPodApiError(
                    f"RunPod {method} {url} failed: {exc.response.status_code} {detail}",
                    status_code=exc.response.status_code,
                ) from exc
            except httpx.HTTPError as exc:
                raise RunpodPodApiError(f"RunPod {method} {url} failed: {exc}") from exc
            if response.status_code == 204 or not response.content:
                return {}
            try:
                payload = response.json()
            except ValueError as exc:
                raise RunpodPodApiError("RunPod returned a non-JSON response") from exc
            if not isinstance(payload, dict):
                raise RunpodPodApiError("RunPod returned a non-object JSON response")
            return payload

        if self._client is not None:
            return send(self._client)
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return send(client)

    def create(self, payload: Mapping[str, Any]) -> CreatedPod:
        response = self._request("POST", "pods", json=dict(payload))
        pod_id = str(response.get("id") or "").strip()
        status = str(response.get("status") or "").strip().upper()
        if not pod_id:
            raise RunpodPodApiError("RunPod create response did not include id")
        return CreatedPod(pod_id=pod_id, status=status)

    def get(self, pod_id: str) -> dict[str, Any]:
        return self._request("GET", f"pods/{quote(pod_id, safe='')}")

    def find_owned_pod(self, name: str) -> dict[str, Any] | None:
        """Find a unique exact name among a bounded listing of account-owned Pods."""
        params: dict[str, str | int] = {"limit": 100}
        match = None
        cursors = set()
        for _ in range(self.LIST_MAX_PAGES):
            page = self._request("GET", "pods", params=params)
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
        self._request("DELETE", f"pods/{quote(pod_id, safe='')}")

    def wait(
        self,
        pod_id: str,
        *,
        timeout_seconds: float,
        poll_interval_seconds: float,
        canceled: Callable[[], bool] | None = None,
        on_update: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        deadline = monotonic() + timeout_seconds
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
            if monotonic() >= deadline:
                try:
                    self.terminate(pod_id)
                except RunpodPodApiError:
                    pass
                raise RunpodPodTimeoutError(
                    f"RunPod Pod {pod_id} exceeded the {timeout_seconds:g}s deadline"
                )
            sleep(interval)
