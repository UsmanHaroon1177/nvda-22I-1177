"""HTTP client for the instructor's market API (bearer token on every request).

The client never logs the token. Errors are classified so the agent can apply the
contract's retry rules: transient (transport/429/5xx) → retry within the deadline;
401/403 (auth), 409 (closed/stale/conflict), 413/422 (contract) → log, no blind retry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from .config import HTTP_TIMEOUT_SECONDS

TRANSIENT = {429, 500, 502, 503, 504}


@dataclass
class Response:
    status: int | None            # None ⇒ transport error
    body: Any = None
    error: str | None = None
    retry_after: float | None = None

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300

    @property
    def transient(self) -> bool:
        return self.status is None or self.status in TRANSIENT


class MarketClient:
    def __init__(self, base_url: str, token: str, http: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self._token = token
        self.http = http or httpx.Client(timeout=HTTP_TIMEOUT_SECONDS)

    def _headers(self, post: bool = False) -> dict[str, str]:
        h = {"Accept": "application/json"}
        if self._token:                     # URL-only connection: open server, no bearer token
            h["Authorization"] = f"Bearer {self._token}"
        if post:
            h["Content-Type"] = "application/json"
        return h

    def _call(self, method: str, path: str, **kw) -> Response:
        try:
            r = self.http.request(method, f"{self.base_url}{path}", **kw)
        except httpx.HTTPError as exc:
            return Response(status=None, error=f"{type(exc).__name__}: {exc}")
        try:
            body = r.json()
        except ValueError:
            body = {"raw": r.text[:500]}
        ra = r.headers.get("Retry-After")
        retry_after = None
        if ra:
            try:
                retry_after = float(ra)
            except ValueError:
                retry_after = None
        err = None if r.is_success else (body.get("error_code") if isinstance(body, dict) else None) or f"HTTP {r.status_code}"
        return Response(status=r.status_code, body=body, error=err, retry_after=retry_after)

    def session(self) -> Response:
        return self._call("GET", "/v1/session", headers=self._headers())

    def bars(self, limit: int) -> Response:
        return self._call("GET", "/v1/bars", params={"limit": limit}, headers=self._headers())

    def submit_prediction(self, payload: dict[str, Any]) -> Response:
        return self._call("POST", "/v1/predictions", json=payload, headers=self._headers(post=True))

    def submit_agent_event(self, payload: dict[str, Any]) -> Response:
        return self._call("POST", "/v1/agent-events", json=payload, headers=self._headers(post=True))
