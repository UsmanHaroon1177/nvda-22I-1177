"""Replay connection entered at runtime through the web pop-up (GET / -> POST /config/replay).

The environment (.env) path still works unchanged; this only lets the evaluator point the
running service at their own market API without SSH access. The connection (URL, token,
session id) is stored in the state volume so it survives restarts. The token is never
returned by any endpoint. Decision policy (drift / gate thresholds) stays frozen in config.py
and cannot be changed from here.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import Settings

FILE_NAME = "replay_config.json"


def path(settings: Settings) -> Path:
    return settings.state_path / FILE_NAME


def load(settings: Settings) -> dict[str, Any] | None:
    p = path(settings)
    if not p.exists():
        return None
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not all(cfg.get(k) for k in ("market_api_url", "market_api_token", "session_id")):
        return None
    return cfg


def save(settings: Settings, cfg: dict[str, Any]) -> None:
    settings.state_path.mkdir(parents=True, exist_ok=True)
    p = path(settings)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(p)


def clear(settings: Settings) -> None:
    p = path(settings)
    if p.exists():
        p.unlink()


def apply(settings: Settings, cfg: dict[str, Any]) -> Settings:
    """Settings for replay mode using the stored connection (everything else unchanged)."""
    return dataclasses.replace(settings, data_mode="replay",
                               market_api_url=cfg["market_api_url"].rstrip("/"),
                               market_api_token=cfg["market_api_token"],
                               session_id=cfg["session_id"])


def valid_url(url: str) -> bool:
    try:
        u = urlparse(url)
    except ValueError:
        return False
    return u.scheme in ("http", "https") and bool(u.netloc)


def public_view(settings: Settings, source: str) -> dict[str, Any]:
    """What GET /config/replay shows: never the token itself."""
    return {"mode": settings.data_mode, "source": source,
            "market_api_url": settings.market_api_url if settings.data_mode == "replay" else None,
            "session_id": settings.session_id if settings.data_mode == "replay" else None,
            "token_set": bool(settings.market_api_token) and settings.data_mode == "replay",
            "roll_no": settings.roll_no}
