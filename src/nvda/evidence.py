"""Durable evidence: JSON Lines logs, raw snapshot archive, decision store and the
outbox for central agent-event delivery. Everything lives under EVIDENCE_PATH (a named
Docker volume) so it survives restarts and can be collected after replay.

Files:
    predictions.jsonl       one line per POST /v1/predictions attempt (incl. failures)
    agent_events.jsonl      local agent trace (every tool call / decision)
    agent_receipts.jsonl    one line per POST /v1/agent-events attempt
    decisions/<session>/<event>.json   exact payload persisted BEFORE sending + receipt
    snapshots/<session>/<event>__<sha12>.json   raw received bars (write-once)
    outbox/*.json           evidence not yet accepted by the central API
"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_EVIDENCE_BYTES = 60 * 1024   # stay under the 64 KiB central limit


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe(name: str | None) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name or "none")[:100]


def _write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex[:6]}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class JsonlLog:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, obj: dict[str, Any]) -> None:
        line = json.dumps(obj, ensure_ascii=False, default=str)
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as fh:
            return [json.loads(l) for l in fh if l.strip()]


class Evidence:
    def __init__(self, root: Path, roll_no: str):
        self.root = Path(root)
        self.roll_no = roll_no
        self.root.mkdir(parents=True, exist_ok=True)
        self.predictions = JsonlLog(self.root / "predictions.jsonl")
        self.agent_events = JsonlLog(self.root / "agent_events.jsonl")
        self.agent_receipts = JsonlLog(self.root / "agent_receipts.jsonl")
        self.outbox = self.root / "outbox"
        self.outbox.mkdir(exist_ok=True)
        (self.root / "outbox_failed").mkdir(exist_ok=True)

    # ------------------------------------------------------------ snapshots
    def archive_snapshot(self, session_id: str, event_id: str | None, body: Any, sha: str | None) -> str:
        """Write the raw response once; a later repaired snapshot gets a different file."""
        d = self.root / "snapshots" / _safe(session_id)
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{_safe(event_id or 'warmup')}__{(sha or 'unhashable')[:12]}.json"
        if not p.exists():
            _write_json_atomic(p, {"received_at": utcnow(), "data_sha256": sha, "body": body})
        return str(p.relative_to(self.root))

    # ------------------------------------------------------------ decisions
    def decision_path(self, session_id: str, event_id: str) -> Path:
        return self.root / "decisions" / _safe(session_id) / f"{_safe(event_id)}.json"

    def load_decision(self, session_id: str, event_id: str) -> dict[str, Any] | None:
        p = self.decision_path(session_id, event_id)
        if p.exists():
            with open(p, encoding="utf-8") as fh:
                return json.load(fh)
        return None

    def save_decision(self, session_id: str, event_id: str, record: dict[str, Any]) -> None:
        _write_json_atomic(self.decision_path(session_id, event_id), record)

    # ------------------------------------------------------------ prediction attempts
    def log_prediction_attempt(self, payload: dict[str, Any], attempt_no: int, http_status: int | None,
                               receipt: dict[str, Any] | None, error: str | None) -> None:
        self.predictions.append({
            "timestamp_utc": utcnow(), "roll_no": self.roll_no,
            "session_id": payload.get("session_id"), "event_id": payload.get("event_id"),
            "attempt_no": attempt_no, "payload": payload, "http_status": http_status,
            "receipt": receipt, "error": error})

    # ------------------------------------------------------------ agent events
    def agent_event(self, *, session_id: str | None, event_id: str | None, action: str, outcome: str,
                    model_version: str | None, details: dict[str, Any], central: bool) -> str:
        evidence_id = f"{_safe(event_id or 'session')[:60]}-{action.lower()}-{uuid.uuid4().hex[:10]}"
        ts = utcnow()
        # round-trip through JSON (numpy/date → str) and replace NaN/inf with null
        details = _sanitize(json.loads(json.dumps(details, default=str)))
        self.agent_events.append({"timestamp_utc": ts, "roll_no": self.roll_no, "session_id": session_id,
                                  "event_id": event_id, "action": action, "outcome": outcome,
                                  "model_version": model_version, "details": details,
                                  "evidence_id": evidence_id})
        if central:
            envelope = {"schema_version": "1.0", "roll_no": self.roll_no, "session_id": session_id,
                        "event_id": event_id, "evidence_id": evidence_id, "timestamp_utc": ts,
                        "action": action, "outcome": outcome, "model_version": model_version,
                        "details": _shrink(details)}
            _write_json_atomic(self.outbox / f"{ts.replace(':', '')}_{evidence_id}.json", envelope)
        return evidence_id

    def pending_outbox(self) -> list[Path]:
        return sorted(self.outbox.glob("*.json"))

    def mark_outbox(self, path: Path, delivered: bool) -> None:
        if delivered:
            path.unlink(missing_ok=True)
        else:
            os.replace(path, self.root / "outbox_failed" / path.name)


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if obj == obj and obj not in (float("inf"), float("-inf")) else None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def _shrink(details: dict[str, Any]) -> dict[str, Any]:
    """Keep central evidence under the size limit by dropping the bulkiest keys first."""
    if len(json.dumps(details, default=str)) <= MAX_EVIDENCE_BYTES:
        return details
    d = dict(details)
    for key in sorted(d, key=lambda k: -len(json.dumps(d[k], default=str))):
        d[key] = "<omitted: see local agent_events.jsonl>"
        if len(json.dumps(d, default=str)) <= MAX_EVIDENCE_BYTES:
            break
    return d
