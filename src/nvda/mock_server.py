"""Student-built mock of the instructor's central API (contract v1 + v2 agent-events).

Used ONLY for development and tests — it never contacts the real instructor service.
It replays rows from the local development CSV: the first `warmup` rows are visible in
WAITING, and each OPEN event releases one more completed bar. Scenarios inject the kinds
of changes the instructor may apply:
    clean      — unchanged CSV rows
    shift      — from event `shift_at` returns are scaled ×4 and volume ×3 (drift)
    malformed  — event `bad_at` has a null close on the as-of bar (repaired next event)
                 plus a duplicated earlier date
Timing: `manual` (POST /mock/advance moves the phase) or `auto` (wall-clock windows).
"""
from __future__ import annotations

import copy
import os
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

from .data import load_csv

REQUIRED_PRED = ["schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date",
                 "status", "direction", "probability_up", "model_version", "model_sha256", "trained_through",
                 "data_sha256", "drift_detected", "reason_code"]
REQUIRED_EVID = ["schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc",
                 "action", "outcome", "model_version", "details"]
ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE",
           "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _err(code: int, error_code: str, msg: str):
    return JSONResponse({"error_code": error_code, "message": msg}, status_code=code)


class MockMarket:
    def __init__(self, df: pd.DataFrame, *, token: str = "dev-token", session_id: str = "mock-01",
                 roll_no: str | None = None, warmup: int = 500, n_events: int = 10, scenario: str = "clean",
                 shift_at: int = 3, bad_at: int = 2, timing: str = "manual", waiting_s: float = 5,
                 open_s: float = 30, closed_s: float = 3, fail_first_posts: int = 0, poll_seconds: int = 1):
        self.token, self.session_id, self.roll_no = token, session_id, roll_no
        self.warmup, self.n_events, self.scenario = warmup, n_events, scenario
        self.shift_at, self.bad_at = shift_at, bad_at
        self.timing, self.waiting_s, self.open_s, self.closed_s = timing, waiting_s, open_s, closed_s
        self.fail_first_posts = fail_first_posts
        self.poll_seconds = poll_seconds
        if warmup + n_events >= len(df):
            raise ValueError("CSV too short for warmup + events")
        self.rows = self._apply_scenario(df.reset_index(drop=True).copy())
        self.step = 0               # 0=WAITING, then OPEN/CLOSED alternating, last=FINISHED
        self.t_start = time.time()
        self.predictions: dict[tuple, dict[str, Any]] = {}
        self.evidence: dict[tuple, dict[str, Any]] = {}
        self.post_count = 0
        self.lock = threading.Lock()
        self.deadlines: dict[str, float] = {}

    # ------------------------------------------------------------ data
    def _apply_scenario(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.scenario == "shift":
            start = self.warmup + self.shift_at - 1
            r = np.log(df["close"]).diff().fillna(0).to_numpy()
            close = df["close"].to_numpy(dtype=float).copy()
            for i in range(start, len(df)):
                close[i] = close[i - 1] * np.exp(4 * r[i])
            scale = close / df["close"].to_numpy(dtype=float)
            for c in ("open", "high", "low"):
                df[c] = df[c] * scale
            df["close"] = close
            df.loc[start:, "volume"] = (df.loc[start:, "volume"] * 3).astype(int)
        return df

    def visible(self, event_index: int | None) -> list[dict[str, Any]]:
        upto = self.warmup + (event_index or 0)
        bars = [{"date": r.date, "open": float(r.open), "high": float(r.high), "low": float(r.low),
                 "close": float(r.close), "volume": int(r.volume)}
                for r in self.rows.iloc[:upto].itertuples(index=False)]
        if self.scenario == "malformed" and event_index == self.bad_at:
            bars[-1] = {**bars[-1], "close": None}           # unsafe as-of bar
            bars.insert(-5, copy.deepcopy(bars[-6]))         # duplicate earlier date
        return bars

    # ------------------------------------------------------------ phase machine
    def _auto_step(self) -> int:
        el = time.time() - self.t_start
        if el < self.waiting_s:
            return 0
        el -= self.waiting_s
        per = self.open_s + self.closed_s
        k = int(el // per)
        if k >= self.n_events:
            return 2 * self.n_events + 1
        return 1 + 2 * k + (0 if el - k * per < self.open_s else 1)

    def current(self) -> dict[str, Any]:
        step = self._auto_step() if self.timing == "auto" else self.step
        if step == 0:
            return {"phase": "WAITING", "event_index": None}
        if step >= 2 * self.n_events + 1:
            return {"phase": "FINISHED", "event_index": self.n_events}
        k = (step - 1) // 2 + 1
        return {"phase": "OPEN" if (step - 1) % 2 == 0 else "CLOSED", "event_index": k}

    def advance(self) -> dict[str, Any]:
        self.step = min(self.step + 1, 2 * self.n_events + 1)
        return self.session()

    def session(self) -> dict[str, Any]:
        cur = self.current()
        phase, k = cur["phase"], cur["event_index"]
        if phase == "WAITING":
            return {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": "WAITING",
                    "as_of": None, "next_session": None, "event_id": None, "deadline_utc": None,
                    "poll_seconds": self.poll_seconds, "evidence_deadline_utc": None}
        as_of = self.rows["date"].iloc[self.warmup + k - 1]
        if phase == "FINISHED":
            return {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": "FINISHED",
                    "as_of": self.rows["date"].iloc[self.warmup + k], "next_session": None, "event_id": None,
                    "deadline_utc": None, "poll_seconds": self.poll_seconds,
                    "evidence_deadline_utc": _iso(time.time() + 600)}
        eid = f"evt-{k:04d}"
        if eid not in self.deadlines:
            self.deadlines[eid] = time.time() + (self.open_s if self.timing == "auto" else 90)
        return {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": phase,
                "as_of": as_of, "next_session": self.rows["date"].iloc[self.warmup + k], "event_id": eid,
                "deadline_utc": _iso(self.deadlines[eid]), "poll_seconds": self.poll_seconds,
                "evidence_deadline_utc": None}

    def bars(self, limit: int) -> dict[str, Any]:
        s = self.session()
        cur = self.current()
        k = cur["event_index"]
        if cur["phase"] == "FINISHED":
            k = self.n_events + 1          # final target-day bar is now visible
        b = self.visible(k)[-limit:]
        return {"session_id": self.session_id, "event_id": s["event_id"], "as_of": s["as_of"] if k else None,
                "bars": b}

    # ------------------------------------------------------------ submissions
    def submit_prediction(self, p: dict[str, Any]):
        with self.lock:
            self.post_count += 1
            if self.post_count <= self.fail_first_posts:
                return _err(503, "UNAVAILABLE", "injected transient failure")
            missing = [k for k in REQUIRED_PRED if k not in p]
            if missing:
                return _err(422, "INVALID_PAYLOAD", f"missing {missing}")
            if self.roll_no and p["roll_no"] != self.roll_no:
                return _err(403, "IDENTITY_MISMATCH", "roll_no does not match token")
            if p["session_id"] != self.session_id:
                return _err(403, "IDENTITY_MISMATCH", "session mismatch")
            if p["status"] == "PREDICTED":
                pr = p["probability_up"]
                if not isinstance(pr, (int, float)) or not 0 <= pr <= 1:
                    return _err(422, "INVALID_PAYLOAD", "probability_up out of range")
                if p["direction"] != ("UP" if pr > 0.5 else "DOWN"):
                    return _err(422, "INVALID_PAYLOAD", "direction inconsistent with probability_up")
            elif p["status"] == "ABSTAINED":
                if p["direction"] is not None or p["probability_up"] is not None:
                    return _err(422, "INVALID_PAYLOAD", "abstention must have null direction/probability")
            else:
                return _err(422, "INVALID_PAYLOAD", "bad status")
            key = (p["session_id"], p["roll_no"], p["event_id"])
            if key in self.predictions:
                prev = self.predictions[key]
                if prev["payload"] == p:
                    return JSONResponse(prev["receipt"], status_code=200)
                return _err(409, "CONFLICT", "conflicting duplicate submission")
            s = self.session()
            if s["phase"] != "OPEN" or s["event_id"] != p["event_id"]:
                return _err(409, "EVENT_CLOSED", "event is not open")
            if p["as_of"] != s["as_of"] or p["target_date"] != s["next_session"]:
                return _err(422, "INVALID_PAYLOAD", "as_of/target_date mismatch")
            receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _iso(time.time()), "status": "ACCEPTED"}
            self.predictions[key] = {"payload": p, "receipt": receipt}
            return JSONResponse(receipt, status_code=201)

    def submit_evidence(self, e: dict[str, Any], size: int):
        with self.lock:
            if size > 64 * 1024:
                return _err(413, "TOO_LARGE", "body exceeds 64 KiB")
            missing = [k for k in REQUIRED_EVID if k not in e]
            if missing or e.get("action") not in ACTIONS or not isinstance(e.get("details"), dict) \
                    or not e.get("evidence_id") or len(e["evidence_id"]) > 128 or not e.get("outcome"):
                return _err(422, "INVALID_PAYLOAD", f"invalid evidence (missing={missing})")
            if e["session_id"] != self.session_id:
                return _err(403, "IDENTITY_MISMATCH", "session mismatch")
            key = (e["session_id"], e["roll_no"], e["evidence_id"])
            if key in self.evidence:
                prev = self.evidence[key]
                if prev["payload"] == e:
                    return JSONResponse(prev["receipt"], status_code=200)
                return _err(409, "CONFLICT", "evidence_id reused")
            receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _iso(time.time()), "status": "ACCEPTED"}
            self.evidence[key] = {"payload": e, "receipt": receipt}
            return JSONResponse(receipt, status_code=201)


def create_mock_app(market: MockMarket) -> FastAPI:
    app = FastAPI(title="Mock instructor market API (development only)")

    def authed(authorization: str | None) -> bool:
        return authorization == f"Bearer {market.token}"

    @app.get("/v1/session")
    def session(authorization: str | None = Header(None)):
        if not authed(authorization):
            return _err(401, "UNAUTHORIZED", "invalid credentials")
        return market.session()

    @app.get("/v1/bars")
    def bars(limit: int = 750, authorization: str | None = Header(None)):
        if not authed(authorization):
            return _err(401, "UNAUTHORIZED", "invalid credentials")
        if not 1 <= limit <= 1500:
            return _err(422, "INVALID_LIMIT", "limit must be 1..1500")
        return market.bars(limit)

    @app.post("/v1/predictions")
    async def predictions(request: Request, authorization: str | None = Header(None)):
        if not authed(authorization):
            return _err(401, "UNAUTHORIZED", "invalid credentials")
        try:
            body = await request.json()
        except Exception:
            return _err(422, "INVALID_JSON", "body is not JSON")
        return market.submit_prediction(body)

    @app.post("/v1/agent-events")
    async def agent_events(request: Request, authorization: str | None = Header(None)):
        if not authed(authorization):
            return _err(401, "UNAUTHORIZED", "invalid credentials")
        raw = await request.body()
        try:
            body = await request.json()
        except Exception:
            return _err(422, "INVALID_JSON", "body is not JSON")
        return market.submit_evidence(body, len(raw))

    @app.post("/mock/advance")
    def advance():
        return market.advance()

    @app.get("/mock/state")
    def state():
        return {"session": market.session(), "predictions": [v for v in market.predictions.values()],
                "evidence_count": len(market.evidence)}

    return app


def app_from_env() -> FastAPI:  # used by the compose `mock` service
    df = load_csv(os.environ.get("MOCK_CSV", "/data/nvda.csv"))
    market = MockMarket(
        df, token=os.environ.get("MOCK_TOKEN", "dev-token"), session_id=os.environ.get("MOCK_SESSION_ID", "mock-01"),
        roll_no=os.environ.get("MOCK_ROLL_NO") or None, warmup=int(os.environ.get("MOCK_WARMUP", len(df) - 40)),
        n_events=int(os.environ.get("MOCK_EVENTS", 30)), scenario=os.environ.get("MOCK_SCENARIO", "shift"),
        shift_at=int(os.environ.get("MOCK_SHIFT_AT", 5)), bad_at=int(os.environ.get("MOCK_BAD_AT", 3)),
        timing=os.environ.get("MOCK_TIMING", "auto"), waiting_s=float(os.environ.get("MOCK_WAITING_S", 20)),
        open_s=float(os.environ.get("MOCK_OPEN_S", 20)), closed_s=float(os.environ.get("MOCK_CLOSED_S", 5)),
        fail_first_posts=int(os.environ.get("MOCK_FAIL_FIRST_POSTS", 1)),
        poll_seconds=int(os.environ.get("MOCK_POLL_SECONDS", 2)))
    return create_mock_app(market)
