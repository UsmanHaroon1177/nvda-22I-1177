"""Operational agent: observes the market API and its own monitoring, chooses tools and
executes them, persisting a trace of every decision.

Tools (each call is recorded with the contract's action enum):
    FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT,
    PREDICT, SUBMIT, ABSTAIN, ERROR

Decision policy per OPEN event (deterministic, no LLM):
    1. FETCH bars; discard if session/event/as_of disagree with the session response.
    2. VALIDATE; archive raw snapshot; merge valid rows into history (snapshot authoritative).
    3. Settle matured outcomes of earlier predictions (labels only when both closes valid).
    4. DRIFT_CHECK (data KS tests + matured-outcome bias). A *new actionable* alert
       (rising edge, or still active after RETRAIN_COOLDOWN_EVENTS) ⇒ RETRAIN_REQUESTED,
       executed in a background thread so polling/submission never wait on training.
       A blocked request (too few labels) is remembered and retried on later events.
    5. PREDICT with the serving model, or ABSTAIN with INVALID_DATA / INSUFFICIENT_DATA /
       MODEL_UNAVAILABLE.
    6. SUBMIT: persist the exact payload first, then POST with retries until the deadline;
       restarts resend the identical payload, never a new forecast.

Agent states (exposed on /agent/status): STARTING, BOOTSTRAPPING, OFFLINE_READY, WAITING,
PROCESSING, SUBMITTED, ABSTAINED, CLOSED, FINISHED, ERROR, CONFIG_ERROR.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import metrics as MX
from .client import MarketClient, Response
from .config import (MIN_VALID_ROWS_FOR_PREDICTION, RETRAIN_COOLDOWN_EVENTS, SCHEMA_VERSION,
                     SUBMIT_SAFETY_SECONDS, SYMBOL, Settings)
from .data import COLUMNS, data_sha256, load_csv, merge_history, scale_consistent, validate_bars
from .drift import assess
from .evidence import Evidence, utcnow
from .features import baseline_probability, latest_features, make_labels
from .model import predict_proba
from .registry import Registry, atomic_write_json
from .training import InsufficientData, run_training

log = logging.getLogger("nvda.agent")


def parse_ts(s: str | None) -> float | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()


class Agent:
    def __init__(self, settings: Settings, client: MarketClient | None = None,
                 sleep=None, clock=time.time):
        self.s = settings
        settings.ensure_dirs()
        self.registry = Registry(settings.state_path)
        self.evidence = Evidence(settings.evidence_path, settings.roll_no)
        self.client = client
        # default sleep wakes up early when stop() is called, so a connection switch is fast
        self.sleep = sleep or (lambda seconds: self._stop.wait(seconds))
        self.clock = clock
        self.replay = settings.data_mode == "replay"
        self.state_file = settings.state_path / "agent_state.json"
        self.history_file = settings.state_path / "history.csv"
        self._lock = threading.RLock()
        self._train_lock = threading.Lock()
        self._train_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.st: dict[str, Any] = self._load_state()
        self.history: pd.DataFrame = self._load_history()
        self.latest_prediction: dict[str, Any] | None = self.st.get("latest_prediction")
        self.session_finished = False
        self.evidence_deadline: float | None = None

    # ================================================================ persistence
    def _load_state(self) -> dict[str, Any]:
        if self.state_file.exists():
            return json.loads(self.state_file.read_text(encoding="utf-8"))
        return {"last_event_id": None, "state": "STARTING", "last_action": None,
                "drift_detected": False, "drift_active": False, "last_receipt_id": None,
                "events_seen": 0, "last_retrain_trigger_event": None, "retrain_pending": None,
                "pending_outcomes": [], "matured": [], "latest_prediction": None,
                "warmed_up": False}

    def _save_state(self) -> None:
        with self._lock:
            atomic_write_json(self.state_file, {**self.st, "latest_prediction": self.latest_prediction})

    def _load_history(self) -> pd.DataFrame:
        if self.history_file.exists():
            return pd.read_csv(self.history_file, dtype={"date": str})
        return pd.DataFrame(columns=COLUMNS)

    def _save_history(self) -> None:
        tmp = self.history_file.with_suffix(".tmp")
        self.history.to_csv(tmp, index=False)
        tmp.replace(self.history_file)

    # ================================================================ helpers
    def set_state(self, state: str, action: str | None = None) -> None:
        self.st["state"] = state
        if action:
            self.st["last_action"] = action
        MX.set_state(state)

    def event(self, action: str, outcome: str, details: dict[str, Any], event_id: str | None = None,
              session_id: str | None = None) -> str:
        """Record one tool call locally and (replay only) queue it for central delivery."""
        self.st["last_action"] = action
        serving = self.registry.serving_version
        return self.evidence.agent_event(
            session_id=session_id or self.s.session_id or ("offline" if not self.replay else None),
            event_id=event_id, action=action, outcome=outcome, model_version=serving,
            details=details, central=self.replay)

    def status(self) -> dict[str, Any]:
        return {"roll_no": self.s.roll_no, "last_event_id": self.st.get("last_event_id"),
                "state": self.st.get("state"), "last_action": self.st.get("last_action"),
                "model_version": self.registry.serving_version,
                "drift_detected": bool(self.st.get("drift_detected")),
                "last_receipt_id": self.st.get("last_receipt_id"),
                "mode": self.s.data_mode, "retrain_in_progress": self.training_running,
                "retrain_pending": self.st.get("retrain_pending"),
                "matured_outcomes": len(self.st.get("matured", []))}

    @property
    def training_running(self) -> bool:
        return self._train_thread is not None and self._train_thread.is_alive()

    def _refresh_model_metrics(self) -> None:
        m = self.registry.load_serving()
        MX.set_model(m["version"] if m else None, m["sha256"] if m else None)

    # ================================================================ bootstrap
    def bootstrap(self) -> None:
        """Load (or train) the offline model and seed history from the development CSV."""
        self.set_state("BOOTSTRAPPING")
        if self.history.empty and self.s.dataset_path.exists():
            self.history = load_csv(self.s.dataset_path)
            self._save_history()
            self.event("FETCH", "LOADED_DEV_CSV", {"path": str(self.s.dataset_path), "rows": len(self.history),
                                                   "first": self.history["date"].min(),
                                                   "last": self.history["date"].max()})
        if self.registry.load_serving() is None and not self.history.empty:
            self.event("RETRAIN_REQUESTED", "BOOTSTRAP", {"reason": "no serving model in registry"})
            self._train(trigger="bootstrap", event_id=None, as_of=None, trigger_evidence=None)
        self._refresh_model_metrics()
        self._save_state()

    # ================================================================ main loops
    def run(self) -> None:
        try:
            if self.replay:
                self.s.validate_for_replay()
        except RuntimeError as exc:
            self.set_state("CONFIG_ERROR", "ERROR")
            self.event("ERROR", "CONFIG_ERROR", {"message": str(exc)})
            log.error("%s", exc)
            return
        self.bootstrap()
        if not self.replay:
            self.offline_once()
            return
        threading.Thread(target=self._evidence_loop, name="evidence-delivery", daemon=True).start()
        self.replay_loop()

    def stop(self) -> None:
        self._stop.set()

    # ---------------------------------------------------------------- offline
    def offline_once(self) -> dict[str, Any]:
        """Offline mode: no central calls. Produce a local decision for the last CSV bar so
        every endpoint and metric is exercised without credentials."""
        bars = self.history.to_dict(orient="records")
        as_of = self.history["date"].max() if not self.history.empty else None
        payload, _ = self._decide({"session_id": "offline", "event_id": None, "as_of": as_of,
                                   "next_session": None}, bars, event_id=None)
        self.latest_prediction = payload
        self.set_state("OFFLINE_READY")
        self._save_state()
        return payload

    # ---------------------------------------------------------------- replay
    def replay_loop(self) -> None:
        poll = self.s.poll_seconds
        while not self._stop.is_set():
            resp = self.client.session()
            if not resp.ok:
                MX.POLL_ERRORS.inc()
                if resp.status in (401, 403):
                    self.set_state("CONFIG_ERROR")
                    self.event("ERROR", f"SESSION_HTTP_{resp.status}", {"error": resp.error})
                self.sleep(resp.retry_after or poll)
                continue
            sess = resp.body
            poll = float(sess.get("poll_seconds") or self.s.poll_seconds)
            if sess.get("evidence_deadline_utc"):
                self.evidence_deadline = parse_ts(sess["evidence_deadline_utc"])
            if sess.get("session_id") != self.s.session_id:
                self.set_state("ERROR")
                self.event("ERROR", "SESSION_MISMATCH", {"expected": self.s.session_id,
                                                          "received": sess.get("session_id")})
                self.sleep(poll)
                continue
            try:
                self.handle_session(sess)
            except Exception as exc:  # never let one event kill the listener
                log.exception("event handling failed")
                self.set_state("ERROR")
                self.event("ERROR", "UNHANDLED_EXCEPTION", {"error": repr(exc)}, event_id=sess.get("event_id"))
            self._save_state()
            if self.session_finished:
                self.set_state("FINISHED")
                break
            self.sleep(poll)
        # keep delivering evidence until the cutoff; the process itself keeps serving the API

    def handle_session(self, sess: dict[str, Any]) -> None:
        phase = sess.get("phase")
        eid = sess.get("event_id")
        if phase == "WAITING":
            self.set_state("WAITING")
            if not self.st.get("warmed_up"):
                self._warmup()
        elif phase == "OPEN" and eid:
            existing = self.evidence.load_decision(sess["session_id"], eid)
            if existing and existing.get("receipt"):
                self.set_state("SUBMITTED" if existing["payload"]["status"] == "PREDICTED" else "ABSTAINED")
                return                                   # already accepted: repeated poll
            if existing:                                 # crash between persist and receipt
                self._submit(existing["payload"], sess, resume=True)
                return
            self.process_event(sess)
        elif phase == "CLOSED":
            self.set_state("CLOSED")
            if eid:
                existing = self.evidence.load_decision(sess["session_id"], eid)
                if existing and not existing.get("receipt"):
                    self._submit(existing["payload"], sess, resume=True, closed=True)
        elif phase == "FINISHED":
            self._finish(sess)

    def _warmup(self) -> None:
        r = self.client.bars(self.s.bars_limit)
        if not r.ok or not isinstance(r.body, dict):
            MX.POLL_ERRORS.inc()
            return
        bars = r.body.get("bars") or []
        rep = validate_bars(bars)
        sha = data_sha256(bars)
        ref = self.evidence.archive_snapshot(self.s.session_id, None, r.body, sha)
        continuous = scale_consistent(self.history, rep.valid)
        self.history = merge_history(self.history, rep.valid, [b.get("date") for b in bars if isinstance(b, dict)])
        self._save_history()
        self.st["warmed_up"] = True
        self.event("FETCH", "WARMUP", {"rows": len(bars), "valid": int(len(rep.valid)), "snapshot": ref,
                                       "data_sha256": sha, "validation": rep.summary(),
                                       "continuous_with_dev_history": continuous,
                                       "history_rows": int(len(self.history))})
        if not continuous:
            # Replay data does not connect to the development CSV (date gap or different
            # adjustment basis): retrain on the visible replay history before the first
            # scored event; the quality gate still decides whether it may serve.
            self.request_retrain(trigger_evidence=None, event_id=None, reason="warmup_rebase",
                                 as_of=self.history["date"].max() if len(self.history) else None)

    def _finish(self, sess: dict[str, Any]) -> None:
        r = self.client.bars(self.s.bars_limit)
        if r.ok and isinstance(r.body, dict):
            bars = r.body.get("bars") or []
            rep = validate_bars(bars)
            sha = data_sha256(bars)
            self.evidence.archive_snapshot(self.s.session_id, "final", r.body, sha)
            self.history = merge_history(self.history, rep.valid,
                                         [b.get("date") for b in bars if isinstance(b, dict)])
            self._save_history()
            settled = self._settle_outcomes()
            self.event("FETCH", "FINAL_SNAPSHOT", {"as_of": sess.get("as_of"), "settled": settled,
                                                   "matured_total": len(self.st["matured"])})
        self.session_finished = True
        self.set_state("FINISHED")

    # ================================================================ one OPEN event
    def process_event(self, sess: dict[str, Any]) -> dict[str, Any] | None:
        t0 = time.perf_counter()
        eid, as_of = sess["event_id"], sess.get("as_of")
        self.set_state("PROCESSING", "FETCH")
        r = self.client.bars(self.s.bars_limit)
        if not r.ok or not isinstance(r.body, dict):
            MX.POLL_ERRORS.inc()
            self.event("FETCH", "FAILED", {"http_status": r.status, "error": r.error}, event_id=eid)
            return None                                  # re-poll; deadline still governs
        body = r.body
        if (body.get("session_id"), body.get("event_id"), body.get("as_of")) != (sess["session_id"], eid, as_of):
            self.event("FETCH", "EVENT_MISMATCH_DISCARDED",
                       {"session": [sess["session_id"], eid, as_of],
                        "bars": [body.get("session_id"), body.get("event_id"), body.get("as_of")]}, event_id=eid)
            return None
        bars = body.get("bars") if isinstance(body.get("bars"), list) else []
        self.st["events_seen"] = int(self.st.get("events_seen", 0)) + 1
        self.st["last_event_id"] = eid
        payload, decision = self._decide(sess, bars, event_id=eid, raw_body=body)
        MX.LATENCY.observe(time.perf_counter() - t0)
        self._submit(payload, sess)
        MX.LAST_EVENT_TS.set(time.time())
        return decision

    # ---------------------------------------------------------------- decision core
    def _decide(self, sess: dict[str, Any], bars: list[Any], event_id: str | None,
                raw_body: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
        session_id = sess.get("session_id")
        as_of = sess.get("as_of")
        sha = data_sha256(bars)
        snap_ref = None
        if self.replay:
            snap_ref = self.evidence.archive_snapshot(session_id, event_id, raw_body, sha)
        self.event("FETCH", "OK", {"rows": len(bars), "as_of": as_of, "data_sha256": sha,
                                   "snapshot": snap_ref}, event_id=event_id, session_id=session_id)

        # ---- VALIDATE
        rep = validate_bars(bars)
        summary = rep.summary()
        MX.INVALID_LAST.set(rep.n_invalid)
        if rep.n_invalid:
            MX.VALIDATION_FAILURES.inc(rep.n_invalid)
        asof_valid = as_of is not None and as_of in set(rep.valid["date"])
        latest_ok = asof_valid and rep.valid["date"].max() == as_of
        self.event("VALIDATE", "PASS" if not rep.n_invalid else ("FAIL_ASOF" if not latest_ok else "FAIL_ROWS_DROPPED"),
                   {**summary, "as_of_valid": bool(latest_ok),
                    "issues": rep.issues[:25], "policy": "invalid rows excluded, never repaired"},
                   event_id=event_id, session_id=session_id)
        if self.replay:
            self.history = merge_history(self.history, rep.valid,
                                         [b.get("date") for b in bars if isinstance(b, dict)])
            self._save_history()
        settled = self._settle_outcomes()
        hist = self.history[self.history["date"] <= as_of] if as_of else self.history

        # ---- DRIFT_CHECK
        drift = assess(hist, self.st.get("matured", []))
        self._record_drift(drift, event_id, session_id, settled, as_of)

        # ---- PREDICT / ABSTAIN
        serving = self.registry.load_serving()
        reason, prob = "OK", None
        if not latest_ok:
            reason = "INVALID_DATA"
        elif serving is None:
            reason = "MODEL_UNAVAILABLE"
        elif len(hist) < MIN_VALID_ROWS_FOR_PREDICTION:
            reason = "INSUFFICIENT_DATA"
        else:
            feats = latest_features(hist)
            base_p = baseline_probability(make_labels(hist).dropna())
            if feats is None:
                reason = "INSUFFICIENT_DATA"
            else:
                try:
                    prob = float(predict_proba(serving["artifact"]["pipeline"], feats, base_p)[0])
                    if not np.isfinite(prob) or not 0 <= prob <= 1:
                        raise ValueError(f"invalid probability {prob}")
                except Exception as exc:
                    self.event("ERROR", "PREDICT_FAILED", {"error": repr(exc), "model": serving["version"]},
                               event_id=event_id, session_id=session_id)
                    if self.registry.rollback(f"prediction failed: {exc!r}"):
                        serving = self.registry.load_serving()
                        try:
                            prob = float(predict_proba(serving["artifact"]["pipeline"], feats, base_p)[0])
                        except Exception:
                            prob = None
                    if prob is None:
                        reason = "MODEL_UNAVAILABLE"
        status = "PREDICTED" if prob is not None else "ABSTAINED"
        meta = serving["meta"] if serving else {}
        payload = {
            "schema_version": SCHEMA_VERSION, "roll_no": self.s.roll_no, "session_id": session_id,
            "event_id": event_id, "symbol": SYMBOL, "as_of": as_of, "target_date": sess.get("next_session"),
            "status": status,
            "direction": ("UP" if prob > 0.5 else "DOWN") if prob is not None else None,
            "probability_up": round(prob, 6) if prob is not None else None,
            "model_version": serving["version"] if serving else None,
            "model_sha256": serving["sha256"] if serving else None,
            "trained_through": meta.get("trained_through"),
            "data_sha256": sha,
            "drift_detected": bool(drift["detected"]),
            "reason_code": reason,
        }
        if payload["trained_through"] and as_of and payload["trained_through"] > as_of:
            # would claim a training cutoff in the future of this event: refuse to use it
            payload.update(status="ABSTAINED", direction=None, probability_up=None, reason_code="MODEL_UNAVAILABLE")
            status, prob = "ABSTAINED", None
            # self-heal: train a model whose cutoff respects this event instead of abstaining forever
            if event_id and not self.training_running:
                self.request_retrain(trigger_evidence=None, event_id=event_id,
                                     reason="model_cutoff_after_as_of", as_of=as_of)
        if status == "PREDICTED":
            MX.LAST_PROB.set(prob)
            labels = make_labels(hist).dropna()
            self.event("PREDICT", "OK", {"probability_up": payload["probability_up"], "direction": payload["direction"],
                                         "model_sha256": payload["model_sha256"],
                                         "trained_through": payload["trained_through"],
                                         "baseline_probability": baseline_probability(labels)},
                       event_id=event_id, session_id=session_id)
            if event_id and as_of:
                self.st.setdefault("pending_outcomes", []).append({
                    "event_id": event_id, "as_of": as_of, "target_date": sess.get("next_session"),
                    "probability_up": prob, "baseline_probability": baseline_probability(labels),
                    "model_version": payload["model_version"]})
        else:
            self.event("ABSTAIN", reason, {"reason_code": reason, "validation": summary,
                                           "as_of_valid": bool(latest_ok)},
                       event_id=event_id, session_id=session_id)
        self.latest_prediction = payload
        self._save_state()
        return payload, {"drift": drift, "validation": summary}

    def _record_drift(self, drift: dict[str, Any], event_id, session_id, settled: int,
                      as_of: str | None) -> None:
        d, b = drift["data"], drift["bias"]
        MX.DRIFT.set(1 if drift["detected"] else 0)
        MX.BIAS.set(1 if b.get("detected") else 0)
        if d.get("evaluated"):
            MX.DRIFT_STAT.set(d["statistic"])
            MX.DRIFT_PVALUE.set(d["min_pvalue"])
            for name, t in d["tests"].items():
                MX.DRIFT_SERIES.labels(series=name).set(t["statistic"])
        if b.get("evaluated"):
            MX.MATURED_BRIER.labels(model="model").set(b["model_brier"])
            MX.MATURED_BRIER.labels(model="baseline").set(b["baseline_brier"])
        MX.MATURED_TOTAL.set(len(self.st.get("matured", [])))
        details = {"statistic": d.get("statistic"), "threshold": d.get("threshold_pvalue"),
                   "min_pvalue": d.get("min_pvalue"), "window": d.get("window"),
                   "tests": d.get("tests"), "data_evaluated": d.get("evaluated"),
                   "bias": b, "newly_matured": settled}
        drift_eid = self.event("DRIFT_CHECK", "DETECTED" if drift["detected"] else "NOT_DETECTED", details,
                               event_id=event_id, session_id=session_id)
        was_active = bool(self.st.get("drift_active"))
        self.st["drift_detected"] = bool(drift["detected"])
        self.st["drift_active"] = bool(drift["detected"])
        n = int(self.st.get("events_seen", 0))
        last = self.st.get("last_retrain_trigger_event")
        actionable = drift["detected"] and (not was_active or last is None or n - last >= RETRAIN_COOLDOWN_EVENTS)
        if actionable:
            self.st["last_retrain_trigger_event"] = n
            self.request_retrain(trigger_evidence=drift_eid, event_id=event_id,
                                 reason="bias" if b.get("detected") else "data_drift", as_of=as_of)
        elif self.st.get("retrain_pending"):
            pend = self.st["retrain_pending"]
            self.request_retrain(trigger_evidence=pend["trigger_evidence"], event_id=event_id,
                                 reason=f"resume_blocked:{pend['reason']}", as_of=as_of)

    # ---------------------------------------------------------------- labels
    def _settle_outcomes(self) -> int:
        """Turn pending predictions into matured outcomes once both closes are valid."""
        closes = dict(zip(self.history["date"], self.history["close"].astype(float)))
        still, n = [], 0
        for p in self.st.get("pending_outcomes", []):
            c0, c1 = closes.get(p["as_of"]), closes.get(p["target_date"])
            if c0 is not None and c1 is not None:
                self.st.setdefault("matured", []).append({**p, "label": 1 if c1 > c0 else 0})
                n += 1
            else:
                still.append(p)
        self.st["pending_outcomes"] = still
        return n

    # ================================================================ retraining
    def request_retrain(self, *, trigger_evidence: str | None, event_id: str | None, reason: str,
                        as_of: str | None) -> None:
        if self.training_running:
            self.event("RETRAIN_REQUESTED", "SKIPPED_ALREADY_RUNNING", {"trigger_evidence_id": trigger_evidence,
                                                                       "reason": reason}, event_id=event_id)
            return
        hist = self.history if not as_of else self.history[self.history["date"] <= as_of]
        req_id = self.event("RETRAIN_REQUESTED", "STARTED", {"trigger_evidence_id": trigger_evidence, "reason": reason,
                                                            "label_cutoff": hist["date"].max() if len(hist) else None,
                                                            "rows": int(len(hist))}, event_id=event_id)
        self._train_thread = threading.Thread(
            target=self._train, name="retrain", daemon=True,
            kwargs={"trigger": reason, "event_id": event_id, "as_of": as_of or (hist["date"].max() if len(hist) else None),
                    "trigger_evidence": trigger_evidence or req_id})
        self._train_thread.start()

    def _train(self, *, trigger: str, event_id: str | None, as_of: str | None,
               trigger_evidence: str | None) -> dict[str, Any] | None:
        with self._train_lock:
            MX.RETRAIN_RUNNING.set(1)
            hist = self.history.copy()
            data_version = f"history@{as_of or hist['date'].max()}"
            try:
                res = run_training(hist, self.registry, trigger=trigger, as_of=as_of,
                                   data_version=data_version, tracking_uri=self.s.mlflow_tracking_uri,
                                   walk_forward_eval=(trigger == "bootstrap"))
            except InsufficientData as exc:
                MX.RETRAIN_BLOCKED.inc()
                self.st["retrain_pending"] = {"trigger_evidence": trigger_evidence, "reason": trigger.split(":")[-1],
                                              "blocked_at": utcnow(), "error": str(exc)}
                self.event("TRAIN", "BLOCKED_INSUFFICIENT_DATA", {"trigger_evidence_id": trigger_evidence,
                                                                   "error": str(exc), "will_resume": True},
                           event_id=event_id)
                self._save_state()
                return None
            except Exception as exc:
                log.exception("training failed")
                MX.RETRAINS.labels(outcome="failed").inc()
                self.event("TRAIN", "FAILED", {"trigger_evidence_id": trigger_evidence, "error": repr(exc),
                                               "fallback": "incumbent model keeps serving"}, event_id=event_id)
                self._save_state()
                return None
            finally:
                MX.RETRAIN_RUNNING.set(0)
            self.st["retrain_pending"] = None
            common = {"trigger_evidence_id": trigger_evidence, "candidate_version": res["version"],
                      "candidate_sha256": res["model_sha256"], "data_version": res["data_version"],
                      "data_sha256": res["data_sha256"], "label_cutoff": res["trained_through"],
                      "mlflow_run_id": res["mlflow_run_id"], "n_labeled": res["n_labeled"]}
            self.event("TRAIN", "COMPLETED", common, event_id=event_id)
            g = res["gate"]
            self.event("QUALITY_CHECK", "PASS" if g["passed"] else "FAIL",
                       {**common, "candidate": g["candidate"], "baseline": g["baseline"],
                        "incumbent": g.get("incumbent"), "checks": g["checks"], "criteria": g["criteria"],
                        "holdout": [g["holdout_start"], g["holdout_end"], g["holdout_n"]]}, event_id=event_id)
            if res["outcome"] == "promoted":
                MX.RETRAINS.labels(outcome="promoted").inc()
                MX.PROMOTIONS.inc()
                if trigger != "bootstrap":
                    MX.RETRAIN_PROMOTIONS.labels(reason=trigger.split(":")[-1]).inc()
                serving = self.registry.load_serving()
                self._refresh_model_metrics()
                self.event("PROMOTE", "SERVING", {**common, "old_version": res["previous"],
                                                  "old_sha256": res["previous_sha256"],
                                                  "new_version": res["version"], "new_sha256": res["model_sha256"],
                                                  "serving_version_after": serving["version"] if serving else None,
                                                  "serving_sha256_after": serving["sha256"] if serving else None},
                           event_id=event_id)
            else:
                MX.RETRAINS.labels(outcome="rejected").inc()
                self.event("REJECT", "CANDIDATE_REJECTED", {**common, "failed_checks": [k for k, v in g["checks"].items() if not v],
                                                            "serving_version": self.registry.serving_version},
                           event_id=event_id)
            self._save_state()
            return res

    # ================================================================ submission
    def _submit(self, payload: dict[str, Any], sess: dict[str, Any], resume: bool = False,
                closed: bool = False) -> dict[str, Any] | None:
        if not self.replay or not payload.get("event_id"):
            return None
        sid, eid = payload["session_id"], payload["event_id"]
        rec = self.evidence.load_decision(sid, eid) or {"payload": payload, "receipt": None, "attempts": 0}
        if rec["payload"] != payload:
            payload = rec["payload"]                 # never send a revision
        self.evidence.save_decision(sid, eid, rec)  # persist BEFORE sending
        deadline = parse_ts(sess.get("deadline_utc"))
        attempt = int(rec.get("attempts", 0))
        backoff = 0.5
        while True:
            attempt += 1
            r: Response = self.client.submit_prediction(payload)
            receipt = r.body if r.ok else None
            self.evidence.log_prediction_attempt(payload, attempt, r.status, receipt, r.error)
            rec["attempts"] = attempt
            if r.ok and isinstance(receipt, dict) and receipt.get("receipt_id"):
                rec["receipt"] = receipt
                rec["accepted_http_status"] = r.status
                self.evidence.save_decision(sid, eid, rec)
                self.st["last_receipt_id"] = receipt["receipt_id"]
                MX.SUBMIT_ATTEMPTS.labels(result="accepted").inc()
                MX.PREDICTIONS.labels(status=payload["status"]).inc()
                MX.EVENTS.labels(result=payload["status"].lower()).inc()
                self.set_state("SUBMITTED" if payload["status"] == "PREDICTED" else "ABSTAINED")
                self.event("SUBMIT", "ACCEPTED", {"http_status": r.status, "receipt_id": receipt["receipt_id"],
                                                  "attempts": attempt, "status": payload["status"]}, event_id=eid)
                self._save_state()
                return receipt
            MX.SUBMISSION_FAILURES.inc()
            if r.status == 409:
                MX.SUBMIT_ATTEMPTS.labels(result="conflict").inc()
            elif r.transient:
                MX.SUBMIT_ATTEMPTS.labels(result="transient").inc()
            else:
                MX.SUBMIT_ATTEMPTS.labels(result="client_error").inc()
            self.evidence.save_decision(sid, eid, rec)
            remaining = (deadline - self.clock()) if deadline else 30 - attempt * backoff
            if not r.transient or closed or remaining <= SUBMIT_SAFETY_SECONDS:
                MX.EVENTS.labels(result="failed").inc()
                self.set_state("ERROR")
                self.event("SUBMIT", f"FAILED_HTTP_{r.status}" if r.status else "FAILED_TRANSPORT",
                           {"http_status": r.status, "error": r.error, "attempts": attempt,
                            "retry": "stopped: " + ("non-transient" if not r.transient else "deadline")},
                           event_id=eid)
                self._save_state()
                return None
            wait = min(r.retry_after or backoff, max(0.0, remaining - SUBMIT_SAFETY_SECONDS))
            self.sleep(wait)
            backoff = min(backoff * 2, 4.0)

    # ================================================================ evidence delivery
    def _evidence_loop(self) -> None:
        while not self._stop.is_set():   # stops when the connection is switched from the web pop-up
            self.deliver_evidence_once()
            if self.evidence_deadline and self.clock() > self.evidence_deadline:
                return
            if self.session_finished and not self.evidence.pending_outbox():
                return
            self.sleep(2)

    def deliver_evidence_once(self) -> int:
        delivered = 0
        pending = self.evidence.pending_outbox()
        MX.EVIDENCE_PENDING.set(len(pending))
        for path in pending:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            r = self.client.submit_agent_event(payload)
            self.evidence.agent_receipts.append({"timestamp_utc": utcnow(), "evidence_id": payload["evidence_id"],
                                                 "payload": payload, "http_status": r.status,
                                                 "receipt": r.body if r.ok else None, "error": r.error})
            if r.ok:
                self.evidence.mark_outbox(path, delivered=True)
                MX.EVIDENCE_DELIVERED.inc()
                delivered += 1
            else:
                MX.EVIDENCE_FAILED.inc()
                if not r.transient:            # 401/403/409/413/422: do not blind-retry
                    self.evidence.mark_outbox(path, delivered=False)
                else:
                    break                        # transient: try again next loop
        MX.EVIDENCE_PENDING.set(len(self.evidence.pending_outbox()))
        return delivered
