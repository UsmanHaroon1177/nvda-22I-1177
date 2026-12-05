"""Candidate training, the frozen quality gate, MLflow logging and promotion.

`run_training()` is the single entry point used by `make train`, by the DVC pipeline and by
the agent's automatic retraining, so manual and autonomous runs are identical.
"""
from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import model as M
from .config import (GATE_BASELINE_TOLERANCE, GATE_HOLDOUT, GATE_INCUMBENT_TOLERANCE,
                     GATE_MIN_HOLDOUT, GATE_NO_MODEL_TOLERANCE, MIN_LABELED_FOR_RETRAIN, MODEL_C, PROB_CLIP, SHRINK_LAMBDA)
from .data import data_sha256, frame_to_bars
from .features import FEATURES, rolling_baseline, training_frame
from .registry import Registry

log = logging.getLogger("nvda.training")


class InsufficientData(Exception):
    pass


# --------------------------------------------------------------------------------------
# Quality gate (frozen) — DECISIONS.md §6
# --------------------------------------------------------------------------------------
def quality_gate(frame: pd.DataFrame, incumbent_pipe=None, no_usable_model: bool = False) -> dict[str, Any]:
    """Fit on everything before the most recent GATE_HOLDOUT labeled sessions and compare
    candidate, incumbent and the causal baseline on that unseen holdout."""
    n_hold = min(GATE_HOLDOUT, len(frame) // 5)
    train, hold = frame.iloc[:-n_hold], frame.iloc[-n_hold:]
    y = hold["label"].astype(int).to_numpy()
    cand = M.fit(train)
    base = rolling_baseline(frame["label"])[-n_hold:]
    p_c = M.predict_proba(cand, hold, base)
    s_c, s_b = M.score(y, p_c), M.score(y, base)
    checks = {
        "holdout_size_ok": n_hold >= GATE_MIN_HOLDOUT,
        "probabilities_finite_in_range": bool(np.isfinite(p_c).all() and (p_c >= 0).all() and (p_c <= 1).all()),
        "beats_baseline": s_c["brier"] <= s_b["brier"] + (GATE_NO_MODEL_TOLERANCE if no_usable_model
                                                           else GATE_BASELINE_TOLERANCE),
    }
    result: dict[str, Any] = {
        "holdout_start": hold["date"].iloc[0], "holdout_end": hold["date"].iloc[-1], "holdout_n": int(n_hold),
        "candidate": s_c, "baseline": s_b,
        "criteria": {"baseline_tolerance": GATE_BASELINE_TOLERANCE,
                     "incumbent_tolerance": GATE_INCUMBENT_TOLERANCE,
                     "min_holdout": GATE_MIN_HOLDOUT, "no_usable_model": no_usable_model,
                     "baseline_tolerance_applied": GATE_NO_MODEL_TOLERANCE if no_usable_model else GATE_BASELINE_TOLERANCE},
    }
    if incumbent_pipe is not None:
        try:
            p_i = M.predict_proba(incumbent_pipe, hold, base)
            s_i = M.score(y, p_i)
            result["incumbent"] = s_i
            checks["not_worse_than_incumbent"] = s_c["brier"] <= s_i["brier"] + GATE_INCUMBENT_TOLERANCE
        except Exception as exc:  # incumbent unusable ⇒ cannot be the bar to clear
            result["incumbent_error"] = str(exc)
    result["checks"] = checks
    result["passed"] = all(checks.values())
    return result


# --------------------------------------------------------------------------------------
# MLflow (best effort: training never depends on the tracking server being up)
# --------------------------------------------------------------------------------------
def _git_rev() -> str | None:
    rev = os.environ.get("GIT_SHA")
    if rev:
        return rev
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return None


def _flatten(prefix: str, d: dict[str, Any]) -> dict[str, float]:
    out = {}
    for k, v in d.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[f"{prefix}{k}"] = float(v)
    return out


def log_mlflow(params: dict[str, Any], metrics: dict[str, float], tags: dict[str, str],
               artifact: Path | None, extra_json: dict[str, Any], tracking_uri: str | None) -> str | None:
    try:
        import mlflow
    except Exception:  # pragma: no cover
        return None
    try:
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("nvda-direction")
        with mlflow.start_run(run_name=tags.get("version", "candidate")) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.set_tags(tags)
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "training_report.json"
                p.write_text(json.dumps(extra_json, indent=2, default=str))
                mlflow.log_artifact(str(p))
            if artifact is not None and artifact.exists():
                mlflow.log_artifact(str(artifact), artifact_path="model")
                meta = artifact.parent / "meta.json"
                if meta.exists():
                    mlflow.log_artifact(str(meta), artifact_path="model")
            return run.info.run_id
    except Exception as exc:  # tracking outage must not block retraining
        log.warning("MLflow logging failed: %s", exc)
        return None


# --------------------------------------------------------------------------------------
# End-to-end training run
# --------------------------------------------------------------------------------------
def run_training(history: pd.DataFrame, registry: Registry, *, trigger: str,
                 as_of: str | None = None, data_version: str | None = None,
                 tracking_uri: str | None = None, walk_forward_eval: bool = True) -> dict[str, Any]:
    """Train a candidate on valid history up to `as_of`, gate it, and promote or reject.

    Returns a result dict with keys: outcome (promoted|rejected|blocked|failed), version,
    gate, metrics, trained_through, data_sha256, mlflow_run_id.
    """
    hist = history.sort_values("date").reset_index(drop=True)
    if as_of:
        hist = hist[hist["date"] <= as_of].reset_index(drop=True)
    frame = training_frame(hist)
    dsha = data_sha256(frame_to_bars(hist))
    base = {"trigger": trigger, "data_sha256": dsha, "data_version": data_version,
            "n_labeled": int(len(frame))}
    if len(frame) < MIN_LABELED_FOR_RETRAIN:
        raise InsufficientData(f"{len(frame)} labeled rows < {MIN_LABELED_FOR_RETRAIN} required")

    incumbent = registry.load_serving()
    # An incumbent that was trained on observations after the holdout start has already seen
    # the holdout labels; comparing against it would be leaky and unfair, so it is excluded.
    hold_start = str(frame["date"].iloc[-min(GATE_HOLDOUT, len(frame) // 5)])
    fair = incumbent is not None and str(incumbent["meta"].get("trained_through") or "") < hold_start
    # no model at all, or the incumbent cannot serve this cutoff → every event would abstain
    no_usable = incumbent is None or (as_of is not None and str(incumbent["meta"].get("trained_through") or "") > as_of)
    gate = quality_gate(frame, incumbent["artifact"]["pipeline"] if fair else None, no_usable_model=no_usable)
    if incumbent is not None and not fair:
        gate["incumbent_excluded"] = (f"incumbent {incumbent['version']} trained through "
                                      f"{incumbent['meta'].get('trained_through')} >= holdout start {hold_start}")
    wf = M.walk_forward(frame) if walk_forward_eval else None

    # Final artifact is refit on every matured label (holdout included).
    pipe = M.fit(frame)
    trained_through = str(frame["label_date"].max())     # latest observation used, incl. labels
    meta = {
        **base,
        "model_family": M.MODEL_FAMILY, "features": FEATURES,
        "params": {"C": MODEL_C, "shrink_lambda": SHRINK_LAMBDA, "prob_clip": list(PROB_CLIP)},
        "trained_through": trained_through, "train_start": str(frame["date"].min()),
        "gate": gate, "walk_forward": wf, "git_sha": _git_rev(),
    }
    cand = registry.register(pipe, meta)
    version = cand["version"]
    metrics = {**_flatten("gate_candidate_", gate["candidate"]), **_flatten("gate_baseline_", gate["baseline"])}
    if "incumbent" in gate:
        metrics.update(_flatten("gate_incumbent_", gate["incumbent"]))
    if wf:
        metrics.update(_flatten("wf_model_", wf["model"]))
        metrics.update(_flatten("wf_baseline_", wf["baseline"]))
        metrics["wf_brier_skill_vs_baseline"] = wf["brier_skill_vs_baseline"]
    decision = "promoted" if gate["passed"] else "rejected"
    run_id = log_mlflow(
        params={"model_family": M.MODEL_FAMILY, "C": MODEL_C, "shrink_lambda": SHRINK_LAMBDA, "n_features": len(FEATURES),
                "n_labeled": len(frame), "trained_through": trained_through,
                "data_sha256": dsha, "data_version": data_version or "replay-history",
                "trigger": trigger, "train_start": str(frame["date"].min())},
        metrics=metrics,
        tags={"version": version, "decision": decision, "model_sha256": cand["model_sha256"],
              "incumbent": incumbent["version"] if incumbent else "none", "git_sha": _git_rev() or "unknown"},
        artifact=Path(cand["artifact"]), extra_json=meta, tracking_uri=tracking_uri)
    reason = {"trigger": trigger, "gate_passed": gate["passed"], "checks": gate["checks"],
              "mlflow_run_id": run_id, "model_sha256": cand["model_sha256"],
              "trained_through": trained_through, "data_sha256": dsha, "data_version": data_version}
    if gate["passed"]:
        rec = registry.promote(version, reason)
        serving = registry.load_serving()
        assert serving and serving["version"] == version, "promotion did not take effect"
    else:
        rec = registry.reject(version, reason)
    return {"outcome": decision, "version": version, "model_sha256": cand["model_sha256"],
            "previous": incumbent["version"] if incumbent else None,
            "previous_sha256": incumbent["sha256"] if incumbent else None,
            "gate": gate, "walk_forward": wf, "trained_through": trained_through,
            "data_sha256": dsha, "data_version": data_version, "mlflow_run_id": run_id,
            "record": rec, "n_labeled": int(len(frame))}
