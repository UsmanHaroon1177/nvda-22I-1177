"""Data drift (distribution shift) and bias (systematic error on matured outcomes).

Data drift — two-sample Kolmogorov–Smirnov tests comparing the most recent
DRIFT_RECENT_WINDOW valid sessions with the DRIFT_REF_WINDOW sessions immediately before
them, on three series that capture the shifts the instructor can inject:
    * daily log return          (price-return behaviour)
    * |daily log return|        (volatility)
    * log volume                (volume regime)
A series is flagged when p < DRIFT_KS_PVALUE (Bonferroni α=0.01 over 3 tests).

Bias — on matured predictions only: rolling Brier of the served model over the last
PERF_WINDOW outcomes vs the causal baseline over the same outcomes; flagged when
model Brier > baseline Brier + PERF_BRIER_MARGIN with at least PERF_MIN_MATURED outcomes.

Malformed rows are excluded by validation before this module runs, so data-quality
failures can never masquerade as statistical drift.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .config import (DRIFT_KS_PVALUE, DRIFT_RECENT_WINDOW, DRIFT_REF_WINDOW, PERF_BRIER_MARGIN,
                     PERF_MIN_MATURED, PERF_WINDOW)


def _series(df: pd.DataFrame) -> dict[str, np.ndarray]:
    r = np.log(df["close"].astype(float)).diff().to_numpy()[1:]
    return {"log_return": r, "abs_return": np.abs(r),
            "log_volume": np.log1p(df["volume"].astype(float).to_numpy())[1:]}


def data_drift(history: pd.DataFrame) -> dict[str, Any]:
    df = history.sort_values("date").reset_index(drop=True)
    need = DRIFT_REF_WINDOW + DRIFT_RECENT_WINDOW + 1
    if len(df) < need:
        return {"evaluated": False, "detected": False, "reason": f"need {need} valid rows, have {len(df)}",
                "threshold_pvalue": DRIFT_KS_PVALUE}
    tests = {}
    for name, s in _series(df).items():
        recent = s[-DRIFT_RECENT_WINDOW:]
        ref = s[-(DRIFT_RECENT_WINDOW + DRIFT_REF_WINDOW):-DRIFT_RECENT_WINDOW]
        res = ks_2samp(ref, recent)
        tests[name] = {"statistic": round(float(res.statistic), 6), "pvalue": float(res.pvalue),
                       "ref_mean": float(np.mean(ref)), "recent_mean": float(np.mean(recent)),
                       "detected": bool(res.pvalue < DRIFT_KS_PVALUE)}
    worst = max(tests.values(), key=lambda t: t["statistic"])
    return {"evaluated": True, "detected": any(t["detected"] for t in tests.values()),
            "tests": tests, "statistic": worst["statistic"], "min_pvalue": min(t["pvalue"] for t in tests.values()),
            "threshold_pvalue": DRIFT_KS_PVALUE,
            "window": {"reference": DRIFT_REF_WINDOW, "recent": DRIFT_RECENT_WINDOW,
                       "recent_start": df["date"].iloc[-DRIFT_RECENT_WINDOW], "recent_end": df["date"].iloc[-1]}}


def performance_bias(matured: list[dict[str, Any]]) -> dict[str, Any]:
    """`matured` items: {"probability_up", "baseline_probability", "label"} (PREDICTED only)."""
    rows = [m for m in matured if m.get("probability_up") is not None and m.get("label") is not None]
    rows = rows[-PERF_WINDOW:]
    if len(rows) < PERF_MIN_MATURED:
        return {"evaluated": False, "detected": False, "n": len(rows), "min_required": PERF_MIN_MATURED}
    y = np.array([r["label"] for r in rows], dtype=float)
    p = np.array([r["probability_up"] for r in rows], dtype=float)
    b = np.array([r["baseline_probability"] for r in rows], dtype=float)
    mb, bb = float(np.mean((p - y) ** 2)), float(np.mean((b - y) ** 2))
    return {"evaluated": True, "detected": mb > bb + PERF_BRIER_MARGIN, "n": len(rows),
            "model_brier": mb, "baseline_brier": bb, "margin": PERF_BRIER_MARGIN,
            "accuracy": float(np.mean((p > 0.5) == (y == 1)))}


def assess(history: pd.DataFrame, matured: list[dict[str, Any]]) -> dict[str, Any]:
    d = data_drift(history)
    b = performance_bias(matured)
    return {"detected": bool(d["detected"] or b["detected"]), "data": d, "bias": b,
            "statistic": d.get("statistic"), "threshold": d["threshold_pvalue"]}
