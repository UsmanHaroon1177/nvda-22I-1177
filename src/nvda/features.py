"""Past-only features and next-session labels.

Every feature at row t is a function of rows ≤ t only (rolling windows and backward
shifts). The label at row t uses close[t+1] and is therefore undefined for the last
visible row. `tests/test_leakage.py` enforces both properties.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BASELINE_LOOKBACK, MIN_HISTORY_FOR_FEATURES, PROB_CLIP

FEATURES = [
    "ret_1", "ret_5", "ret_10", "ret_20",
    "vol_10", "vol_20", "vol_ratio",
    "hl_range", "oc_ret", "close_pos", "gap",
    "vlm_z20", "ma_gap_20", "ma_gap_50", "rsi_14",
]


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features for every row of a date-sorted bar frame (NaN where history is short)."""
    close = df["close"].astype(float)
    high, low, open_ = (df[c].astype(float) for c in ("high", "low", "open"))
    logc = np.log(close)
    r = logc.diff()
    out = pd.DataFrame(index=df.index)
    out["ret_1"] = r
    for k in (5, 10, 20):
        out[f"ret_{k}"] = logc - logc.shift(k)
    out["vol_10"] = r.rolling(10).std()
    out["vol_20"] = r.rolling(20).std()
    out["vol_ratio"] = out["vol_10"] / out["vol_20"]
    out["hl_range"] = np.log(high / low)
    out["oc_ret"] = np.log(close / open_)
    span = (high - low).replace(0, np.nan)
    out["close_pos"] = ((close - low) / span).fillna(0.5)
    out["gap"] = np.log(open_ / close.shift(1))
    lv = np.log1p(df["volume"].astype(float))
    out["vlm_z20"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std().replace(0, np.nan)
    out["ma_gap_20"] = close / close.rolling(20).mean() - 1
    out["ma_gap_50"] = close / close.rolling(50).mean() - 1
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    out["rsi_14"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(100.0) / 100.0
    # rows without the full 60-session history are undefined, never partially filled
    out.iloc[: MIN_HISTORY_FOR_FEATURES - 1] = np.nan
    return out[FEATURES].replace([np.inf, -np.inf], np.nan)


def make_labels(df: pd.DataFrame) -> pd.Series:
    """label[t] = 1 if close[t+1] > close[t] else 0 (ties DOWN); NaN on the last row."""
    nxt = df["close"].shift(-1)
    lab = (nxt > df["close"]).astype(float)
    lab[nxt.isna()] = np.nan
    return lab


def training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with complete features *and* a matured label, plus the date the label matured."""
    df = df.sort_values("date").reset_index(drop=True)
    feats = compute_features(df)
    frame = feats.copy()
    frame["date"] = df["date"]
    frame["label_date"] = df["date"].shift(-1)
    frame["label"] = make_labels(df)
    return frame.dropna(subset=FEATURES + ["label"]).reset_index(drop=True)


def latest_features(df: pd.DataFrame) -> pd.DataFrame | None:
    """Feature row for the last visible bar, or None if history is insufficient."""
    df = df.sort_values("date").reset_index(drop=True)
    feats = compute_features(df)
    last = feats.iloc[[-1]]
    if last.isna().any(axis=None):
        return None
    return last


def baseline_probability(labels: pd.Series | np.ndarray) -> float:
    """Instructor's causal baseline: UP fraction over ≤60 most recent labels, clipped."""
    arr = np.asarray(labels, dtype=float)[-BASELINE_LOOKBACK:]
    if arr.size == 0:
        return 0.5
    return float(np.clip(arr.mean(), *PROB_CLIP))


def rolling_baseline(labels: pd.Series) -> np.ndarray:
    """Baseline prob for each row t using only labels of rows < t (all matured by t)."""
    s = pd.Series(np.asarray(labels, dtype=float))
    prior = s.shift(1).rolling(BASELINE_LOOKBACK, min_periods=1).mean().fillna(0.5)
    return np.clip(prior.to_numpy(), *PROB_CLIP)
