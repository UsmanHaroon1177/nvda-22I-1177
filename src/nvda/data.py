"""Ingestion, normalization, validation and canonical hashing of daily OHLCV bars.

The same validation code path is used for the development CSV and for every replay
snapshot, so offline training and live inference see identical rules.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .config import SYMBOL

COLUMNS = ["date", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]
MAX_STITCH_GAP_DAYS = 10   # longest calendar gap bridged when merging history with a snapshot


# --------------------------------------------------------------------------------------
# Ingestion / normalization
# --------------------------------------------------------------------------------------
def load_csv(path: str | Path, symbol: str = SYMBOL) -> pd.DataFrame:
    """Load a development CSV and return validated NVDA bars.

    Accepts either the single-stock contract file (`date,open,high,low,close,volume`) or the
    multi-stock Kaggle-style file with an extra `Name` column, which is filtered to `symbol`.
    Invalid rows are dropped (and reported by `validate_bars`), never repaired.
    """
    raw = pd.read_csv(path, dtype={"date": str})
    raw.columns = [c.strip().lower() for c in raw.columns]
    if "name" in raw.columns:
        raw = raw[raw["name"].astype(str).str.upper() == symbol.upper()]
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    records = raw[COLUMNS].to_dict(orient="records")
    # pandas turns missing numbers into NaN; convert to None so validation sees "null".
    bars = [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}
            for r in records]
    report = validate_bars(bars)
    return report.valid


def extract_symbol_csv(src: str | Path, dst: str | Path, symbol: str = SYMBOL,
                       until: str | None = None) -> pd.DataFrame:
    """Write the contract-shaped CSV (`date,open,...,volume`) for one symbol.

    `until` (inclusive ISO date) lets us cut an earlier training snapshot for DVC v1.
    """
    df = load_csv(src, symbol)
    if until:
        df = df[df["date"] <= until]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False, lineterminator="\n")
    return df


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
@dataclass
class ValidationReport:
    valid: pd.DataFrame
    issues: list[dict[str, Any]] = field(default_factory=list)
    n_received: int = 0

    @property
    def n_invalid(self) -> int:
        return len({(i.get("index"), i.get("date")) for i in self.issues if i["severity"] == "error"})

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for issue in self.issues:
            counts[issue["rule"]] = counts.get(issue["rule"], 0) + 1
        return {"received": self.n_received, "valid": int(len(self.valid)),
                "invalid_rows": self.n_invalid, "rules": counts}


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _parse_date(v: Any) -> str | None:
    if not isinstance(v, str) or len(v) != 10:
        return None
    try:
        return _date.fromisoformat(v).isoformat()
    except ValueError:
        return None


def check_bar(bar: Any) -> list[str]:
    """Return the list of violated rules for one bar (empty list ⇒ valid)."""
    if not isinstance(bar, dict):
        return ["not_an_object"]
    errors: list[str] = []
    if _parse_date(bar.get("date")) is None:
        errors.append("invalid_date")
    prices_ok = True
    for col in PRICE_COLUMNS:
        v = bar.get(col)
        if not _is_number(v):
            errors.append(f"{col}_not_finite")
            prices_ok = False
        elif float(v) <= 0:
            errors.append(f"{col}_not_positive")
            prices_ok = False
    vol = bar.get("volume")
    if not _is_number(vol):
        errors.append("volume_not_finite")
    elif float(vol) < 0:
        errors.append("volume_negative")
    elif not float(vol).is_integer():
        errors.append("volume_fractional")
    if prices_ok:
        o, h, l, c = (float(bar[k]) for k in PRICE_COLUMNS)
        if h < l:
            errors.append("high_below_low")
        if not (l <= o <= h):
            errors.append("open_outside_range")
        if not (l <= c <= h):
            errors.append("close_outside_range")
    return errors


def validate_bars(bars: Iterable[Any]) -> ValidationReport:
    """Validate raw bars. Invalid rows are excluded, never repaired or interpolated.

    Duplicate dates: exact duplicates collapse to one row (warning); conflicting duplicates
    make the date unusable (error) because we cannot know which observation is true.
    """
    bars = list(bars)
    issues: list[dict[str, Any]] = []
    good: list[dict[str, Any]] = []
    for i, bar in enumerate(bars):
        errs = check_bar(bar)
        d = bar.get("date") if isinstance(bar, dict) else None
        for e in errs:
            issues.append({"index": i, "date": d, "rule": e, "severity": "error"})
        if not errs:
            good.append({"date": _parse_date(bar["date"]),
                         **{c: float(bar[c]) for c in PRICE_COLUMNS},
                         "volume": int(float(bar["volume"]))})

    # chronological order of the received sequence (dates that parse)
    parsed = [_parse_date(b.get("date")) for b in bars if isinstance(b, dict)]
    parsed = [p for p in parsed if p]
    if any(a > b for a, b in zip(parsed, parsed[1:])):
        issues.append({"index": None, "date": None, "rule": "not_chronological", "severity": "warning"})

    # dates that also appear in an invalid row: the valid copy is ambiguous
    invalid_dates = {_parse_date(i["date"]) for i in issues
                     if i["severity"] == "error" and _parse_date(i["date"])}
    by_date: dict[str, list[dict[str, Any]]] = {}
    for row in good:
        by_date.setdefault(row["date"], []).append(row)
    final: list[dict[str, Any]] = []
    for d, rows in by_date.items():
        if d in invalid_dates or any(r != rows[0] for r in rows[1:]):
            issues.append({"index": None, "date": d, "rule": "duplicate_conflicting", "severity": "error"})
            continue
        if len(rows) > 1:
            issues.append({"index": None, "date": d, "rule": "duplicate_identical", "severity": "warning"})
        final.append(rows[0])

    df = pd.DataFrame(final, columns=COLUMNS).sort_values("date", kind="stable").reset_index(drop=True)
    return ValidationReport(valid=df, issues=issues, n_received=len(bars))


# --------------------------------------------------------------------------------------
# History merge: latest snapshot is authoritative for the dates it covers
# --------------------------------------------------------------------------------------
def scale_consistent(history: pd.DataFrame, snapshot_valid: pd.DataFrame) -> bool:
    """True if the snapshot is on the same price-adjustment basis as stored history.

    Overlapping dates: median close ratio must be within 2%. No overlap: the jump from the
    last stored close to the first snapshot close must be a plausible one-session move
    (ratio within 0.5–2.0); a 4:1 or 10:1 split-adjustment break fails this."""
    if history.empty or snapshot_valid.empty:
        return True
    h = history.set_index("date")["close"].astype(float)
    s = snapshot_valid.set_index("date")["close"].astype(float)
    common = h.index.intersection(s.index)
    if len(common):
        ratio = float((s[common] / h[common]).median())
        return abs(ratio - 1) <= 0.02
    before = h[h.index < s.index.min()]
    if before.empty:
        return True
    # a calendar gap longer than a long holiday weekend means the series do not connect
    # (e.g. dev CSV ends 2018-02-07 but replay starts in 2020) — never bridge it
    gap_days = (_date.fromisoformat(s.index.min()) - _date.fromisoformat(before.index[-1])).days
    if gap_days > MAX_STITCH_GAP_DAYS:
        return False
    ratio = float(s.iloc[0] / before.iloc[-1])
    return 0.5 <= ratio <= 2.0


def merge_history(history: pd.DataFrame, snapshot_valid: pd.DataFrame,
                  snapshot_dates: Iterable[str]) -> pd.DataFrame:
    """Replace every history date inside the snapshot's covered range with the snapshot's
    valid rows. Dates before the snapshot window are kept, so a short `limit` does not
    discard training history. Nothing is ever appended blindly or fabricated."""
    dates = sorted({d for d in snapshot_dates if _parse_date(d)})
    if not dates:
        return history.copy()
    if not scale_consistent(history, snapshot_valid):
        # different adjustment basis (e.g. split-adjusted replay vs raw dev CSV):
        # never stitch the two series together — the snapshot alone is authoritative.
        return snapshot_valid.sort_values("date").reset_index(drop=True)
    lo, hi = dates[0], dates[-1]
    kept = history[(history["date"] < lo) | (history["date"] > hi)]
    merged = pd.concat([kept, snapshot_valid], ignore_index=True)
    return merged.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Canonical hashing
# --------------------------------------------------------------------------------------
def canonical_json(bars: list[Any]) -> str:
    """Reference canonicalization from the contract (sorted by date, stable)."""
    ordered = sorted(bars, key=lambda b: (str(b.get("date")) if isinstance(b, dict) else ""))
    return json.dumps(ordered, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def data_sha256(bars: list[Any]) -> str | None:
    """SHA-256 of the canonical snapshot, or None when it cannot be serialized."""
    try:
        return hashlib.sha256(canonical_json(bars).encode("utf-8")).hexdigest()
    except (TypeError, ValueError):
        return None


def frame_to_bars(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{"date": r.date, "open": float(r.open), "high": float(r.high), "low": float(r.low),
             "close": float(r.close), "volume": int(r.volume)} for r in df.itertuples(index=False)]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
