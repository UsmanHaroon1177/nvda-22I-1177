"""Data-quality tests: every validation rule from the contract table."""
import math

import pandas as pd
import pytest

from nvda.data import (canonical_json, check_bar, data_sha256, load_csv, merge_history,
                       validate_bars)


def bar(d="2025-03-06", o=120.0, h=124.0, l=119.0, c=123.0, v=210_000_000):
    return {"date": d, "open": o, "high": h, "low": l, "close": c, "volume": v}


def test_valid_bar_has_no_errors():
    assert check_bar(bar()) == []


@pytest.mark.parametrize("override,rule", [
    ({"date": "2025-13-01"}, "invalid_date"),
    ({"date": "06/03/2025"}, "invalid_date"),
    ({"date": None}, "invalid_date"),
    ({"close": None}, "close_not_finite"),
    ({"close": float("nan")}, "close_not_finite"),
    ({"open": float("inf")}, "open_not_finite"),
    ({"close": "123"}, "close_not_finite"),
    ({"low": -1.0}, "low_not_positive"),
    ({"open": 0}, "open_not_positive"),
    ({"volume": -5}, "volume_negative"),
    ({"volume": 10.5}, "volume_fractional"),
    ({"volume": None}, "volume_not_finite"),
    ({"high": 118.0}, "high_below_low"),
    ({"open": 130.0}, "open_outside_range"),
    ({"close": 125.0}, "close_outside_range"),
    ({"close": True}, "close_not_finite"),
])
def test_each_rule_detected(override, rule):
    b = bar()
    b.update(override)
    assert rule in check_bar(b)


def test_zero_volume_is_permitted():
    assert check_bar(bar(v=0)) == []


def test_integral_float_volume_is_accepted():
    assert check_bar(bar(v=2.1e8)) == []


def test_invalid_rows_are_dropped_not_repaired():
    bars = [bar("2025-03-05"), bar("2025-03-06", c=None), bar("2025-03-07")]
    rep = validate_bars(bars)
    assert list(rep.valid["date"]) == ["2025-03-05", "2025-03-07"]
    assert rep.summary()["rules"]["close_not_finite"] == 1


def test_identical_duplicates_collapse():
    rep = validate_bars([bar("2025-03-05"), bar("2025-03-05"), bar("2025-03-06")])
    assert list(rep.valid["date"]) == ["2025-03-05", "2025-03-06"]
    assert any(i["rule"] == "duplicate_identical" for i in rep.issues)


def test_conflicting_duplicates_drop_the_date():
    rep = validate_bars([bar("2025-03-05"), bar("2025-03-05", c=121.0), bar("2025-03-06")])
    assert list(rep.valid["date"]) == ["2025-03-06"]
    assert any(i["rule"] == "duplicate_conflicting" for i in rep.issues)


def test_duplicate_with_one_invalid_copy_is_ambiguous():
    rep = validate_bars([bar("2025-03-05"), bar("2025-03-05", v=-1), bar("2025-03-06")])
    assert "2025-03-05" not in set(rep.valid["date"])


def test_output_sorted_and_out_of_order_flagged():
    rep = validate_bars([bar("2025-03-07"), bar("2025-03-05")])
    assert list(rep.valid["date"]) == ["2025-03-05", "2025-03-07"]
    assert any(i["rule"] == "not_chronological" for i in rep.issues)


def test_load_csv_filters_multistock_file(tmp_path):
    p = tmp_path / "all.csv"
    p.write_text("date,open,high,low,close,volume,Name\n"
                 "2013-02-08,15.07,15.12,14.63,14.75,8407500,AAL\n"
                 "2013-02-08,12.37,12.4,12.24,12.37,7677336,NVDA\n"
                 "2013-02-11,12.47,12.79,12.35,12.51,10207599,NVDA\n"
                 "2013-02-12,12.5,12.6,12.4,,100,NVDA\n")
    df = load_csv(p)
    assert list(df["date"]) == ["2013-02-08", "2013-02-11"]
    assert df["volume"].dtype.kind == "i"


def test_merge_history_snapshot_is_authoritative():
    hist = pd.DataFrame([bar("2025-03-03"), bar("2025-03-04", c=122.0), bar("2025-03-05")])
    snap = validate_bars([bar("2025-03-04", c=121.0), bar("2025-03-06")])
    merged = merge_history(hist, snap.valid, ["2025-03-04", "2025-03-05", "2025-03-06"])
    assert list(merged["date"]) == ["2025-03-03", "2025-03-04", "2025-03-06"]
    assert merged.loc[merged.date == "2025-03-04", "close"].item() == 121.0


def test_merge_history_refuses_to_stitch_different_adjustment_basis():
    hist = pd.DataFrame([bar("2025-03-03"), bar("2025-03-04"), bar("2025-03-05")])
    # same dates, prices 40x smaller (split-adjusted basis)
    snap = validate_bars([bar("2025-03-05", o=3.0, h=3.1, l=2.9, c=3.05),
                          bar("2025-03-06", o=3.05, h=3.2, l=3.0, c=3.1)])
    merged = merge_history(hist, snap.valid, ["2025-03-05", "2025-03-06"])
    assert list(merged["date"]) == ["2025-03-05", "2025-03-06"]
    assert merged["close"].max() < 4


def test_merge_history_does_not_bridge_multi_year_gap():
    # dev CSV ends 2018; replay snapshot starts 2020 on a similar price level
    hist = pd.DataFrame([bar("2018-02-06"), bar("2018-02-07")])
    snap = validate_bars([bar("2020-01-02"), bar("2020-01-03")])
    merged = merge_history(hist, snap.valid, ["2020-01-02", "2020-01-03"])
    assert list(merged["date"]) == ["2020-01-02", "2020-01-03"]


def test_merge_history_bridges_normal_weekend():
    hist = pd.DataFrame([bar("2025-03-06"), bar("2025-03-07")])
    snap = validate_bars([bar("2025-03-10")])
    merged = merge_history(hist, snap.valid, ["2025-03-10"])
    assert list(merged["date"]) == ["2025-03-06", "2025-03-07", "2025-03-10"]


def test_canonical_hash_reference_and_stability():
    a = [bar("2025-03-06"), bar("2025-03-05")]
    b = [bar("2025-03-05"), bar("2025-03-06")]
    assert data_sha256(a) == data_sha256(b)
    assert canonical_json(b).startswith('[{"close":123.0,"date":"2025-03-05"')
    assert len(data_sha256(a)) == 64


def test_canonical_hash_none_for_nan():
    assert data_sha256([bar(c=math.nan)]) is None
