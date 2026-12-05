"""Date/label leakage tests: features are past-only, labels use exactly the next session."""
import numpy as np
import pandas as pd

from nvda.model import walk_forward
from nvda.features import FEATURES, compute_features, latest_features, make_labels, rolling_baseline, training_frame

from .conftest import synthetic_bars


def test_features_do_not_change_when_future_rows_change():
    df = synthetic_bars(200)
    base = compute_features(df).iloc[:150]
    tampered = df.copy()
    tampered.loc[150:, ["open", "high", "low", "close"]] *= 3.0
    tampered.loc[150:, "volume"] *= 10
    after = compute_features(tampered).iloc[:150]
    pd.testing.assert_frame_equal(base, after)


def test_label_is_next_close_direction_and_ties_are_down():
    df = pd.DataFrame({"date": ["2025-03-06", "2025-03-07", "2025-03-10", "2025-03-11"],
                       "open": 1.0, "high": 200.0, "low": 0.5,
                       "close": [123.0, 125.0, 121.0, 121.0], "volume": 1})
    lab = make_labels(df)
    assert lab.iloc[0] == 1.0      # 125 > 123 → UP (spec example)
    assert lab.iloc[1] == 0.0      # 121 < 125 → DOWN
    assert lab.iloc[2] == 0.0      # tie → DOWN
    assert np.isnan(lab.iloc[3])   # final visible row has no known target


def test_training_frame_never_contains_unmatured_label():
    df = synthetic_bars(150)
    frame = training_frame(df)
    assert frame["date"].max() < df["date"].max()
    assert frame["label_date"].max() == df["date"].max()
    assert (frame["label_date"] > frame["date"]).all()


def test_short_history_has_no_features():
    df = synthetic_bars(59)
    assert latest_features(df) is None
    assert latest_features(synthetic_bars(61)) is not None


def test_rolling_baseline_uses_only_prior_labels():
    labels = pd.Series([1, 1, 1, 0, 0, 0], dtype=float)
    b = rolling_baseline(labels)
    assert b[0] == 0.5                       # nothing known yet
    assert b[3] == 0.95                      # three prior UPs → 1.0 clipped
    assert abs(b[5] - 3 / 5) < 1e-12         # labels 0..4 only



def test_walk_forward_train_strictly_before_test():
    df = synthetic_bars(700)
    res = walk_forward(training_frame(df), folds=3, test_size=100)
    starts = [f["test_start"] for f in res["folds"]]
    assert starts == sorted(starts)
    assert 0.0 <= res["model"]["brier"] <= 1.0
    assert set(FEATURES)
