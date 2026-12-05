import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# MLflow 3 only accepts the local file store (used by tests) when explicitly allowed.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
# Tests must never write to the deployment's MLflow server (the container sets
# MLFLOW_TRACKING_URI=http://mlflow:5000): force a throwaway local store.
os.environ["MLFLOW_TRACKING_URI"] = (Path(tempfile.gettempdir()) / "nvda-test-mlruns").as_uri()
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def synthetic_bars(n: int, seed: int = 7, start: str = "2015-01-02", drift: float = 0.0005,
                   vol: float = 0.02, volume: float = 2e7) -> pd.DataFrame:
    """Valid random-walk OHLCV bars on business days (test fixture, not real NVDA data)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    r = rng.normal(drift, vol, n)
    close = 50 * np.exp(np.cumsum(r))
    open_ = close * np.exp(rng.normal(0, vol / 3, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    vlm = rng.lognormal(np.log(volume), 0.3, n).astype(int)
    return pd.DataFrame({"date": dates, "open": open_.round(4), "high": high.round(4),
                         "low": low.round(4), "close": close.round(4), "volume": vlm})


@pytest.fixture
def bars_df():
    return synthetic_bars(600)


@pytest.fixture
def csv_path(tmp_path):
    p = tmp_path / "nvda.csv"
    synthetic_bars(600).to_csv(p, index=False)
    return p
