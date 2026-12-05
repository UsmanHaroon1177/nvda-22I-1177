"""Model family, fitting, probability output and leakage-safe walk-forward evaluation."""
from __future__ import annotations

import hashlib
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import MODEL_C, PROB_CLIP, SHRINK_LAMBDA, WF_FOLDS, WF_TEST_SIZE
from .features import FEATURES, rolling_baseline

MODEL_FAMILY = "logistic_regression_l2_shrunk"


class ShrunkClassifier:
    """Regularised classifier whose *deviation* from its own training mean is added, at
    weight SHRINK_LAMBDA, to the causal baseline probability (recent UP fraction):

        p = clip(baseline_t + λ · (p_clf(x_t) − mean_train p_clf), 0.05, 0.95)

    Daily direction is close to a coin flip; anchoring on the recent base rate keeps the
    Brier score near the baseline's, and the shrunk signal adds the measured skill."""

    def __init__(self, family: str = MODEL_FAMILY, lam: float = SHRINK_LAMBDA):
        self.family, self.lam = family, lam
        if family == MODEL_FAMILY:
            clf = LogisticRegression(C=MODEL_C, max_iter=2000)
        elif family == "hist_gradient_boosting":
            clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                 l2_regularization=1.0, random_state=42)
        else:
            raise ValueError(f"unknown model family {family}")
        self.pipeline = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        self.train_mean = 0.5

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ShrunkClassifier":
        self.pipeline.fit(X, y)
        self.train_mean = float(self.pipeline.predict_proba(X)[:, 1].mean())
        return self

    def raw_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def proba(self, X: np.ndarray, baseline) -> np.ndarray:
        dev = self.raw_proba(X) - self.train_mean
        return np.clip(np.asarray(baseline, dtype=float) + self.lam * dev, *PROB_CLIP)


def fit(frame: pd.DataFrame, family: str = MODEL_FAMILY) -> ShrunkClassifier:
    return ShrunkClassifier(family).fit(frame[FEATURES].to_numpy(), frame["label"].astype(int).to_numpy())


def predict_proba(model: ShrunkClassifier, X: pd.DataFrame, baseline) -> np.ndarray:
    """`baseline`: causal UP fraction(s) known at prediction time (scalar or per row)."""
    return model.proba(X[FEATURES].to_numpy(), baseline)


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    out = {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "accuracy": float(accuracy_score(y, (p > 0.5).astype(int))),
        "n": int(len(y)),
        "up_rate": float(y.mean()) if len(y) else float("nan"),
    }
    if len(set(y)) == 2:
        out["balanced_accuracy"] = float(balanced_accuracy_score(y, (p > 0.5).astype(int)))
        out["auc"] = float(roc_auc_score(y, p))
    return out


def walk_forward(frame: pd.DataFrame, family: str = MODEL_FAMILY,
                 folds: int = WF_FOLDS, test_size: int = WF_TEST_SIZE) -> dict[str, Any]:
    """Expanding-window evaluation: each fold trains only on rows strictly before its test
    block. The last training row's label is the close of the first test row's date, which
    is already known when that test row is predicted — so no future information is used."""
    frame = frame.reset_index(drop=True)
    n = len(frame)
    folds = max(1, min(folds, (n - 250) // test_size))
    base = rolling_baseline(frame["label"])
    ys, ps, bs, per_fold = [], [], [], []
    for k in range(folds):
        start = n - (folds - k) * test_size
        train, test = frame.iloc[:start], frame.iloc[start:start + test_size]
        assert train["label_date"].max() <= test["date"].min()
        mdl = fit(train, family)
        b = base[start:start + test_size]
        p = predict_proba(mdl, test, b)
        y = test["label"].astype(int).to_numpy()
        per_fold.append({"fold": k, "test_start": test["date"].iloc[0], "test_end": test["date"].iloc[-1],
                         "model": score(y, p), "baseline": score(y, b)})
        ys.append(y), ps.append(p), bs.append(b)
    y, p, b = np.concatenate(ys), np.concatenate(ps), np.concatenate(bs)
    return {"family": family, "folds": per_fold, "model": score(y, p), "baseline": score(y, b),
            "brier_skill_vs_baseline": float(1 - score(y, p)["brier"] / score(y, b)["brier"])}


def save(pipe: ShrunkClassifier, path, meta: dict[str, Any]) -> str:
    """Serialize the model and return the SHA-256 of the actual file written."""
    joblib.dump({"pipeline": pipe, "features": FEATURES, "meta": meta}, path)
    return sha256_file(path)


def load(path) -> dict[str, Any]:
    obj = joblib.load(path)
    if not isinstance(obj, dict) or "pipeline" not in obj:
        raise ValueError("not a model artifact")
    return obj


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
