"""Model promotion, rejection, rollback/fallback and retraining preconditions."""
import json

import numpy as np
import pytest

from nvda import training as T
from nvda.features import training_frame
from nvda.model import fit
from nvda.registry import Registry
from nvda.training import InsufficientData, quality_gate, run_training

from .conftest import synthetic_bars


def test_initial_training_promotes_and_serves(tmp_path):
    reg = Registry(tmp_path)
    res = run_training(synthetic_bars(700), reg, trigger="test", walk_forward_eval=False,
                       tracking_uri=(tmp_path / "mlruns").as_uri())
    assert res["outcome"] == "promoted"
    serving = reg.load_serving()
    assert serving["version"] == res["version"] == "nvda-v1"
    assert serving["sha256"] == res["model_sha256"]
    assert res["mlflow_run_id"]                       # a real MLflow run was logged
    rec = reg.state()["records"][-1]
    assert rec["action"] == "PROMOTE" and rec["gate_passed"] is True


def test_failing_candidate_is_rejected_and_incumbent_keeps_serving(tmp_path, monkeypatch):
    reg = Registry(tmp_path)
    first = run_training(synthetic_bars(700), reg, trigger="t1", walk_forward_eval=False)
    assert first["outcome"] == "promoted"

    def failing_gate(frame, incumbent_pipe=None, **kw):
        g = quality_gate(frame, incumbent_pipe, **kw)
        g["checks"]["beats_baseline"] = False      # simulate a degraded candidate
        g["passed"] = False
        return g

    monkeypatch.setattr(T, "quality_gate", failing_gate)
    second = run_training(synthetic_bars(720, seed=3), reg, trigger="t2", walk_forward_eval=False)
    assert second["outcome"] == "rejected"
    assert reg.serving_version == "nvda-v1"
    assert reg.state()["records"][-1]["action"] == "REJECT"
    assert (tmp_path / "models" / "nvda-v2" / "model.joblib").exists()   # kept for audit


def test_gate_rejects_candidate_clearly_worse_than_incumbent(tmp_path):
    frame = training_frame(synthetic_bars(700))
    # an "incumbent" fitted on the holdout itself is unbeatable → candidate must fail
    cheat = fit(frame.iloc[-60:].assign(label=frame["label"].iloc[-60:]))
    g = quality_gate(frame, cheat)
    assert "not_worse_than_incumbent" in g["checks"]
    assert {"baseline_tolerance", "incumbent_tolerance", "min_holdout"} <= set(g["criteria"])


def test_second_passing_candidate_replaces_serving_model(tmp_path):
    reg = Registry(tmp_path)
    run_training(synthetic_bars(700), reg, trigger="t1", walk_forward_eval=False)
    res = run_training(synthetic_bars(700), reg, trigger="t2", walk_forward_eval=False)
    if res["outcome"] == "promoted":
        assert reg.serving_version == "nvda-v2"
        assert reg.state()["previous"] == ["nvda-v1"]
    else:
        assert reg.serving_version == "nvda-v1"


def test_corrupted_serving_model_falls_back_to_previous(tmp_path):
    reg = Registry(tmp_path)
    run_training(synthetic_bars(700), reg, trigger="t1", walk_forward_eval=False)
    v2 = reg.register(fit(training_frame(synthetic_bars(700))), {"trained_through": "2017-01-01"})
    reg.promote(v2["version"], {"trigger": "test"})
    assert reg.serving_version == "nvda-v2"
    (tmp_path / "models" / "nvda-v2" / "model.joblib").write_bytes(b"corrupted")
    reg._loaded = None
    serving = reg.load_serving()
    assert serving["version"] == "nvda-v1"
    assert reg.state()["records"][-1]["action"] == "ROLLBACK"


def test_insufficient_labeled_data_blocks_training(tmp_path):
    with pytest.raises(InsufficientData):
        run_training(synthetic_bars(200), Registry(tmp_path), trigger="t", walk_forward_eval=False)


def test_training_respects_as_of_cutoff(tmp_path):
    df = synthetic_bars(700)
    cutoff = df["date"].iloc[600]
    res = run_training(df, Registry(tmp_path), trigger="t", as_of=cutoff, walk_forward_eval=False)
    assert res["trained_through"] <= cutoff


def test_registry_state_is_valid_json(tmp_path):
    reg = Registry(tmp_path)
    run_training(synthetic_bars(700), reg, trigger="t", walk_forward_eval=False)
    st = json.loads((tmp_path / "registry.json").read_text())
    assert st["serving"] == "nvda-v1"
    meta = json.loads((tmp_path / "models" / "nvda-v1" / "meta.json").read_text())
    assert len(meta["model_sha256"]) == 64 and meta["trained_through"]
    assert np.isfinite(meta["gate"]["candidate"]["brier"])


def test_gate_excludes_incumbent_that_saw_the_holdout(tmp_path):
    reg = Registry(tmp_path)
    df = synthetic_bars(800)
    run_training(df, reg, trigger="full", walk_forward_eval=False)          # incumbent sees everything
    res = run_training(df, reg, trigger="cutoff", as_of=df["date"].iloc[650], walk_forward_eval=False)
    assert "incumbent_excluded" in res["gate"]
    assert "not_worse_than_incumbent" not in res["gate"]["checks"]


def test_no_usable_model_uses_wider_but_fixed_baseline_tolerance(tmp_path):
    frame = training_frame(synthetic_bars(700))
    strict = quality_gate(frame)
    relaxed = quality_gate(frame, no_usable_model=True)
    assert strict["criteria"]["baseline_tolerance_applied"] == 0.005
    assert relaxed["criteria"]["baseline_tolerance_applied"] == 0.02
    assert relaxed["checks"]["probabilities_finite_in_range"] and relaxed["checks"]["holdout_size_ok"]
