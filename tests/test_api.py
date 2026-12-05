"""Student REST API contract: /health /ready /prediction/latest /metrics /agent/status."""
from fastapi.testclient import TestClient

from nvda.agent import Agent
from nvda.api import create_app
from nvda.config import Settings

from .conftest import synthetic_bars

REQUIRED_METRICS = ["nvda_predictions_total", "nvda_data_validation_failures_total", "nvda_drift_detected",
                    "nvda_model_retrains_total", "nvda_prediction_latency_seconds", "nvda_submission_failures_total"]


def settings(tmp_path, csv=None):
    return Settings(roll_no="22I-1177", data_mode="offline", dataset_path=csv or tmp_path / "missing.csv",
                    evidence_path=tmp_path / "ev", state_path=tmp_path / "st")


def test_endpoints_before_any_model(tmp_path):
    s = settings(tmp_path)
    with TestClient(create_app(s, Agent(s), start_agent=False)) as c:
        assert c.get("/health").json() == {"status": "ok", "roll_no": "22I-1177"}
        r = c.get("/ready")
        assert r.status_code == 503 and r.json() == {"ready": False, "model_version": None}
        assert c.get("/prediction/latest").status_code == 404
        st = c.get("/agent/status").json()
        assert {"roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected",
                "last_receipt_id"} <= set(st)
        text = c.get("/metrics").text
        for name in REQUIRED_METRICS:
            assert name in text
        # labelled series exist before the first event (values are process-global counters)
        assert 'nvda_predictions_total{status="PREDICTED"}' in text
        assert 'nvda_predictions_total{status="ABSTAINED"}' in text
        assert 'nvda_model_retrains_total{outcome="rejected"}' in text


def test_endpoints_after_offline_run(tmp_path):
    csv = tmp_path / "nvda.csv"
    synthetic_bars(600).to_csv(csv, index=False)
    s = settings(tmp_path, csv)
    agent = Agent(s)
    agent.run()
    with TestClient(create_app(s, agent, start_agent=False)) as c:
        r = c.get("/ready")
        assert r.status_code == 200 and r.json()["model_version"] == "nvda-v1"
        latest = c.get("/prediction/latest").json()
        assert latest["status"] == "PREDICTED" and latest["roll_no"] == "22I-1177"
        assert c.get("/model").json()["serving"] == "nvda-v1"
