"""End-to-end agent tests against the student-built mock of the central API.

Covers the prediction contract, exactly-once submission (repeated polls, restarts, lost
receipts), transient retry, malformed data abstention, drift → automatic retraining,
the evidence channel and offline mode. No real network is used."""
import json
import re

import pytest
from fastapi.testclient import TestClient

from nvda.agent import Agent
from nvda.client import MarketClient
from nvda.config import Settings
from nvda.mock_server import MockMarket, create_mock_app

from .conftest import synthetic_bars

HEX64 = re.compile(r"^[0-9a-f]{64}$")


def make(tmp_path, scenario="clean", fail_first_posts=0, n_events=6, shift_at=3, bad_at=2, dev_rows=600,
         total=800, warmup=650):
    df = synthetic_bars(total)
    csv = tmp_path / "nvda.csv"
    df.iloc[:dev_rows].to_csv(csv, index=False)
    market = MockMarket(df, token="t0k", session_id="s-1", roll_no="22I-1177", warmup=warmup,
                        n_events=n_events, scenario=scenario, shift_at=shift_at, bad_at=bad_at,
                        fail_first_posts=fail_first_posts)
    http = TestClient(create_mock_app(market))
    settings = Settings(roll_no="22I-1177", data_mode="replay", dataset_path=csv,
                        market_api_url="http://testserver", market_api_token="t0k", session_id="s-1",
                        poll_seconds=0.01, bars_limit=750, evidence_path=tmp_path / "evidence",
                        state_path=tmp_path / "state")
    agent = new_agent(settings, http)
    return market, http, settings, agent


def new_agent(settings, http):
    return Agent(settings, MarketClient("http://testserver", "t0k", http=http), sleep=lambda s: None)


def drive(agent, market, steps):
    """Poll → handle → advance, like the real loop but deterministic."""
    for _ in range(steps):
        sess = agent.client.session().body
        agent.handle_session(sess)
        if agent._train_thread:
            agent._train_thread.join()
        market.advance()


def lines(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def test_full_replay_one_accepted_prediction_per_event(tmp_path):
    market, _, s, agent = make(tmp_path)
    agent.bootstrap()
    drive(agent, market, 1 + 2 * 6 + 1)                 # WAITING, 6×(OPEN, CLOSED), FINISHED
    assert len(market.predictions) == 6
    for rec in market.predictions.values():
        p = rec["payload"]
        assert p["roll_no"] == "22I-1177" and p["symbol"] == "NVDA" and p["schema_version"] == "1.0"
        assert p["status"] == "PREDICTED" and p["reason_code"] == "OK"
        assert 0 <= p["probability_up"] <= 1
        assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
        assert HEX64.match(p["model_sha256"]) and HEX64.match(p["data_sha256"])
        assert p["trained_through"] <= p["as_of"] < p["target_date"]
        assert isinstance(p["drift_detected"], bool)
    log = lines(s.evidence_path / "predictions.jsonl")
    assert {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload",
            "http_status", "receipt", "error"} <= set(log[0])
    assert all("t0k" not in json.dumps(l) for l in log)              # token never logged
    assert agent.st["state"] == "FINISHED"
    assert len(agent.st["matured"]) >= 5                              # labels settled after release


def test_repeated_poll_and_restart_do_not_resubmit(tmp_path):
    market, http, s, agent = make(tmp_path)
    agent.bootstrap()
    drive(agent, market, 2)                                           # WAITING → OPEN evt-0001
    market.step -= 1                                                  # stay on the OPEN event
    sess = agent.client.session().body
    agent.handle_session(sess)
    agent.handle_session(sess)                                        # repeated poll
    restarted = new_agent(s, http)                                    # process restart
    restarted.bootstrap()
    restarted.handle_session(sess)
    assert len(market.predictions) == 1
    assert len(lines(s.evidence_path / "predictions.jsonl")) == 1


def test_lost_receipt_is_recovered_with_identical_payload(tmp_path):
    market, http, s, agent = make(tmp_path)
    agent.bootstrap()
    drive(agent, market, 1)
    sess = agent.client.session().body
    agent.handle_session(sess)                                        # accepted by server
    path = agent.evidence.decision_path("s-1", sess["event_id"])
    rec = json.loads(path.read_text())
    rec["receipt"] = None                                             # simulate crash before receipt saved
    path.write_text(json.dumps(rec))
    restarted = new_agent(s, http)
    restarted.handle_session(sess)
    attempts = lines(s.evidence_path / "predictions.jsonl")
    assert attempts[-1]["http_status"] == 200                         # identical retry → original receipt
    assert attempts[-1]["payload"] == attempts[0]["payload"]
    assert attempts[-1]["receipt"]["receipt_id"] == attempts[0]["receipt"]["receipt_id"]


def test_transient_failure_is_retried_within_deadline(tmp_path):
    market, _, s, agent = make(tmp_path, fail_first_posts=2)
    agent.bootstrap()
    drive(agent, market, 2)
    attempts = lines(s.evidence_path / "predictions.jsonl")
    assert [a["http_status"] for a in attempts] == [503, 503, 201]
    assert len({json.dumps(a["payload"], sort_keys=True) for a in attempts}) == 1


def test_malformed_asof_bar_abstains_and_counts_validation_failure(tmp_path):
    market, _, s, agent = make(tmp_path, scenario="malformed", bad_at=2)
    agent.bootstrap()
    drive(agent, market, 5)                                           # evt-1, evt-2 (bad)
    payloads = {k[2]: v["payload"] for k, v in market.predictions.items()}
    bad = payloads["evt-0002"]
    assert bad["status"] == "ABSTAINED" and bad["reason_code"] == "INVALID_DATA"
    assert bad["direction"] is None and bad["probability_up"] is None
    assert payloads["evt-0001"]["status"] == "PREDICTED"
    events = lines(s.evidence_path / "agent_events.jsonl")
    assert any(e["action"] == "VALIDATE" and e["outcome"].startswith("FAIL") for e in events)
    snaps = list((s.evidence_path / "snapshots" / "s-1").glob("evt-0002__*.json"))
    assert snaps and json.loads(snaps[0].read_text())["body"]["bars"][-1]["close"] is None  # raw kept


def test_drift_triggers_automatic_retraining_with_gate_decision(tmp_path):
    from nvda import metrics as MX
    market, _, s, agent = make(tmp_path, scenario="shift", shift_at=-25)
    boot_before = sum(MX.RETRAIN_PROMOTIONS.labels(reason=r)._value.get() for r in MX.RETRAIN_REASONS)
    agent.bootstrap()
    # the start-up model is not a retrain promotion (no Slack "promoted" alert on restarts)
    assert sum(MX.RETRAIN_PROMOTIONS.labels(reason=r)._value.get() for r in MX.RETRAIN_REASONS) == boot_before
    drive(agent, market, 2)
    events = lines(s.evidence_path / "agent_events.jsonl")
    actions = [(e["action"], e["outcome"]) for e in events]
    assert ("DRIFT_CHECK", "DETECTED") in actions
    assert any(a == "RETRAIN_REQUESTED" and o == "STARTED" for a, o in actions)
    assert any(a == "QUALITY_CHECK" for a, _ in actions)
    assert any(a in ("PROMOTE", "REJECT") for a, _ in actions)
    qc = next(e for e in events if e["action"] == "QUALITY_CHECK")
    assert {"candidate", "baseline", "checks", "criteria", "trigger_evidence_id", "label_cutoff"} <= set(qc["details"])
    drift = next(e for e in events if e["action"] == "DRIFT_CHECK" and e["outcome"] == "DETECTED")
    assert drift["details"]["statistic"] is not None and drift["details"]["threshold"] is not None
    # every retrain promotion (not bootstrap) increments the metric behind the NvdaModelPromoted alert
    retrain_promotions = [r for r in agent.registry.state()["records"]
                          if r["action"] == "PROMOTE" and r.get("trigger") != "bootstrap"]
    after = sum(MX.RETRAIN_PROMOTIONS.labels(reason=r)._value.get() for r in MX.RETRAIN_REASONS)
    assert after - boot_before == len(retrain_promotions)


def test_agent_events_are_delivered_centrally_with_receipts(tmp_path):
    market, _, s, agent = make(tmp_path)
    agent.bootstrap()
    drive(agent, market, 2)
    n = agent.deliver_evidence_once()
    assert n > 0 and len(market.evidence) == n
    assert not agent.evidence.pending_outbox()
    receipts = lines(s.evidence_path / "agent_receipts.jsonl")
    assert {"payload", "http_status", "receipt", "timestamp_utc", "error"} <= set(receipts[0])
    assert any(e["payload"]["action"] == "DRIFT_CHECK" for e in receipts)


def test_offline_mode_never_needs_network(tmp_path):
    csv = tmp_path / "nvda.csv"
    synthetic_bars(600).to_csv(csv, index=False)
    s = Settings(data_mode="offline", dataset_path=csv, evidence_path=tmp_path / "ev", state_path=tmp_path / "st")
    agent = Agent(s, client=None)
    agent.run()
    assert agent.latest_prediction["status"] == "PREDICTED"
    assert agent.st["state"] == "OFFLINE_READY"
    assert not list((tmp_path / "ev" / "outbox").glob("*.json"))     # nothing queued for central API


def test_replay_without_credentials_is_rejected_clearly(tmp_path):
    s = Settings(data_mode="replay", evidence_path=tmp_path / "ev", state_path=tmp_path / "st",
                 market_api_url=None, market_api_token=None, session_id=None)
    agent = Agent(s, client=None)
    agent.run()
    assert agent.st["state"] == "CONFIG_ERROR"
    err = lines(tmp_path / "ev" / "agent_events.jsonl")[-1]
    assert "MARKET_API_TOKEN" in err["details"]["message"]


def test_replay_starting_years_after_dev_csv_rebases_and_retrains(tmp_path):
    # dev CSV = rows 0..399; replay warm-up shows only rows 600..1099 (bars_limit=500):
    # ~200 sessions are missing in between, so the series must not be stitched together.
    market, _, s, agent = make(tmp_path, dev_rows=400, total=1200, warmup=1100)
    agent.s.bars_limit = 500
    agent.bootstrap()
    assert agent.registry.serving_version == "nvda-v1"
    drive(agent, market, 1)                                           # WAITING → warm-up
    events = lines(s.evidence_path / "agent_events.jsonl")
    warm = next(e for e in events if e["outcome"] == "WARMUP")
    assert warm["details"]["continuous_with_dev_history"] is False
    assert agent.history["date"].min() == market.rows["date"].iloc[600]   # dev rows not stitched
    req = next(e for e in events if e["action"] == "RETRAIN_REQUESTED" and e["details"].get("reason") == "warmup_rebase")
    assert req["outcome"] == "STARTED"
    qc = next(e for e in events if e["action"] == "QUALITY_CHECK")
    assert qc["details"]["label_cutoff"] <= market.rows["date"].iloc[1099]
    assert agent.registry.serving_version in ("nvda-v1", "nvda-v2")


def test_model_trained_past_as_of_triggers_self_healing_retrain(tmp_path):
    # dev CSV covers the whole replay window → bootstrap model "knows the future"
    market, _, s, agent = make(tmp_path, dev_rows=800)
    agent.bootstrap()
    drive(agent, market, 2)                                           # WAITING, evt-0001
    p1 = next(iter(market.predictions.values()))["payload"]
    assert p1["status"] == "ABSTAINED" and p1["reason_code"] == "MODEL_UNAVAILABLE"
    events = lines(s.evidence_path / "agent_events.jsonl")
    assert any(e["action"] == "RETRAIN_REQUESTED" and e["details"].get("reason") == "model_cutoff_after_as_of"
               for e in events)
    qc = next(e for e in events if e["action"] == "QUALITY_CHECK")
    assert qc["details"]["checks"]                                    # gate ran on data <= as_of
    drive(agent, market, 2)                                           # CLOSED, evt-0002
    p2 = [v["payload"] for k, v in market.predictions.items() if k[2] == "evt-0002"][0]
    # either a fair candidate was promoted, or the future-trained model is still refused
    if p2["status"] == "PREDICTED":
        assert p2["trained_through"] <= p2["as_of"]
    else:
        assert p2["reason_code"] == "MODEL_UNAVAILABLE"
