"""Evaluator connection pop-up: GET / and POST /config/replay switch the running agent to the
evaluator's market API after validating it, persist it across restarts, never echo the token,
and refuse to change an active connection without its current token."""
import json

from fastapi.testclient import TestClient

from nvda.api import create_app
from nvda.client import MarketClient
from nvda.config import Settings
from nvda.mock_server import MockMarket, create_mock_app

from .conftest import synthetic_bars


def setup(tmp_path):
    df = synthetic_bars(800)
    csv = tmp_path / "nvda.csv"
    df.iloc[:600].to_csv(csv, index=False)
    market = MockMarket(df, token="t0k", session_id="s-1", roll_no="22I-1177", warmup=650, n_events=3)
    mock_http = TestClient(create_mock_app(market))

    def factory(url, token):
        if url != "http://instructor.test":
            return MarketClient("http://unreachable.invalid", token)   # transport error
        return MarketClient("http://testserver", token, http=mock_http)

    settings = Settings(roll_no="22I-1177", data_mode="offline", dataset_path=csv,
                        evidence_path=tmp_path / "ev", state_path=tmp_path / "st", poll_seconds=0.05)
    return settings, factory


def test_landing_page_and_default_offline(tmp_path):
    s, factory = setup(tmp_path)
    with TestClient(create_app(s, start_agent=False, client_factory=factory)) as c:
        page = c.get("/")
        assert page.status_code == 200 and "Connect to your market API" in page.text
        cfg = c.get("/config/replay").json()
        assert cfg["mode"] == "offline" and cfg["token_set"] is False and cfg["market_api_url"] is None


def test_connect_validates_switches_persists_and_hides_token(tmp_path):
    s, factory = setup(tmp_path)
    with TestClient(create_app(s, start_agent=False, client_factory=factory)) as c:
        bad = c.post("/config/replay", json={"market_api_url": "http://instructor.test", "market_api_token": "nope"})
        assert bad.status_code == 400 and bad.json()["error_code"] == "TOKEN_REJECTED"
        wrong = c.post("/config/replay", json={"market_api_url": "http://instructor.test", "market_api_token": "t0k",
                                                "session_id": "other"})
        assert wrong.status_code == 400 and wrong.json()["error_code"] == "SESSION_MISMATCH"
        assert c.post("/config/replay", json={"market_api_url": "ftp://x", "market_api_token": "t"}).status_code == 422
        down = c.post("/config/replay", json={"market_api_url": "http://elsewhere.test", "market_api_token": "t0k"})
        assert down.status_code == 502
        assert c.get("/config/replay").json()["mode"] == "offline"   # nothing changed on failures

        ok = c.post("/config/replay", json={"market_api_url": "http://instructor.test/v1/", "market_api_token": "t0k"})
        assert ok.status_code == 200, ok.text
        body = ok.json()
        assert body["mode"] == "replay" and body["session_id"] == "s-1"          # taken from the server
        assert body["market_api_url"] == "http://instructor.test" and "t0k" not in ok.text
        assert c.get("/agent/status").json()["mode"] == "replay"
        assert "t0k" not in c.get("/config/replay").text

        # an active connection cannot be hijacked without its token
        hijack = c.post("/config/replay", json={"market_api_url": "http://instructor.test", "market_api_token": "t0k",
                                                "current_token": "guess"})
        assert hijack.status_code == 403
        assert c.post("/config/offline", json={"current_token": "guess"}).status_code == 403

    saved = json.loads((s.state_path / "replay_config.json").read_text())
    assert saved["session_id"] == "s-1"

    # restart: the stored connection is applied automatically
    with TestClient(create_app(s, start_agent=False, client_factory=factory)) as c:
        cfg = c.get("/config/replay").json()
        assert cfg["mode"] == "replay" and cfg["source"] == "web" and cfg["token_set"]
        off = c.post("/config/offline", json={"current_token": "t0k"})
        assert off.status_code == 200 and off.json()["mode"] == "offline"
    assert not (s.state_path / "replay_config.json").exists()


def test_connected_agent_actually_runs_against_the_server(tmp_path):
    s, factory = setup(tmp_path)
    with TestClient(create_app(s, start_agent=True, client_factory=factory)) as c:
        assert c.post("/config/replay", json={"market_api_url": "http://instructor.test",
                                              "market_api_token": "t0k"}).status_code == 200
        import time
        deadline = time.time() + 60
        while time.time() < deadline:
            st = c.get("/agent/status").json()
            if st["last_action"] == "FETCH":
                break
            time.sleep(0.2)
        # the new agent polled the evaluator's server with the entered token and session
        assert st["mode"] == "replay" and st["last_action"] == "FETCH", st
        assert st["state"] not in ("CONFIG_ERROR", "ERROR"), st


def test_url_only_uses_preset_token_safely(tmp_path, monkeypatch):
    import dataclasses
    s, factory = setup(tmp_path)
    # without a preset token, the URL alone is not enough
    with TestClient(create_app(s, start_agent=False, client_factory=factory)) as c:
        r = c.post("/config/replay", json={"market_api_url": "http://instructor.test"})
        assert r.status_code == 400 and r.json()["error_code"] == "TOKEN_REQUIRED"   # server demanded one

    s = dataclasses.replace(s, market_api_token="t0k")         # student put the token in .env
    monkeypatch.setenv("MARKET_API_ALLOWED_HOSTS", "instructor.test")
    with TestClient(create_app(s, start_agent=False, client_factory=factory)) as c:
        cfg = c.get("/config/replay").json()
        assert cfg["preset_token_available"] and cfg["preset_token_hosts"] == ["instructor.test"]
        assert "t0k" not in c.get("/config/replay").text
        # the preset token is never sent to a host outside the allowlist
        r = c.post("/config/replay", json={"market_api_url": "http://evil.test"})
        assert r.status_code == 403 and r.json()["error_code"] == "HOST_NOT_ALLOWED"
        # URL only: token from .env, session id from the server
        r = c.post("/config/replay", json={"market_api_url": "http://instructor.test"})
        assert r.status_code == 200, r.text
        assert r.json()["used_preset_token"] and r.json()["session_id"] == "s-1" and "t0k" not in r.text
        # the evaluator may re-enter a URL later without knowing the token
        assert c.post("/config/replay", json={"market_api_url": "http://instructor.test"}).status_code == 200
    stored = json.loads((s.state_path / "replay_config.json").read_text())
    assert stored["market_api_token"] is None and stored["use_preset_token"] is True   # token stays in .env
    with TestClient(create_app(s, start_agent=False, client_factory=factory)) as c:   # restart
        assert c.get("/config/replay").json()["mode"] == "replay"


def test_url_only_connects_to_an_open_server(tmp_path):
    """Evaluator types only the base URL: no token, no session id."""
    s, _ = setup(tmp_path)
    df = synthetic_bars(800)
    market = MockMarket(df, token="t0k", session_id="s-open", roll_no="22I-1177", warmup=650, n_events=3)
    app = create_mock_app(market)

    @app.middleware("http")
    async def open_server(request, call_next):        # this server does not require a token
        request.scope["headers"] = [(k, v) for k, v in request.scope["headers"] if k != b"authorization"] + \
                                   [(b"authorization", b"Bearer t0k")]
        return await call_next(request)

    http = TestClient(app)
    factory = lambda url, token: MarketClient("http://testserver", token, http=http)
    with TestClient(create_app(s, start_agent=True, client_factory=factory)) as c:
        r = c.post("/config/replay", json={"market_api_url": "http://open.test"})
        assert r.status_code == 200, r.text
        assert r.json()["session_id"] == "s-open" and r.json()["mode"] == "replay"
        import time
        for _ in range(100):
            st = c.get("/agent/status").json()
            if st["last_action"] == "FETCH":
                break
            time.sleep(0.2)
        assert st["state"] not in ("CONFIG_ERROR", "ERROR") and st["last_action"] == "FETCH", st
    stored = json.loads((s.state_path / "replay_config.json").read_text())
    assert stored["no_token"] is True
    with TestClient(create_app(s, start_agent=False, client_factory=factory)) as c:     # restart keeps it
        assert c.get("/config/replay").json()["mode"] == "replay"
