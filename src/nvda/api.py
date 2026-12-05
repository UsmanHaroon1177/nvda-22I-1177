"""Student-hosted REST API (port 8000). Starting the app starts the agent automatically:
offline mode bootstraps the model and produces a local decision; replay mode starts the
authenticated polling listener. No manual commands are needed in either mode."""
from __future__ import annotations

import hmac
import logging
import threading
from contextlib import asynccontextmanager
import dataclasses
from datetime import date
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics as MX
from . import runtime_config
from .agent import Agent
from .client import MarketClient
from .config import Settings
from .features import baseline_probability, latest_features, make_labels
from .model import predict_proba

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("nvda.api")


def create_app(settings: Settings | None = None, agent: Agent | None = None, start_agent: bool = True,
               client_factory=MarketClient) -> FastAPI:
    settings = settings or Settings.from_env()
    # Token the student placed in .env (MARKET_API_TOKEN) ahead of time: lets the evaluator connect
    # by entering only the base URL. It is never shown and only sent to allowed hosts.
    preset_token = settings.market_api_token
    source = "env" if settings.data_mode == "replay" else "none"
    saved = None
    if agent is None and settings.data_mode != "replay":
        saved = runtime_config.load(settings, preset_token)   # connection entered earlier in the pop-up
        if saved:
            settings = runtime_config.apply(settings, saved)
            source = "web"
    switch_lock = threading.Lock()
    state = {"uses_preset": bool(saved and saved.get("use_preset_token"))}

    def build_agent(s: Settings) -> Agent:
        client = None
        if s.data_mode == "replay" and s.market_api_url and (s.market_api_token or s.extra.get("token_optional")):
            client = client_factory(s.market_api_url, s.market_api_token or "")
        return Agent(s, client)

    def start(app: FastAPI, a: Agent) -> None:
        app.state.agent = a
        app.state.agent_thread = None
        if start_agent and a.s.agent_enabled:
            t = threading.Thread(target=a.run, name="agent", daemon=True)
            t.start()
            app.state.agent_thread = t
            log.info("agent started in %s mode (roll %s)", a.s.data_mode, a.s.roll_no)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.config_source = source
        start(app, agent or build_agent(settings))
        yield
        app.state.agent.stop()

    app = FastAPI(title="NVDA Market Intelligence", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": settings.roll_no}

    @app.get("/ready")
    def ready():
        a: Agent = app.state.agent
        model = a.registry.load_serving()
        ok = model is not None and a.st.get("state") != "CONFIG_ERROR"
        body = {"ready": ok, "model_version": model["version"] if model else None}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def latest():
        a: Agent = app.state.agent
        if a.latest_prediction is None:
            return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"}, status_code=404)
        return a.latest_prediction

    @app.get("/agent/status")
    def status():
        return app.state.agent.status()

    @app.get("/model")
    def model_info():
        a: Agent = app.state.agent
        st = a.registry.state()
        m = a.registry.load_serving()
        return {"serving": st["serving"], "previous": st["previous"],
                "meta": {k: v for k, v in (m["meta"] if m else {}).items() if k not in ("walk_forward",)},
                "records": st["records"][-20:]}

    @app.get("/predict")
    def predict(as_of: str | None = None):
        """On-demand inference for inspection (never submitted, never changes agent state).

        Uses only valid bars dated <= as_of. `in_sample=true` warns that the serving model was
        trained on data after as_of, so the result is not an honest out-of-sample forecast."""
        a: Agent = app.state.agent
        model = a.registry.load_serving()
        if model is None:
            return JSONResponse({"error_code": "MODEL_UNAVAILABLE", "message": "no serving model"}, status_code=503)
        hist = a.history.sort_values("date").reset_index(drop=True)
        if hist.empty:
            return JSONResponse({"error_code": "NO_DATA", "message": "no history loaded"}, status_code=503)
        if as_of is None:
            as_of = str(hist["date"].iloc[-1])
        try:
            as_of = date.fromisoformat(as_of).isoformat()
        except ValueError:
            return JSONResponse({"error_code": "INVALID_DATE", "message": "as_of must be YYYY-MM-DD"}, status_code=422)
        upto = hist[hist["date"] <= as_of]
        if upto.empty or upto["date"].iloc[-1] != as_of:
            return JSONResponse({"error_code": "NOT_A_SESSION", "message": f"{as_of} is not a trading session in the "
                                 f"loaded history ({hist['date'].iloc[0]}..{hist['date'].iloc[-1]})"}, status_code=422)
        feats = latest_features(upto)
        if feats is None:
            return JSONResponse({"error_code": "INSUFFICIENT_DATA", "message": "needs 60 prior sessions"}, status_code=422)
        base = baseline_probability(make_labels(upto).dropna())
        prob = float(predict_proba(model["artifact"]["pipeline"], feats, base)[0])
        later = hist[hist["date"] > as_of]
        target = str(later["date"].iloc[0]) if len(later) else None
        actual = None
        if target is not None:
            actual = "UP" if float(later["close"].iloc[0]) > float(upto["close"].iloc[-1]) else "DOWN"
        trained_through = model["meta"].get("trained_through")
        return {"as_of": as_of, "target_date": target, "probability_up": round(prob, 6),
                "direction": "UP" if prob > 0.5 else "DOWN", "baseline_probability": round(base, 6),
                "model_version": model["version"], "model_sha256": model["sha256"],
                "trained_through": trained_through,
                "in_sample": bool(trained_through and trained_through > as_of),
                "actual_direction": actual, "submitted": False}

    # ------------------------------------------------------------ evaluator connection pop-up
    @app.get("/", response_class=HTMLResponse)
    def home():
        return HTMLResponse(LANDING_PAGE)

    @app.get("/config/replay")
    def get_replay_config():
        return runtime_config.public_view(app.state.settings, app.state.config_source, preset_token)

    def _authorised(body: dict, using_preset: bool = False) -> bool:
        """The first connection is open; changing an active one needs its current token, except
        when both the active and the new connection use the student's preset token (the evaluator
        then only ever types URLs, and the preset token only goes to allowed hosts)."""
        cur: Settings = app.state.settings
        if cur.data_mode != "replay" or not cur.market_api_token:
            return True
        if using_preset and state["uses_preset"]:
            return True
        given = str(body.get("current_token") or "")
        return hmac.compare_digest(given.encode(), cur.market_api_token.encode())

    def _switch(new: Settings, source: str) -> JSONResponse | None:
        old: Agent = app.state.agent
        old.stop()
        th = getattr(app.state, "agent_thread", None)
        if th is not None:
            th.join(timeout=30)
            if th.is_alive():
                return JSONResponse({"error_code": "BUSY", "message": "the agent is finishing a submission; "
                                     "try again in a few seconds"}, status_code=409)
        app.state.settings = new
        app.state.config_source = source
        start(app, build_agent(new))
        return None

    @app.post("/config/replay")
    async def set_replay_config(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return JSONResponse({"error_code": "INVALID_BODY", "message": "send a JSON object"}, status_code=422)
        url = str(body.get("market_api_url") or "").strip().rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        token = str(body.get("market_api_token") or "").strip()
        session_id = str(body.get("session_id") or "").strip()
        if not runtime_config.valid_url(url):
            return JSONResponse({"error_code": "INVALID_CONFIG", "message": "API base URL must start with "
                                 "http:// or https://"}, status_code=422)
        using_preset = not token
        no_token = using_preset and not preset_token      # URL only: try the server without a token
        if no_token:
            using_preset = False
        if using_preset:
            if not runtime_config.preset_allowed(url):
                return JSONResponse({"error_code": "HOST_NOT_ALLOWED", "message": "the preset token is only "
                                     "sent to the configured market API host; enter a token to use another "
                                     "server"}, status_code=403)
            token = preset_token
        if not _authorised(body, using_preset):
            return JSONResponse({"error_code": "FORBIDDEN", "message": "a connection is already active; "
                                 "enter its current token to change it"}, status_code=403)
        probe = client_factory(url, token).session()          # check before switching
        if probe.status is None:
            return JSONResponse({"error_code": "UNREACHABLE", "message": f"cannot reach {url}/v1/session: "
                                 f"{probe.error}"}, status_code=502)
        if probe.status in (401, 403) and no_token:
            return JSONResponse({"error_code": "TOKEN_REQUIRED", "message": f"{url} requires a bearer token; "
                                 "enter it in the optional token field"}, status_code=400)
        if probe.status in (401, 403):
            return JSONResponse({"error_code": "TOKEN_REJECTED", "message": f"{url} rejected the token "
                                 f"(HTTP {probe.status})"}, status_code=400)
        if not probe.ok or not isinstance(probe.body, dict):
            return JSONResponse({"error_code": "SESSION_ERROR", "message": f"GET /v1/session returned "
                                 f"{probe.error or probe.status}"}, status_code=400)
        server_session = probe.body.get("session_id")
        if not session_id:
            session_id = str(server_session or "")
        if not session_id:
            return JSONResponse({"error_code": "INVALID_CONFIG", "message": "session id missing and the "
                                 "server did not report one"}, status_code=422)
        if server_session and server_session != session_id:
            return JSONResponse({"error_code": "SESSION_MISMATCH", "message": f"server reports session "
                                 f"{server_session!r}, not {session_id!r}"}, status_code=400)
        with switch_lock:
            cfg = {"market_api_url": url, "market_api_token": token, "session_id": session_id,
                   "no_token": no_token}
            new = runtime_config.apply(app.state.settings, cfg)
            busy = _switch(new, "web")
            if busy:
                return busy
            # a preset token stays in .env only; the file just records that it was used
            runtime_config.save(new, {**cfg, "market_api_token": None, "use_preset_token": True}
                                if using_preset else cfg)
            state["uses_preset"] = using_preset
        log.info("replay connection switched from the web pop-up to %s (session %s)", url, session_id)
        return {"connected": True, "used_preset_token": using_preset,
                "session": {k: probe.body.get(k) for k in ("session_id", "phase", "event_id")},
                **runtime_config.public_view(app.state.settings, "web", preset_token)}

    @app.post("/config/offline")
    async def reset_to_offline(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict) or not _authorised(body, using_preset=True):
            return JSONResponse({"error_code": "FORBIDDEN", "message": "enter the current token"}, status_code=403)
        with switch_lock:
            new = dataclasses.replace(app.state.settings, data_mode="offline", market_api_url=None,
                                      market_api_token=None, session_id=None)
            busy = _switch(new, "none")
            if busy:
                return busy
            runtime_config.clear(new)
            state["uses_preset"] = False
        return runtime_config.public_view(app.state.settings, "none", preset_token)

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(MX.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    return app


LANDING_PAGE = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


def main() -> None:  # pragma: no cover
    import uvicorn
    uvicorn.run("nvda.api:create_app", factory=True, host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":  # pragma: no cover
    main()
