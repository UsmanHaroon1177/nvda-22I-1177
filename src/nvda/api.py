"""Student-hosted REST API (port 8000). Starting the app starts the agent automatically:
offline mode bootstraps the model and produces a local decision; replay mode starts the
authenticated polling listener. No manual commands are needed in either mode."""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics as MX
from .agent import Agent
from .client import MarketClient
from .config import Settings
from .features import baseline_probability, latest_features, make_labels
from .model import predict_proba

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("nvda.api")


def create_app(settings: Settings | None = None, agent: Agent | None = None, start_agent: bool = True) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        a = agent
        if a is None:
            client = None
            if settings.data_mode == "replay" and settings.market_api_url and settings.market_api_token:
                client = MarketClient(settings.market_api_url, settings.market_api_token)
            a = Agent(settings, client)
        app.state.agent = a
        if start_agent and settings.agent_enabled:
            t = threading.Thread(target=a.run, name="agent", daemon=True)
            t.start()
            log.info("agent started in %s mode (roll %s)", settings.data_mode, settings.roll_no)
        yield
        a.stop()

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

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(MX.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    return app


def main() -> None:  # pragma: no cover
    import uvicorn
    uvicorn.run("nvda.api:create_app", factory=True, host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":  # pragma: no cover
    main()
