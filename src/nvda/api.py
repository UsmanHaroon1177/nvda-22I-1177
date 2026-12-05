"""Student-hosted REST API (port 8000). Starting the app starts the agent automatically:
offline mode bootstraps the model and produces a local decision; replay mode starts the
authenticated polling listener. No manual commands are needed in either mode."""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics as MX
from .agent import Agent
from .client import MarketClient
from .config import Settings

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

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(MX.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    return app


def main() -> None:  # pragma: no cover
    import uvicorn
    uvicorn.run("nvda.api:create_app", factory=True, host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":  # pragma: no cover
    main()
