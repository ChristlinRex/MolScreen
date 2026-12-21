from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.agent.llm import AnthropicLLM, LLMClient
from app.agent.service import ScreeningService
from app.api.routes import make_router
from app.config import Settings, get_settings
from app.security import make_limiter
from app.telemetry.budget import DailyBudget
from app.telemetry.recorder import Recorder
from app.tools.pubchem import PubChemClient


def create_app(settings: Settings | None = None, llm: LLMClient | None = None) -> FastAPI:
    settings = settings or get_settings()
    limiter = make_limiter(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(10.0, connect=5.0),
            headers={"User-Agent": "molscreen/0.1"},
        ) as http:
            pubchem = PubChemClient(http)
            budget = DailyBudget(settings.daily_budget_usd)
            client = llm or AnthropicLLM(settings.anthropic_api_key, settings.llm_timeout_s)
            app.state.budget = budget
            app.state.recorder = Recorder(settings.telemetry_db_path)
            app.state.service = ScreeningService(settings, client, pubchem, budget)
            yield

    app = FastAPI(title="MolScreen", version="0.1.0", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins,
        allow_methods=["GET", "POST"],
        allow_headers=["X-API-Key", "Content-Type"],
    )
    app.include_router(make_router(limiter, settings))
    if settings.static_dir:
        _serve_frontend(app, Path(settings.static_dir))
    return app


def _serve_frontend(app: FastAPI, root: Path) -> None:
    """Serve the built React app from the same service (registered after the /api routes)."""
    root = root.resolve()
    index = root / "index.html"
    if not index.is_file():
        raise RuntimeError(f"STATIC_DIR={root} has no index.html; build the frontend first.")

    @app.get("/{path:path}", include_in_schema=False)
    async def frontend(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found.")
        candidate = (root / path).resolve()
        # Only files inside the static root are served; anything else is the SPA entry point.
        if path and candidate.is_file() and root in candidate.parents:
            # Vite fingerprints files in /assets, so they can be cached forever.
            immutable = candidate.parent.name == "assets"
            headers = {"Cache-Control": "public, max-age=31536000, immutable" if immutable else "no-cache"}
            return FileResponse(candidate, headers=headers)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


def app_factory() -> FastAPI:  # `uvicorn app.main:app_factory --factory`
    return create_app()
