from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter

from app.config import Settings
from app.schemas.api import ScreenRequest, ScreenResponse
from app.security import verify_password
from app.tools.chem.errors import ErrorClass

EVAL_SUMMARY = Path(__file__).resolve().parents[2] / "evals" / "results" / "summary.json"


def make_router(limiter: Limiter, settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/api")

    # HEAD is accepted because some uptime monitors probe with HEAD.
    @router.api_route("/health", methods=["GET", "HEAD"])
    async def health() -> dict:
        return {"status": "ok"}

    @router.post("/auth/check")
    @limiter.limit(settings.rate_limit_auth)
    async def auth_check(request: Request) -> dict:
        verify_password(request, settings)
        return {"ok": True}

    @router.post("/screen", response_model=ScreenResponse)
    @limiter.limit(settings.rate_limit_screen)
    async def screen(request: Request, body: ScreenRequest):
        verify_password(request, settings)
        result: ScreenResponse = await request.app.state.service.run(body.query)
        await request.app.state.recorder.record(result)
        if (
            any(e.error_class == ErrorClass.BUDGET_EXCEEDED.value and not e.recovered for e in result.errors)
            and result.status == "failed"
        ):
            return JSONResponse(status_code=503, content=json.loads(result.model_dump_json()))
        return result

    @router.get("/audit/live")
    @limiter.limit(settings.rate_limit_screen)
    async def audit_live(request: Request) -> dict:
        verify_password(request, settings)
        summary = await request.app.state.recorder.summary()
        summary["daily_budget_usd"] = settings.daily_budget_usd
        summary["spent_today_usd"] = round(request.app.state.budget.spent, 6)
        return summary

    @router.get("/audit/evals")
    @limiter.limit(settings.rate_limit_screen)
    async def audit_evals(request: Request) -> dict:
        verify_password(request, settings)
        if not EVAL_SUMMARY.exists():
            return {"available": False}
        return {"available": True, **json.loads(EVAL_SUMMARY.read_text(encoding="utf-8"))}

    return router
