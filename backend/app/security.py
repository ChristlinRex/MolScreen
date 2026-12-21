from __future__ import annotations

import secrets

from fastapi import HTTPException, Request
from slowapi import Limiter

from app.config import Settings


def make_limiter(settings: Settings) -> Limiter:
    def key_func(request: Request) -> str:
        # Behind Render/Railway the socket peer is the proxy; the real client is the first
        # X-Forwarded-For hop. Only trusted when explicitly enabled, otherwise it is spoofable.
        if settings.trust_forwarded_for:
            fwd = request.headers.get("x-forwarded-for")
            if fwd:
                return fwd.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    return Limiter(key_func=key_func)


def verify_password(request: Request, settings: Settings) -> None:
    """Called inside endpoints, after the rate limiter has counted the attempt."""
    if not settings.app_password:
        raise HTTPException(status_code=503, detail="Service is not configured.")
    supplied = request.headers.get("x-api-key", "")
    if not secrets.compare_digest(supplied.encode(), settings.app_password.encode()):
        raise HTTPException(status_code=401, detail="Invalid password.")
