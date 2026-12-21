"""Per-request step trace.

Every stage of a run appends one event. The trace is returned to the caller in the response so the
UI can show what happened and why; it is not stored by the server.
"""

from __future__ import annotations

import time
from typing import Any

from app.schemas.api import LLMTrace, TraceEvent

MAX_TEXT = 12_000  # per prompt/response string, so a pathological reply cannot bloat the response


def clip(text: str, limit: int = MAX_TEXT) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n... [{len(text) - limit} more characters]"


class Tracer:
    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self.events: list[TraceEvent] = []

    def add(
        self,
        node: str,
        lane: str,
        title: str,
        *,
        status: str = "ok",
        detail: str = "",
        compound: str | None = None,
        ms: float | None = None,
        data: dict[str, Any] | None = None,
        llm: LLMTrace | None = None,
    ) -> TraceEvent:
        event = TraceEvent(
            seq=len(self.events) + 1,
            t_ms=round((time.perf_counter() - self._t0) * 1000, 1),
            node=node,
            lane=lane,  # type: ignore[arg-type]
            status=status,  # type: ignore[arg-type]
            title=title,
            detail=detail,
            compound=compound,
            ms=None if ms is None else round(ms, 1),
            data=data or {},
            llm=llm,
        )
        self.events.append(event)
        return event
