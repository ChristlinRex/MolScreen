"""SQLite log of per-request telemetry. Stores metrics and error classes only, never the user's text."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from pathlib import Path

from app.schemas.api import ScreenResponse

log = logging.getLogger("molscreen")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    request_id TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    status TEXT NOT NULL,
    n_compounds INTEGER NOT NULL,
    llm_calls INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    usd REAL NOT NULL,
    latency_ms REAL NOT NULL,
    pubchem_calls INTEGER NOT NULL,
    unrecovered_errors TEXT NOT NULL,
    recovered_errors TEXT NOT NULL
)
"""


class Recorder:
    def __init__(self, path: str):
        self._path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(_SCHEMA)
        self._conn.commit()
        self._lock = asyncio.Lock()

    def _insert(self, r: ScreenResponse) -> None:
        t = r.telemetry
        unrec = [e.error_class for e in r.errors if not e.recovered]
        rec = [e.error_class for e in r.errors if e.recovered]
        self._conn.execute(
            "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                r.request_id,
                time.time(),
                r.status,
                len(r.compounds),
                t.llm_calls,
                t.input_tokens,
                t.output_tokens,
                t.usd,
                t.latency_ms,
                t.pubchem_calls,
                json.dumps(unrec),
                json.dumps(rec),
            ),
        )
        self._conn.commit()

    async def record(self, r: ScreenResponse) -> None:
        try:
            async with self._lock:
                await asyncio.to_thread(self._insert, r)
        except Exception:  # telemetry must never fail a request
            log.warning("telemetry write failed", exc_info=True)

    def _summary(self) -> dict:
        cur = self._conn.cursor()
        row = cur.execute(
            "SELECT COUNT(*), COALESCE(SUM(usd),0), COALESCE(AVG(usd),0), COALESCE(AVG(latency_ms),0),"
            " COALESCE(AVG(llm_calls),0), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0)"
            " FROM runs"
        ).fetchone()
        by_status = dict(cur.execute("SELECT status, COUNT(*) FROM runs GROUP BY status").fetchall())
        failures: dict[str, int] = {}
        recovered: dict[str, int] = {}
        for u, rc in cur.execute("SELECT unrecovered_errors, recovered_errors FROM runs").fetchall():
            for c in json.loads(u):
                failures[c] = failures.get(c, 0) + 1
            for c in json.loads(rc):
                recovered[c] = recovered.get(c, 0) + 1
        lat = [x[0] for x in cur.execute("SELECT latency_ms FROM runs ORDER BY latency_ms").fetchall()]

        def pct(p: float) -> float:
            return round(lat[min(len(lat) - 1, int(p * len(lat)))], 1) if lat else 0.0

        return {
            "requests": row[0],
            "total_usd": round(row[1], 6),
            "avg_usd": round(row[2], 6),
            "avg_latency_ms": round(row[3], 1),
            "p50_latency_ms": pct(0.5),
            "p95_latency_ms": pct(0.95),
            "avg_llm_calls": round(row[4], 2),
            "input_tokens": row[5],
            "output_tokens": row[6],
            "by_status": by_status,
            "unrecovered_failures": failures,
            "recovered_failures": recovered,
        }

    async def summary(self) -> dict:
        async with self._lock:
            return await asyncio.to_thread(self._summary)
