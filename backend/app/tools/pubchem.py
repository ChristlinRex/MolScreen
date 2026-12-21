"""PubChem PUG-REST adapter: compound name -> SMILES.

Verified against the live API (Dec 2026):
- Property names are `SMILES` (isomeric) and `ConnectivitySMILES`. The old `CanonicalSMILES` and
  `IsomericSMILES` are silently omitted from responses, so they must not be requested.
- Unknown names return HTTP 404 with `Fault.Code == "PUGREST.NotFound"`.
- The autocomplete endpoint is prefix-based. It does NOT correct misspellings, so it is only used
  as a deterministic fallback for truncated names, and as a hint list for the LLM repair step.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from urllib.parse import quote

import httpx

from app.tools.chem.errors import ChemError, ErrorClass

PUG_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
AUTOCOMPLETE_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/autocomplete/compound"
MAX_NAME_LEN = 100

_NOISE_WORDS = re.compile(
    r"\b(tablets?|capsules?|injection|oral|syrup|cream|ointment|hcl|hydrochloride|"
    r"brand|drug|mg|\d+\s*mg)\b",
    re.IGNORECASE,
)


@dataclass
class Resolved:
    query: str
    matched_name: str
    cid: int
    smiles: str
    inchikey: str | None
    candidates: int = 1  # number of CIDs PubChem returned for the name; >1 means ambiguous
    via: str = "name"  # "name" | "normalized" | "autocomplete"
    suggestions: list[str] = field(default_factory=list)


def normalize_name(name: str) -> str:
    """Conservative cleanup: trademark symbols, dosage-form words, punctuation, whitespace."""
    s = re.sub(r"[®™©]", "", name)
    s = _NOISE_WORDS.sub(" ", s)
    s = re.sub(r"[^\w\s\-\(\),']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _validate_name(name: str) -> str:
    name = (name or "").strip()
    if not name:
        raise ChemError(ErrorClass.SCHEMA_ERROR, "Empty compound name.")
    if len(name) > MAX_NAME_LEN:
        raise ChemError(ErrorClass.SCHEMA_ERROR, f"Compound name longer than {MAX_NAME_LEN} chars.")
    if any(ord(c) < 32 for c in name):
        raise ChemError(ErrorClass.SCHEMA_ERROR, "Compound name contains control characters.")
    return name


class PubChemClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        max_concurrency: int = 4,
        min_interval_s: float = 0.22,  # PubChem allows ~5 requests/second
        retries: int = 3,
        backoff_s: float = 0.5,
        cache_size: int = 512,
        cache_ttl_s: float = 6 * 3600,
    ):
        self._client = client
        self._sem = asyncio.Semaphore(max_concurrency)
        self._min_interval = min_interval_s
        self._retries = retries
        self._backoff = backoff_s
        self._lock = asyncio.Lock()
        self._last_call = 0.0
        self._cache: OrderedDict[str, tuple[float, Resolved]] = OrderedDict()
        self._cache_size = cache_size
        self._cache_ttl = cache_ttl_s
        self.http_calls = 0
        self.cache_hits = 0

    # ---- transport -------------------------------------------------------------------------

    async def _throttle(self) -> None:
        async with self._lock:
            wait = self._last_call + self._min_interval - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()

    async def _get_json(self, url: str) -> tuple[int, dict]:
        """GET with throttling and retry on transient failures. Returns (status, json).

        404 is returned to the caller (it is an answer, not a failure). Other 4xx raise.
        Exhausted retries on 429/5xx/timeouts raise UPSTREAM_UNAVAILABLE.
        """
        last_problem = "unknown"
        for attempt in range(self._retries):
            async with self._sem:
                await self._throttle()
                self.http_calls += 1
                try:
                    resp = await self._client.get(url)
                except (httpx.TimeoutException, httpx.TransportError) as e:
                    last_problem = f"{type(e).__name__}"
                else:
                    if resp.status_code in (200, 404):
                        try:
                            return resp.status_code, resp.json()
                        except ValueError:
                            last_problem = "non-JSON response"
                    elif resp.status_code == 429 or resp.status_code >= 500:
                        last_problem = f"HTTP {resp.status_code}"
                    else:
                        raise ChemError(
                            ErrorClass.NOT_FOUND,
                            f"PubChem rejected the request (HTTP {resp.status_code}).",
                        )
            if attempt < self._retries - 1:
                await asyncio.sleep(self._backoff * (2**attempt))
        raise ChemError(
            ErrorClass.UPSTREAM_UNAVAILABLE,
            f"PubChem unavailable after {self._retries} attempts ({last_problem}).",
        )

    # ---- cache -----------------------------------------------------------------------------

    def _cache_get(self, key: str) -> Resolved | None:
        hit = self._cache.get(key)
        if not hit:
            return None
        ts, value = hit
        if time.monotonic() - ts > self._cache_ttl:
            del self._cache[key]
            return None
        self._cache.move_to_end(key)
        self.cache_hits += 1
        return value

    def _cache_put(self, key: str, value: Resolved) -> None:
        self._cache[key] = (time.monotonic(), value)
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    # ---- API -------------------------------------------------------------------------------

    async def _lookup(self, name: str, via: str) -> Resolved | None:
        key = name.casefold()
        cached = self._cache_get(key)
        if cached:
            return cached
        url = f"{PUG_BASE}/compound/name/{quote(name, safe='')}/property/SMILES,InChIKey,Title/JSON"
        status, body = await self._get_json(url)
        if status == 404:
            return None
        rows = body.get("PropertyTable", {}).get("Properties", [])
        if not rows or not rows[0].get("SMILES"):
            return None
        first = rows[0]
        resolved = Resolved(
            query=name,
            matched_name=first.get("Title") or name,
            cid=int(first["CID"]),
            smiles=first["SMILES"],
            inchikey=first.get("InChIKey"),
            candidates=len(rows),
            via=via,
        )
        self._cache_put(key, resolved)
        return resolved

    async def autocomplete(self, term: str, limit: int = 8) -> list[str]:
        url = f"{AUTOCOMPLETE_BASE}/{quote(term, safe='')}/json?limit={limit}"
        try:
            _, body = await self._get_json(url)
        except ChemError:
            return []
        return list(body.get("dictionary_terms", {}).get("compound", []))[:limit]

    async def resolve_name(self, name: str, *, use_fallbacks: bool = True) -> Resolved:
        """Resolve a compound name to its parent record.

        Deterministic fallbacks (no LLM): exact name, normalized name, then prefix autocomplete
        accepted only for a close textual match (handles truncated names). Anything else raises
        NOT_FOUND carrying the autocomplete suggestions as hints for the LLM repair step.
        """
        name = _validate_name(name)
        found = await self._lookup(name, "name")
        if found:
            return found
        if not use_fallbacks:
            raise ChemError(ErrorClass.NOT_FOUND, f"No PubChem compound matches {name!r}.")

        cleaned = normalize_name(name)
        if cleaned and cleaned.casefold() != name.casefold():
            found = await self._lookup(cleaned, "normalized")
            if found:
                return found

        terms = await self.autocomplete(cleaned or name)
        for term in terms:
            ratio = SequenceMatcher(None, (cleaned or name).casefold(), term.casefold()).ratio()
            if term.casefold().startswith((cleaned or name).casefold()) and ratio >= 0.85:
                found = await self._lookup(term, "autocomplete")
                if found:
                    return found

        err = ChemError(ErrorClass.NOT_FOUND, f"No PubChem compound matches {name!r}.")
        err.suggestions = terms  # type: ignore[attr-defined]
        raise err
