from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- secrets (host env vars; never shipped to the frontend) ---
    anthropic_api_key: str | None = None
    app_password: str = Field(default="", description="Shared password; empty disables the API.")

    # --- models (IDs verified against the Anthropic model list, Nov 2026) ---
    planner_model: str = "claude-haiku-5-5"
    synthesis_model: str = "claude-sonnet-5-5"
    planner_effort: str = "low"
    synthesis_effort: str = "low"
    planner_max_tokens: int = 1500  # headroom: adaptive thinking tokens count toward max_tokens
    synthesis_max_tokens: int = 2000
    llm_timeout_s: float = 60.0

    # --- request limits ---
    max_query_chars: int = 500
    max_compounds: int = 6
    max_repair_attempts: int = 3  # per compound
    max_llm_calls_per_request: int = 8
    deterministic_fallbacks: bool = True  # ablation switch
    check_numbers_in_prose: bool = True  # ablation switch

    # --- spend protection ---
    daily_budget_usd: float = 2.0
    rate_limit_screen: str = "10/minute"
    rate_limit_auth: str = "5/minute"

    # --- web ---
    allowed_origins: str = "http://localhost:5173"
    trust_forwarded_for: bool = False  # set true behind Render/Railway proxies
    telemetry_db_path: str = "data/telemetry.sqlite3"
    # Directory with the built React app. When set, the API also serves the frontend (single service).
    static_dir: str = ""

    @property
    def origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
