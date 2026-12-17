"""Centralised, validated configuration.

All tunables are read once from the environment (``.env`` is loaded automatically)
and exposed through a frozen settings object. Nothing in the codebase reads
``os.environ`` directly -- that keeps test overrides honest and makes the hard
cost guards impossible to bypass by accident.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load .env from the project root before Settings is instantiated.
load_dotenv(PROJECT_ROOT / ".env", override=False)

RiskTier = Literal["low", "medium", "high", "critical"]
RISK_ORDER: dict[str, int] = {"low": 0, "medium": 1, "high": 2, "critical": 3}


class Settings(BaseSettings):
    """Immutable application settings."""

    model_config = SettingsConfigDict(
        env_file=None,  # dotenv already loaded above (handles non-ASCII paths)
        extra="ignore",
        frozen=True,
        populate_by_name=True,
    )

    # --- LLM gateway --------------------------------------------------------
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1", alias="OPENROUTER_BASE_URL"
    )
    openrouter_app_title: str = Field(default="NEXUS Orchestrator", alias="OPENROUTER_APP_TITLE")
    openrouter_referer: str = Field(default="http://localhost:8000", alias="OPENROUTER_REFERER")
    request_timeout_s: float = Field(default=60.0, alias="REQUEST_TIMEOUT_S")
    max_retries: int = Field(default=2, alias="MAX_RETRIES")

    # --- Execution mode -----------------------------------------------------
    mock_llm: bool = Field(default=True, alias="MOCK_LLM")
    llm_cache_enabled: bool = Field(default=True, alias="LLM_CACHE_ENABLED")
    llm_cache_path: str = Field(default="data/cache/llm_cache.json", alias="LLM_CACHE_PATH")

    # --- Hard cost controls -------------------------------------------------
    global_budget_usd: float = Field(default=1.00, alias="GLOBAL_BUDGET_USD")
    max_cost_per_request_usd: float = Field(default=0.01, alias="MAX_COST_PER_REQUEST_USD")
    default_tenant_budget_usd: float = Field(default=0.25, alias="DEFAULT_TENANT_BUDGET_USD")
    max_output_tokens_hard_cap: int = Field(default=512, alias="MAX_OUTPUT_TOKENS_HARD_CAP")
    # 512 rather than 256: most of the current free tier are reasoning models
    # that spend the completion budget thinking and emit no content below ~512
    # tokens (see nexus.gateway.catalog). A smaller default would push routine
    # work onto the paid tier for no quality gain.
    default_max_output_tokens: int = Field(default=512, alias="DEFAULT_MAX_OUTPUT_TOKENS")

    # --- Persistence --------------------------------------------------------
    nexus_db_path: str = Field(default="data/db/nexus.sqlite", alias="NEXUS_DB_PATH")
    checkpoint_db_path: str = Field(default="data/db/checkpoints.sqlite", alias="CHECKPOINT_DB_PATH")

    # --- API ----------------------------------------------------------------
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: Literal["json", "console"] = Field(default="json", alias="LOG_FORMAT")

    # --- Retrieval ----------------------------------------------------------
    embedding_dim: int = Field(default=384, alias="EMBEDDING_DIM")
    rag_top_k: int = Field(default=5, alias="RAG_TOP_K")
    rag_candidate_k: int = Field(default=20, alias="RAG_CANDIDATE_K")
    hybrid_dense_weight: float = Field(default=0.5, alias="HYBRID_DENSE_WEIGHT")

    # --- HITL ---------------------------------------------------------------
    hitl_risk_threshold: RiskTier = Field(default="high", alias="HITL_RISK_THRESHOLD")

    @field_validator("hybrid_dense_weight")
    @classmethod
    def _weight_in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("HYBRID_DENSE_WEIGHT must be between 0.0 and 1.0")
        return v

    @field_validator("log_level")
    @classmethod
    def _valid_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(allowed)}")
        return v.upper()

    # --- Derived helpers ----------------------------------------------------
    @property
    def live_mode(self) -> bool:
        """True when real, billable OpenRouter calls are permitted."""
        return not self.mock_llm and bool(self.openrouter_api_key)

    def resolve_path(self, relative: str) -> Path:
        """Resolve a configured relative path against the project root."""
        p = Path(relative)
        full = p if p.is_absolute() else PROJECT_ROOT / p
        full.parent.mkdir(parents=True, exist_ok=True)
        return full

    def clamp_output_tokens(self, requested: int | None) -> int:
        """Clamp a caller-supplied token budget to the configured hard cap."""
        value = self.default_max_output_tokens if requested is None else int(requested)
        return max(1, min(value, self.max_output_tokens_hard_cap))

    def requires_approval(self, risk: str) -> bool:
        """Whether an action at ``risk`` must pass through the HITL gate."""
        return RISK_ORDER.get(risk, 0) >= RISK_ORDER[self.hitl_risk_threshold]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()


def reload_settings() -> Settings:
    """Clear the settings cache (used by tests after mutating the environment)."""
    get_settings.cache_clear()
    return get_settings()


def env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean environment flag (used only by entrypoint scripts)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
