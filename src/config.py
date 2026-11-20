"""
Centralised configuration loaded from environment variables / .env file.

All free-tier defaults are set so the project runs out of the box
once the user drops in their API keys.
"""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings — reads from .env automatically."""

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM Providers ──────────────────────────────────────────────
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # ── Vector Store (Qdrant) ──────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "careerflow"

    # ── Observability (LangSmith) ──────────────────────────────────
    langsmith_tracing: bool = True
    langsmith_api_key: str = ""
    langsmith_project: str = "careerflow-ai"

    # ── Web Search (Tavily) ────────────────────────────────────────
    tavily_api_key: str = ""

    # ── Embeddings ─────────────────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"

    # ── Backend ────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # ── Paths ──────────────────────────────────────────────────────
    project_root: Path = _PROJECT_ROOT
    data_dir: Path = _PROJECT_ROOT / "data"

    @property
    def has_groq(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def has_tavily(self) -> bool:
        return bool(self.tavily_api_key)

    @property
    def has_langsmith(self) -> bool:
        return bool(self.langsmith_api_key)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings (singleton)."""
    return Settings()
