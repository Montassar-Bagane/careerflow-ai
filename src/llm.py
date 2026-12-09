"""
LLM provider factory — returns the right ChatModel for each use-case.

Strategy:
  • Router / light tasks  →  Groq (fast, free cloud)
  • Heavy context tasks   →  Ollama (unlimited, local)
  • Automatic fallback    →  if Groq key missing, use Ollama for everything
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from src.config import get_settings


def get_groq_llm(
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 850,
    **kwargs,
) -> BaseChatModel:
    """Return a Groq-backed ChatModel (cloud, fast, free tier)."""
    from langchain_groq import ChatGroq

    cfg = get_settings()
    return ChatGroq(
        api_key=cfg.groq_api_key,
        model=model or cfg.groq_model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=45.0,
        max_retries=2,
        **kwargs,
    )


def get_ollama_llm(
    model: str | None = None,
    temperature: float = 0.0,
    **kwargs,
) -> BaseChatModel:
    """Return an Ollama-backed ChatModel (local, unlimited)."""
    from langchain_ollama import ChatOllama

    cfg = get_settings()
    return ChatOllama(
        base_url=cfg.ollama_base_url,
        model=model or cfg.ollama_model,
        temperature=temperature,
        **kwargs,
    )


def get_llm(
    purpose: str = "general",
    temperature: float = 0.0,
    **kwargs,
) -> BaseChatModel:
    """Smart router: pick the best LLM provider based on purpose and availability.

    Args:
        purpose: One of "router", "fast", "heavy", "general".
                 • "router" / "fast"  → Groq (or Ollama fallback)
                 • "heavy"            → Ollama (large context)
                 • "general"          → Groq first, Ollama fallback
        temperature: Sampling temperature.
    """
    cfg = get_settings()

    if purpose in ("router", "fast", "general"):
        if cfg.has_groq:
            return get_groq_llm(temperature=temperature, **kwargs)
        return get_ollama_llm(temperature=temperature, **kwargs)

    # purpose == "heavy" or unknown → always local
    return get_ollama_llm(temperature=temperature, **kwargs)
