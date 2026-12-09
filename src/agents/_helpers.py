"""Shared helper utilities for CareerFlow AI agents."""

from __future__ import annotations

import json
import re
from typing import Any

from src.config import get_settings


def get_latest_user_message(state: dict) -> str:
    """Return the content of the most recent human message in state."""
    for msg in reversed(state.get("messages", [])):
        if hasattr(msg, "type") and msg.type == "human":
            return msg.content or ""
    return ""


def parse_llm_json(content: str) -> dict[str, Any] | None:
    """Parse JSON from an LLM response, stripping optional markdown code fences."""
    if not content:
        return None
    cleaned = content.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, TypeError):
        return None


def safe_qdrant_search(query: str, namespace: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Query Qdrant without failing the agent if Qdrant is offline."""
    try:
        from src.memory.qdrant_store import get_memory

        return get_memory().search(query=query, namespace=namespace, top_k=top_k)
    except Exception:
        return []


def safe_qdrant_upsert(
    documents: list[str],
    metadatas: list[dict[str, Any]] | None = None,
    namespace: str = "default",
) -> int:
    """Upsert documents into Qdrant without failing if Qdrant is offline."""
    try:
        from src.memory.qdrant_store import get_memory

        return get_memory().upsert_documents(
            documents=documents,
            metadatas=metadatas,
            namespace=namespace,
        )
    except Exception:
        return 0


async def safe_qdrant_search_async(query: str, namespace: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Non-blocking Qdrant search with a short timeout so agents never hang."""
    import asyncio

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(safe_qdrant_search, query, namespace, top_k),
            timeout=5.0,
        )
    except Exception:
        return []


async def safe_qdrant_upsert_async(
    documents: list[str],
    metadatas: list[dict[str, Any]] | None = None,
    namespace: str = "default",
) -> int:
    """Non-blocking Qdrant upsert with a short timeout so agents never hang."""
    import asyncio

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(safe_qdrant_upsert, documents, metadatas, namespace),
            timeout=5.0,
        )
    except Exception:
        return 0


async def safe_web_search(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    """Run Tavily web search only when TAVILY_API_KEY is configured."""
    if not get_settings().has_tavily:
        return []
    try:
        from src.tools.web_search import search_web

        return await search_web(query=query, max_results=max_results)
    except Exception:
        return []
