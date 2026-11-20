"""
Web search tool — wraps Tavily API (free tier: 1K searches/month).

Falls back to a no-search response if Tavily key is not configured.
"""

from __future__ import annotations

from src.config import get_settings


async def search_web(query: str, max_results: int = 5) -> list[dict]:
    """Search the web using Tavily API.

    Args:
        query: Search query string.
        max_results: Maximum number of results to return.

    Returns:
        List of dicts with keys: title, url, content, score.
    """
    cfg = get_settings()

    if not cfg.has_tavily:
        return [{
            "title": "Web search unavailable",
            "url": "",
            "content": (
                "Tavily API key not configured. "
                "Add TAVILY_API_KEY to your .env file. "
                "Get a free key at https://tavily.com (1,000 searches/month)."
            ),
            "score": 0.0,
        }]

    from tavily import AsyncTavilyClient

    client = AsyncTavilyClient(api_key=cfg.tavily_api_key)
    response = await client.search(
        query=query,
        max_results=max_results,
        search_depth="basic",
    )

    results = []
    for item in response.get("results", []):
        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
            "score": item.get("score", 0.0),
        })

    return results
