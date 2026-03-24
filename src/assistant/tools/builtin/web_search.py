from __future__ import annotations

import asyncio

from src.assistant.tools.registry import ToolRegistry


def _ddg_search(query: str, max_results: int = 5) -> list[dict]:
    """Synchronous DuckDuckGo search — must run in a thread."""
    from ddgs import DDGS

    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


def register(registry: ToolRegistry) -> None:
    """Register web search tools."""

    @registry.tool(
        name="web_search",
        description="Search the internet for current information. Use this for recent events, news, people, or facts you're uncertain about.",
    )
    async def web_search(query: str) -> str:
        """Search the web and return results."""
        # DuckDuckGo (synchronous library — run in thread to avoid blocking)
        try:
            results = await asyncio.to_thread(_ddg_search, query, 5)
            if results:
                formatted = []
                for r in results:
                    formatted.append(f"**{r['title']}**\n{r['body']}\nSource: {r['href']}")
                return "\n\n".join(formatted)
        except Exception:
            pass

        # Tavily fallback
        try:
            return await _tavily_search(query)
        except Exception:
            pass

        return "Search returned no results. Answer from your own knowledge if possible."


async def _tavily_search(query: str) -> str:
    """Fallback search via Tavily API."""
    from src.assistant.config import settings

    if not settings.tavily_api_key:
        raise ValueError("No Tavily key")

    from tavily import TavilyClient

    client = TavilyClient(api_key=settings.tavily_api_key)
    response = await asyncio.to_thread(client.search, query, max_results=5)

    results = response.get("results", [])
    if not results:
        return "No results found."

    formatted = []
    for r in results:
        formatted.append(f"**{r['title']}**\n{r['content']}\nSource: {r['url']}")
    return "\n\n".join(formatted)
