"""Privacy control API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.assistant.api.deps import get_agent
from src.assistant.core.agent import Agent

router = APIRouter(prefix="/privacy")


@router.get("/status")
async def privacy_status(agent: Agent = Depends(get_agent)) -> dict:
    """Show what data the system stores and privacy settings."""
    memories = await agent.long_term.get_all(limit=1000)
    return {
        "total_memories": len(memories),
        "redis_connected": agent.working.available,
        "sensitive_routing": "local",
        "memory_categories": _count_categories(memories),
    }


@router.delete("/memories")
async def delete_memories(
    query: str | None = None,
    agent: Agent = Depends(get_agent),
) -> dict:
    """Delete memories. With query: delete matching. Without: delete ALL."""
    if query:
        results = await agent.long_term.search(query, limit=50)
        for m in results:
            await agent.long_term.delete(m.id)
        return {"deleted": len(results), "query": query}
    else:
        all_mems = await agent.long_term.get_all(limit=10000)
        for m in all_mems:
            await agent.long_term.delete(m.id)
        return {"deleted": len(all_mems), "query": "ALL"}


@router.delete("/conversation/{conversation_id}")
async def forget_conversation(
    conversation_id: str,
    agent: Agent = Depends(get_agent),
) -> dict:
    """Delete a specific conversation from working memory."""
    await agent.working.clear_conversation(conversation_id)
    return {"forgotten": conversation_id}


def _count_categories(memories) -> dict:
    counts: dict[str, int] = {}
    for m in memories:
        counts[m.category] = counts.get(m.category, 0) + 1
    return counts
