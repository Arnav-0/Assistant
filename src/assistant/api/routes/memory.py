from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from src.assistant.api.deps import get_agent
from src.assistant.core.agent import Agent

router = APIRouter(prefix="/memory")


class MemorySearchResponse(BaseModel):
    memories: list[dict]


@router.get("/search")
async def search_memories(
    q: str,
    limit: int = 5,
    agent: Agent = Depends(get_agent),
) -> MemorySearchResponse:
    """Search long-term memories by semantic similarity."""
    results = await agent.long_term.search(q, limit=limit)
    return MemorySearchResponse(
        memories=[
            {
                "id": m.id,
                "content": m.content,
                "category": m.category,
                "importance": m.importance,
                "access_count": m.access_count,
            }
            for m in results
        ]
    )


@router.get("/all")
async def list_memories(
    limit: int = 50,
    agent: Agent = Depends(get_agent),
) -> MemorySearchResponse:
    """List all memories ordered by importance."""
    results = await agent.long_term.get_all(limit=limit)
    return MemorySearchResponse(
        memories=[
            {
                "id": m.id,
                "content": m.content,
                "category": m.category,
                "importance": m.importance,
                "access_count": m.access_count,
            }
            for m in results
        ]
    )


@router.delete("/{memory_id}")
async def delete_memory(
    memory_id: int,
    agent: Agent = Depends(get_agent),
) -> dict:
    """Delete a specific memory."""
    await agent.long_term.delete(memory_id)
    return {"deleted": memory_id}
