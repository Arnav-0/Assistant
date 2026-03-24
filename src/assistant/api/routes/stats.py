"""Monitoring and statistics endpoint."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends

from src.assistant.api.deps import get_agent
from src.assistant.core.agent import Agent

router = APIRouter()

_start_time = time.monotonic()
_request_count = 0
_tool_calls: dict[str, int] = {}


def track_request() -> None:
    global _request_count
    _request_count += 1


def track_tool_call(name: str) -> None:
    _tool_calls[name] = _tool_calls.get(name, 0) + 1


@router.get("/stats")
async def get_stats(agent: Agent = Depends(get_agent)) -> dict:
    """Get system statistics and monitoring info."""
    uptime = time.monotonic() - _start_time
    hours = int(uptime // 3600)
    minutes = int((uptime % 3600) // 60)

    # Memory stats
    memory_count = 0
    try:
        memories = await agent.long_term.get_all(limit=1000)
        memory_count = len(memories)
    except Exception:
        pass

    # MCP stats
    mcp_servers = agent.mcp.connected_servers
    mcp_tools = len(agent.mcp.get_all_tools())

    # Built-in tools
    builtin_tools = len(agent.tools.get_schemas())

    return {
        "uptime": f"{hours}h {minutes}m",
        "uptime_seconds": round(uptime),
        "requests": _request_count,
        "tools": {
            "builtin": builtin_tools,
            "mcp": mcp_tools,
            "total": builtin_tools + mcp_tools,
            "call_counts": _tool_calls,
        },
        "memory": {
            "long_term_count": memory_count,
            "redis_connected": agent.working.available,
        },
        "mcp_servers": mcp_servers,
        "llm_tiers": [{"model": t.model, "name": t.display_name} for t in agent.llm.tiers],
    }
