"""MCP server management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from src.assistant.api.deps import get_agent
from src.assistant.core.agent import Agent

router = APIRouter(prefix="/mcp")


class MCPServerConfig(BaseModel):
    name: str
    command: str
    args: list[str] = []
    env: dict[str, str] | None = None


@router.post("/servers")
async def add_server(
    config: MCPServerConfig,
    agent: Agent = Depends(get_agent),
) -> dict:
    """Connect to an MCP server and discover its tools."""
    try:
        tools = await agent.mcp.add_server(
            name=config.name,
            command=config.command,
            args=config.args,
            env=config.env,
        )
        return {
            "status": "connected",
            "server": config.name,
            "tools": [t["name"] for t in tools],
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to connect to MCP server: {e}")


@router.delete("/servers/{name}")
async def remove_server(
    name: str,
    agent: Agent = Depends(get_agent),
) -> dict:
    """Disconnect an MCP server."""
    await agent.mcp.remove_server(name)
    return {"status": "disconnected", "server": name}


@router.get("/servers")
async def list_servers(
    agent: Agent = Depends(get_agent),
) -> dict:
    """List connected MCP servers and their tools."""
    servers = {}
    for server_name in agent.mcp.connected_servers:
        server = agent.mcp._servers[server_name]
        servers[server_name] = {
            "tools": [t["name"] for t in server.tools],
        }
    return {"servers": servers}


@router.get("/tools")
async def list_mcp_tools(
    agent: Agent = Depends(get_agent),
) -> dict:
    """List all available MCP tools."""
    tools = agent.mcp.get_all_tools()
    return {
        "tools": [
            {"name": t["function"]["name"], "description": t["function"]["description"]}
            for t in tools
        ]
    }
