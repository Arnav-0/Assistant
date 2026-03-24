"""MCP client for connecting to MCP tool servers."""

from __future__ import annotations

from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import structlog

log = structlog.get_logger()


class MCPServerConnection:
    """Manages a connection to a single MCP server."""

    def __init__(
        self, name: str, command: str, args: list[str] | None = None, env: dict | None = None
    ) -> None:
        self.name = name
        self.command = command
        self.args = args or []
        self.env = env
        self._session: ClientSession | None = None
        self._read = None
        self._write = None
        self._cm = None
        self._session_cm = None
        self.tools: list[dict] = []

    async def connect(self) -> None:
        """Connect to the MCP server and discover its tools."""
        server_params = StdioServerParameters(
            command=self.command,
            args=self.args,
            env=self.env,
        )

        self._cm = stdio_client(server_params)
        self._read, self._write = await self._cm.__aenter__()
        self._session_cm = ClientSession(self._read, self._write)
        self._session = await self._session_cm.__aenter__()

        await self._session.initialize()

        # Discover tools
        result = await self._session.list_tools()
        self.tools = []
        for tool in result.tools:
            self.tools.append(
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "input_schema": tool.inputSchema if hasattr(tool, "inputSchema") else {},
                }
            )

        log.info("mcp_server_connected", name=self.name, tools=[t["name"] for t in self.tools])

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Call a tool on this MCP server."""
        if not self._session:
            raise RuntimeError(f"MCP server '{self.name}' not connected")

        result = await self._session.call_tool(name, arguments)

        # Extract text content from result
        parts = []
        for content in result.content:
            if hasattr(content, "text"):
                parts.append(content.text)
            else:
                parts.append(str(content))

        return "\n".join(parts) if parts else ""

    async def disconnect(self) -> None:
        """Disconnect from the MCP server."""
        try:
            if self._session_cm:
                await self._session_cm.__aexit__(None, None, None)
            if self._cm:
                await self._cm.__aexit__(None, None, None)
        except Exception as e:
            log.debug("mcp_disconnect_error", name=self.name, error=str(e))
        finally:
            self._session = None
        log.info("mcp_server_disconnected", name=self.name)


class MCPManager:
    """Manages multiple MCP server connections."""

    def __init__(self) -> None:
        self._servers: dict[str, MCPServerConnection] = {}
        self._tool_to_server: dict[str, str] = {}  # tool_name → server_name

    async def add_server(
        self, name: str, command: str, args: list[str] | None = None, env: dict | None = None
    ) -> list[dict]:
        """Add and connect to an MCP server. Returns list of discovered tools."""
        if name in self._servers:
            await self.remove_server(name)

        server = MCPServerConnection(name, command, args, env)
        try:
            await server.connect()
        except Exception as e:
            log.error("mcp_server_failed", name=name, error=str(e))
            raise

        self._servers[name] = server

        # Map tool names to server (prefix with server name to avoid conflicts)
        for tool in server.tools:
            full_name = f"{name}__{tool['name']}"
            self._tool_to_server[full_name] = name
            # Also allow bare name if no conflict
            if tool["name"] not in self._tool_to_server:
                self._tool_to_server[tool["name"]] = name

        return server.tools

    async def remove_server(self, name: str) -> None:
        """Disconnect and remove an MCP server."""
        server = self._servers.pop(name, None)
        if server:
            # Remove tool mappings
            self._tool_to_server = {k: v for k, v in self._tool_to_server.items() if v != name}
            await server.disconnect()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Call a tool by name, routing to the correct server."""
        server_name = self._tool_to_server.get(name)
        if not server_name:
            return f"Error: Unknown MCP tool '{name}'"

        server = self._servers.get(server_name)
        if not server:
            return f"Error: MCP server '{server_name}' not connected"

        # Strip server prefix if present
        bare_name = name.split("__", 1)[-1] if "__" in name else name
        try:
            return await server.call_tool(bare_name, arguments)
        except Exception as e:
            log.error("mcp_tool_error", tool=name, error=str(e))
            return f"Error calling MCP tool '{name}': {e}"

    def get_all_tools(self) -> list[dict]:
        """Get schemas for all MCP tools across all servers, in OpenAI function format."""
        tools = []
        for server_name, server in self._servers.items():
            for tool in server.tools:
                tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool["name"],
                            "description": f"[{server_name}] {tool['description']}",
                            "parameters": tool.get(
                                "input_schema", {"type": "object", "properties": {}}
                            ),
                        },
                    }
                )
        return tools

    @property
    def connected_servers(self) -> list[str]:
        return list(self._servers.keys())

    async def shutdown(self) -> None:
        """Disconnect all servers."""
        for name in list(self._servers.keys()):
            await self.remove_server(name)
