"""Tests for MCP infrastructure."""

from __future__ import annotations

import pytest


class TestMCPManager:
    def test_init(self):
        from src.assistant.tools.mcp_client import MCPManager

        mgr = MCPManager()
        assert mgr.connected_servers == []
        assert mgr.get_all_tools() == []

    @pytest.mark.asyncio
    async def test_call_unknown_tool(self):
        from src.assistant.tools.mcp_client import MCPManager

        mgr = MCPManager()
        result = await mgr.call_tool("nonexistent", {})
        assert "Error" in result

    @pytest.mark.asyncio
    async def test_connect_system_server(self):
        """Test connecting to the system-tools MCP server."""
        from src.assistant.tools.mcp_client import MCPManager

        mgr = MCPManager()
        try:
            tools = await mgr.add_server(
                name="system",
                command="uv",
                args=["run", "python", "-m", "src.assistant.tools.mcp_servers.system_server"],
            )

            # Should discover tools
            assert len(tools) >= 4
            tool_names = [t["name"] for t in tools]
            assert "run_shell" in tool_names
            assert "get_clipboard" in tool_names
            assert "notify" in tool_names

            # Should appear in connected list
            assert "system" in mgr.connected_servers

            # Should have schemas
            schemas = mgr.get_all_tools()
            assert len(schemas) >= 4

            # Test calling a tool
            result = await mgr.call_tool("run_shell", {"command": "echo hello_mcp_test"})
            assert "hello_mcp_test" in result

        finally:
            await mgr.shutdown()
            assert mgr.connected_servers == []

    @pytest.mark.asyncio
    async def test_disconnect(self):
        from src.assistant.tools.mcp_client import MCPManager

        mgr = MCPManager()
        try:
            await mgr.add_server(
                name="test_sys",
                command="uv",
                args=["run", "python", "-m", "src.assistant.tools.mcp_servers.system_server"],
            )
            assert "test_sys" in mgr.connected_servers

            await mgr.remove_server("test_sys")
            assert "test_sys" not in mgr.connected_servers
            assert mgr.get_all_tools() == []
        finally:
            await mgr.shutdown()


class TestMCPAPI:
    def test_mcp_servers_list(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient

        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app

            client = TestClient(app, raise_server_exceptions=False)

            resp = client.get("/mcp/servers")
            assert resp.status_code == 200
            assert resp.json() == {"servers": {}}

    def test_mcp_tools_list(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient

        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app

            client = TestClient(app, raise_server_exceptions=False)

            resp = client.get("/mcp/tools")
            assert resp.status_code == 200
            assert resp.json() == {"tools": []}


class TestSystemMCPServer:
    @pytest.mark.asyncio
    async def test_run_shell_safe_command(self):
        """Test running a safe command through MCP."""
        from src.assistant.tools.mcp_client import MCPManager

        mgr = MCPManager()
        try:
            await mgr.add_server(
                name="sys",
                command="uv",
                args=["run", "python", "-m", "src.assistant.tools.mcp_servers.system_server"],
            )

            result = await mgr.call_tool("run_shell", {"command": "echo test123"})
            assert "test123" in result

            result = await mgr.call_tool("run_shell", {"command": "date"})
            assert len(result) > 0

        finally:
            await mgr.shutdown()

    @pytest.mark.asyncio
    async def test_run_shell_blocked_command(self):
        """Test that dangerous commands are blocked."""
        from src.assistant.tools.mcp_client import MCPManager

        mgr = MCPManager()
        try:
            await mgr.add_server(
                name="sys",
                command="uv",
                args=["run", "python", "-m", "src.assistant.tools.mcp_servers.system_server"],
            )

            result = await mgr.call_tool("run_shell", {"command": "rm -rf /"})
            assert "not in the allowlist" in result.lower() or "error" in result.lower()

        finally:
            await mgr.shutdown()
