"""Tests for the tool registry and built-in tools."""

from __future__ import annotations

import pytest

from src.assistant.tools.registry import ToolRegistry


class TestToolRegistry:
    def test_register_tool(self):
        registry = ToolRegistry()

        @registry.tool(name="test_tool", description="A test tool")
        async def test_tool(query: str) -> str:
            return f"result: {query}"

        assert "test_tool" in registry._tools
        schemas = registry.get_schemas()
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "test_tool"
        assert schemas[0]["function"]["description"] == "A test tool"

    def test_register_multiple_tools(self):
        registry = ToolRegistry()

        @registry.tool(name="tool_a", description="Tool A")
        async def tool_a() -> str:
            return "a"

        @registry.tool(name="tool_b", description="Tool B")
        async def tool_b(x: int) -> str:
            return str(x)

        assert len(registry.get_schemas()) == 2

    @pytest.mark.asyncio
    async def test_execute_async_tool(self):
        registry = ToolRegistry()

        @registry.tool(name="add", description="Add numbers")
        async def add(a: int, b: int) -> int:
            return a + b

        result = await registry.execute("add", {"a": 3, "b": 4})
        assert result == 7

    @pytest.mark.asyncio
    async def test_execute_sync_tool(self):
        registry = ToolRegistry()

        @registry.tool(name="greet", description="Greet")
        def greet(name: str) -> str:
            return f"Hello {name}"

        result = await registry.execute("greet", {"name": "Arnav"})
        assert result == "Hello Arnav"

    @pytest.mark.asyncio
    async def test_execute_unknown_tool(self):
        registry = ToolRegistry()
        result = await registry.execute("nonexistent", {})
        assert "Error" in str(result)

    @pytest.mark.asyncio
    async def test_execute_tool_error_handling(self):
        registry = ToolRegistry()

        @registry.tool(name="fail", description="Always fails")
        async def fail() -> str:
            raise ValueError("deliberate error")

        result = await registry.execute("fail", {})
        assert "Error" in str(result)
        assert "deliberate error" in str(result)

    def test_schema_generation(self):
        registry = ToolRegistry()

        @registry.tool(name="search", description="Search things")
        async def search(query: str, limit: int = 5) -> str:
            return ""

        schema = registry.get_schemas()[0]
        params = schema["function"]["parameters"]
        assert "query" in params["properties"]
        assert "limit" in params["properties"]
        assert "query" in params["required"]
        # limit has a default, so shouldn't be required
        assert "limit" not in params["required"]


class TestCalculatorTool:
    @pytest.mark.asyncio
    async def test_basic_arithmetic(self):
        from src.assistant.tools.builtin.calculator import register

        registry = ToolRegistry()
        register(registry)

        result = await registry.execute("calculate", {"expression": "2 + 3"})
        assert "5" in result

    @pytest.mark.asyncio
    async def test_complex_expression(self):
        from src.assistant.tools.builtin.calculator import register

        registry = ToolRegistry()
        register(registry)

        result = await registry.execute("calculate", {"expression": "2 ** 10"})
        assert "1024" in result

    @pytest.mark.asyncio
    async def test_math_functions(self):
        from src.assistant.tools.builtin.calculator import register

        registry = ToolRegistry()
        register(registry)

        result = await registry.execute("calculate", {"expression": "sqrt(16)"})
        assert "4" in result

    @pytest.mark.asyncio
    async def test_invalid_expression(self):
        from src.assistant.tools.builtin.calculator import register

        registry = ToolRegistry()
        register(registry)

        result = await registry.execute("calculate", {"expression": "import os"})
        assert "Error" in result

    @pytest.mark.asyncio
    async def test_unsafe_expression_rejected(self):
        from src.assistant.tools.builtin.calculator import register

        registry = ToolRegistry()
        register(registry)

        result = await registry.execute("calculate", {"expression": "__import__('os')"})
        assert "Error" in result


class TestSystemInfoTool:
    @pytest.mark.asyncio
    async def test_datetime(self):
        from src.assistant.tools.builtin.system_info import register

        registry = ToolRegistry()
        register(registry)

        result = await registry.execute("get_current_datetime", {})
        assert "Local:" in result
        assert "UTC:" in result

    @pytest.mark.asyncio
    async def test_system_info(self):
        from src.assistant.tools.builtin.system_info import register

        registry = ToolRegistry()
        register(registry)

        result = await registry.execute("get_system_info", {})
        assert "OS:" in result
        assert "Python:" in result


class TestFilesystemTool:
    @pytest.mark.asyncio
    async def test_list_directory(self):
        from src.assistant.tools.builtin.filesystem import register

        registry = ToolRegistry()
        register(registry)

        result = await registry.execute("list_directory", {"path": "~"})
        assert "Error" not in result or "denied" not in result.lower()

    @pytest.mark.asyncio
    async def test_read_nonexistent_file(self):
        from src.assistant.tools.builtin.filesystem import register

        registry = ToolRegistry()
        register(registry)

        result = await registry.execute("read_file", {"path": "~/nonexistent_file_xyz.txt"})
        assert "Error" in result

    @pytest.mark.asyncio
    async def test_sandbox_prevents_access(self):
        from src.assistant.tools.builtin.filesystem import register

        registry = ToolRegistry()
        register(registry)

        result = await registry.execute("read_file", {"path": "/etc/shadow"})
        assert "Error" in result or "denied" in result.lower()
