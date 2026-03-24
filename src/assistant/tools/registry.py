from __future__ import annotations

import asyncio
import inspect
from typing import Any, Callable, get_type_hints

import structlog

log = structlog.get_logger()

# Type mapping for JSON Schema
_TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


class ToolRegistry:
    """Registry for tools that can be called by the LLM."""

    def __init__(self) -> None:
        self._tools: dict[str, Callable] = {}
        self._schemas: dict[str, dict] = {}

    def tool(
        self,
        name: str | None = None,
        description: str | None = None,
    ) -> Callable:
        """Decorator to register a function as a tool."""

        def decorator(func: Callable) -> Callable:
            tool_name = name or func.__name__
            tool_desc = description or (func.__doc__ or "").strip()

            # Build parameter schema from type hints
            hints = get_type_hints(func)
            sig = inspect.signature(func)
            properties = {}
            required = []

            for param_name, param in sig.parameters.items():
                if param_name in ("self", "cls"):
                    continue
                param_type = hints.get(param_name, str)
                # Handle Optional types
                json_type = _TYPE_MAP.get(param_type, "string")

                prop: dict[str, Any] = {"type": json_type}

                # Use parameter docstring if available (from description format)
                properties[param_name] = prop

                if param.default is inspect.Parameter.empty:
                    required.append(param_name)
                else:
                    prop["default"] = param.default

            schema = {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": tool_desc,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                },
            }

            self._tools[tool_name] = func
            self._schemas[tool_name] = schema
            log.debug("tool_registered", name=tool_name)
            return func

        return decorator

    def register(self, func: Callable, name: str, description: str, schema: dict) -> None:
        """Manually register a tool with a custom schema."""
        self._tools[name] = func
        self._schemas[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": schema,
            },
        }

    def get_schemas(self) -> list[dict]:
        """Get all tool schemas in LLM function-calling format."""
        return list(self._schemas.values())

    async def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        """Execute a tool by name with given arguments."""
        func = self._tools.get(name)
        if not func:
            return f"Error: Unknown tool '{name}'"

        try:
            if asyncio.iscoroutinefunction(func):
                result = await func(**arguments)
            else:
                result = await asyncio.to_thread(func, **arguments)
            log.info("tool_executed", name=name, success=True)
            return result
        except Exception as e:
            log.error("tool_failed", name=name, error=str(e))
            return f"Error executing {name}: {e}"
