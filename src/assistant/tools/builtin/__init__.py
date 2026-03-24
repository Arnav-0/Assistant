from __future__ import annotations

from src.assistant.tools.registry import ToolRegistry
from src.assistant.tools.builtin import (
    browser_tools,
    calculator,
    expenses,
    filesystem,
    notes,
    reminders,
    system_info,
    system_monitor,
    todos,
    weather,
    web_search,
)


def register_all(registry: ToolRegistry) -> None:
    """Register all built-in tools."""
    calculator.register(registry)
    expenses.register(registry)
    filesystem.register(registry)
    notes.register(registry)
    reminders.register(registry)
    system_info.register(registry)
    system_monitor.register(registry)
    todos.register(registry)
    weather.register(registry)
    web_search.register(registry)
    browser_tools.register(registry)
