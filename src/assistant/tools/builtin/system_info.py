from __future__ import annotations

import platform
from datetime import datetime, timezone

from src.assistant.tools.registry import ToolRegistry


def register(registry: ToolRegistry) -> None:
    """Register system info tools."""

    @registry.tool(
        name="get_current_datetime",
        description="Get the current date, time, and timezone. Use this when the user asks about the current time, date, or day of the week.",
    )
    async def get_current_datetime() -> str:
        now = datetime.now()
        utc_now = datetime.now(timezone.utc)
        return (
            f"Local: {now.strftime('%A, %B %d, %Y at %I:%M %p')}\n"
            f"UTC: {utc_now.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
            f"Timezone offset: {now.astimezone().strftime('%z')}"
        )

    @registry.tool(
        name="get_system_info",
        description="Get basic system information like OS, architecture, and Python version.",
    )
    async def get_system_info() -> str:
        return (
            f"OS: {platform.system()} {platform.release()}\n"
            f"Architecture: {platform.machine()}\n"
            f"Python: {platform.python_version()}\n"
            f"Hostname: {platform.node()}"
        )
