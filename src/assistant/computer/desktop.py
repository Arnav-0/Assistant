"""Desktop tools: screenshots, app launching. Experimental."""

from __future__ import annotations

import asyncio
import platform
import subprocess
import time
from pathlib import Path

import structlog

from src.assistant.config import settings

log = structlog.get_logger()


async def take_screenshot(save_path: str | None = None) -> bytes | str:
    """Capture a screenshot of the entire screen. Returns PNG bytes or file path."""
    path = save_path or str(settings.data_dir / f"screenshot_{int(time.time())}.png")

    try:
        if platform.system() == "Darwin":
            await asyncio.to_thread(
                subprocess.run,
                ["screencapture", "-x", path],
                timeout=10,
            )
        elif platform.system() == "Linux":
            await asyncio.to_thread(
                subprocess.run,
                ["scrot", path],
                timeout=10,
            )
        else:
            return "Screenshots not supported on this platform."

        p = Path(path)
        if p.exists():
            log.info("screenshot_taken", path=path, size=p.stat().st_size)
            return path
        return "Screenshot failed: file not created."
    except FileNotFoundError:
        return "Screenshot tool not found. Install screencapture (macOS) or scrot (Linux)."
    except Exception as e:
        return f"Screenshot error: {e}"


async def get_active_window() -> str:
    """Get info about the currently active window."""
    try:
        if platform.system() == "Darwin":
            result = await asyncio.to_thread(
                subprocess.run,
                [
                    "osascript",
                    "-e",
                    'tell application "System Events" to get name of first application process whose frontmost is true',
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return f"Active window: {result.stdout.strip()}"
        return "Active window detection not supported on this platform."
    except Exception as e:
        return f"Error: {e}"


async def list_running_apps() -> str:
    """List currently running applications."""
    try:
        if platform.system() == "Darwin":
            result = await asyncio.to_thread(
                subprocess.run,
                [
                    "osascript",
                    "-e",
                    'tell application "System Events" to get name of every application process whose background only is false',
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            apps = result.stdout.strip().split(", ")
            return "Running apps:\n" + "\n".join(f"- {app}" for app in sorted(apps))
        elif platform.system() == "Linux":
            result = await asyncio.to_thread(
                subprocess.run,
                ["wmctrl", "-l"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return result.stdout.strip() or "No windows found."
        return "Not supported on this platform."
    except Exception as e:
        return f"Error: {e}"
