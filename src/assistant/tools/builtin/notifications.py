"""Desktop notifications — actually reach the user."""

from __future__ import annotations

import asyncio
import platform
import subprocess

import structlog

log = structlog.get_logger()


async def send_desktop_notification(title: str, message: str) -> bool:
    """Send a real desktop notification. Returns True if sent."""
    system = platform.system()
    # Sanitize for shell safety
    safe_title = title.replace('"', "'")[:200]
    safe_msg = message.replace('"', "'")[:500]

    try:
        if system == "Darwin":
            await asyncio.to_thread(
                subprocess.run,
                [
                    "osascript",
                    "-e",
                    f'display notification "{safe_msg}" with title "{safe_title}" sound name "Glass"',
                ],
                timeout=5,
            )
            log.info("desktop_notification_sent", title=safe_title[:50])
            return True
        elif system == "Linux":
            await asyncio.to_thread(
                subprocess.run,
                ["notify-send", "-u", "normal", safe_title, safe_msg],
                timeout=5,
            )
            log.info("desktop_notification_sent", title=safe_title[:50])
            return True
        else:
            log.warning("desktop_notification_unsupported", system=system)
            return False
    except Exception as e:
        log.warning("desktop_notification_failed", error=str(e))
        return False
