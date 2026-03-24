"""Reminders, timers, and pomodoro — the #1 voice assistant use case."""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timedelta
from typing import Any

import structlog

from src.assistant.tools.registry import ToolRegistry

log = structlog.get_logger()

# In-memory storage (survives within process lifetime)
_reminders: dict[int, dict[str, Any]] = {}
_next_id = 1
_active_tasks: dict[int, asyncio.Task] = {}


def _parse_time(time_str: str) -> datetime | None:
    """Parse natural time expressions into datetime.

    Handles: "in 5 minutes", "in 2 hours", "at 3pm", "at 15:30",
    "tomorrow at 9am", "in 30 seconds", "at 5:00 PM"
    """
    now = datetime.now()
    time_str = time_str.strip().lower()

    # "in X minutes/hours/seconds"
    m = re.match(r"in\s+(\d+)\s*(seconds?|mins?|minutes?|hours?|hrs?)", time_str)
    if m:
        amount = int(m.group(1))
        unit = m.group(2)
        if unit.startswith("s"):
            return now + timedelta(seconds=amount)
        elif unit.startswith("m"):
            return now + timedelta(minutes=amount)
        elif unit.startswith("h"):
            return now + timedelta(hours=amount)

    # "at HH:MM" or "at H:MM PM"
    m = re.match(r"at\s+(\d{1,2}):?(\d{2})?\s*(am|pm)?", time_str)
    if m:
        hour = int(m.group(1))
        minute = int(m.group(2)) if m.group(2) else 0
        ampm = m.group(3)
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)  # Next occurrence
        return target

    # "at Hpm" / "at Ham" (e.g., "at 5pm")
    m = re.match(r"at\s+(\d{1,2})\s*(am|pm)", time_str)
    if m:
        hour = int(m.group(1))
        ampm = m.group(2)
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        target = now.replace(hour=hour, minute=0, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        return target

    # "tomorrow at ..."
    if time_str.startswith("tomorrow"):
        rest = time_str.replace("tomorrow", "").strip()
        parsed = _parse_time(rest)
        if parsed and parsed.date() == now.date():
            return parsed + timedelta(days=1)
        return parsed

    return None


async def _reminder_callback(reminder_id: int) -> None:
    """Wait until reminder time, then fire notification."""
    reminder = _reminders.get(reminder_id)
    if not reminder:
        return

    target = reminder["trigger_time"]
    now = datetime.now()
    delay = (target - now).total_seconds()

    if delay > 0:
        await asyncio.sleep(delay)

    # Fire notification
    reminder["status"] = "fired"
    msg = reminder["message"]
    log.info("reminder_fired", id=reminder_id, message=msg)

    # Send desktop notification
    try:
        from src.assistant.tools.builtin.notifications import send_desktop_notification

        await send_desktop_notification("Reminder", msg)
    except Exception as e:
        log.warning("reminder_notification_failed", error=str(e))


def register(registry: ToolRegistry) -> None:
    """Register reminder and timer tools."""

    @registry.tool(
        name="set_reminder",
        description="Set a reminder. Parameters: message (what to remind), time_str (when: 'in 5 minutes', 'at 3pm', 'tomorrow at 9am', 'in 2 hours').",
    )
    async def set_reminder(message: str, time_str: str) -> str:
        global _next_id
        trigger_time = _parse_time(time_str)
        if not trigger_time:
            return f"Could not parse time: '{time_str}'. Try formats like 'in 5 minutes', 'at 3pm', 'tomorrow at 9am'."

        rid = _next_id
        _next_id += 1
        _reminders[rid] = {
            "id": rid,
            "message": message,
            "time_str": time_str,
            "trigger_time": trigger_time,
            "status": "pending",
            "created_at": datetime.now().isoformat(),
        }

        # Schedule the callback
        task = asyncio.create_task(_reminder_callback(rid))
        _active_tasks[rid] = task

        time_fmt = trigger_time.strftime("%I:%M %p")
        delta = trigger_time - datetime.now()
        mins = int(delta.total_seconds() / 60)
        return f"Reminder set (id={rid}): '{message}' at {time_fmt} ({mins} minutes from now)"

    @registry.tool(
        name="set_timer",
        description="Set a countdown timer. Parameters: minutes (number), label (optional description).",
    )
    async def set_timer(minutes: int, label: str = "Timer") -> str:
        global _next_id
        trigger_time = datetime.now() + timedelta(minutes=minutes)

        rid = _next_id
        _next_id += 1
        _reminders[rid] = {
            "id": rid,
            "message": f"{label} - {minutes} minute timer done!",
            "time_str": f"in {minutes} minutes",
            "trigger_time": trigger_time,
            "status": "pending",
            "created_at": datetime.now().isoformat(),
        }

        task = asyncio.create_task(_reminder_callback(rid))
        _active_tasks[rid] = task

        return f"Timer set: {minutes} minutes ({label}). Will notify at {trigger_time.strftime('%I:%M %p')}."

    @registry.tool(
        name="start_pomodoro",
        description="Start a pomodoro focus timer. Default 25 minutes work, 5 minutes break.",
    )
    async def start_pomodoro(work_minutes: int = 25, break_minutes: int = 5) -> str:
        global _next_id

        # Work timer
        work_time = datetime.now() + timedelta(minutes=work_minutes)
        wid = _next_id
        _next_id += 1
        _reminders[wid] = {
            "id": wid,
            "message": f"Pomodoro work session complete! Take a {break_minutes}-minute break.",
            "time_str": f"in {work_minutes} minutes",
            "trigger_time": work_time,
            "status": "pending",
            "created_at": datetime.now().isoformat(),
        }
        task = asyncio.create_task(_reminder_callback(wid))
        _active_tasks[wid] = task

        # Break timer
        break_time = datetime.now() + timedelta(minutes=work_minutes + break_minutes)
        bid = _next_id
        _next_id += 1
        _reminders[bid] = {
            "id": bid,
            "message": "Break is over! Ready for another pomodoro?",
            "time_str": f"in {work_minutes + break_minutes} minutes",
            "trigger_time": break_time,
            "status": "pending",
            "created_at": datetime.now().isoformat(),
        }
        task = asyncio.create_task(_reminder_callback(bid))
        _active_tasks[bid] = task

        return (
            f"Pomodoro started! {work_minutes} min work → {break_minutes} min break. "
            f"Work ends at {work_time.strftime('%I:%M %p')}, break ends at {break_time.strftime('%I:%M %p')}."
        )

    @registry.tool(
        name="list_reminders",
        description="List all pending reminders and timers.",
    )
    async def list_reminders() -> str:
        pending = [r for r in _reminders.values() if r["status"] == "pending"]
        if not pending:
            return "No pending reminders or timers."

        lines = []
        now = datetime.now()
        for r in sorted(pending, key=lambda x: x["trigger_time"]):
            delta = r["trigger_time"] - now
            mins = max(0, int(delta.total_seconds() / 60))
            lines.append(
                f"- (id={r['id']}) {r['message']} — in {mins} min ({r['trigger_time'].strftime('%I:%M %p')})"
            )
        return f"{len(pending)} reminder(s):\n" + "\n".join(lines)

    @registry.tool(
        name="cancel_reminder",
        description="Cancel a reminder or timer by its ID.",
    )
    async def cancel_reminder(id: int) -> str:
        if id in _reminders:
            _reminders[id]["status"] = "cancelled"
            task = _active_tasks.pop(id, None)
            if task:
                task.cancel()
            return f"Cancelled reminder {id}: {_reminders[id]['message']}"
        return f"Reminder {id} not found."
