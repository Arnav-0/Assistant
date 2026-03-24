"""Quick command matcher: instant responses without LLM using fuzzy keyword matching.

Handles messy STT output (no punctuation, capitalization, filler words).
"""

from __future__ import annotations

from datetime import date, datetime

import structlog

log = structlog.get_logger()


class QuickCommandResult:
    def __init__(self, response: str, tool_used: str = "") -> None:
        self.response = response
        self.tool_used = tool_used


def _normalize(text: str) -> str:
    """Normalize text for matching: lowercase, strip punctuation, collapse spaces."""
    result = text.lower().strip()
    for ch in "?!.,;:'\"":
        result = result.replace(ch, "")
    # Collapse whitespace
    return " ".join(result.split())


def _contains_any(text: str, keywords: list[str]) -> bool:
    """Check if text contains any of the keywords."""
    return any(kw in text for kw in keywords)


def _contains_all(text: str, keywords: list[str]) -> bool:
    """Check if text contains all of the keywords."""
    return all(kw in text for kw in keywords)


# ── Handlers ──


async def _handle_time(text: str) -> QuickCommandResult | None:
    """Match: what time, tell me the time, current time, time please"""
    triggers = ["what time", "the time", "current time", "time is it", "time right now"]
    if _contains_any(text, triggers) or text in ("time", "time please"):
        now = datetime.now()
        return QuickCommandResult(
            response=now.strftime("It's %I:%M %p."),
            tool_used="get_current_datetime",
        )
    return None


async def _handle_date(text: str) -> QuickCommandResult | None:
    """Match: what date, today's date, what day, today"""
    triggers = ["what date", "todays date", "the date", "what day", "day is it", "day of the week"]
    if _contains_any(text, triggers):
        now = datetime.now()
        return QuickCommandResult(
            response=now.strftime("Today is %A, %B %d, %Y."),
            tool_used="get_current_datetime",
        )
    return None


async def _handle_greeting(text: str) -> QuickCommandResult | None:
    """Match: hi, hello, hey, good morning/afternoon/evening"""
    greetings = ["hello", "hi there", "hey there", "good morning", "good afternoon", "good evening"]
    if text in ("hi", "hello", "hey") or _contains_any(text, greetings):
        hour = datetime.now().hour
        if hour < 12:
            greeting = "Good morning"
        elif hour < 17:
            greeting = "Good afternoon"
        else:
            greeting = "Good evening"
        return QuickCommandResult(response=f"{greeting}! How can I help you?")
    return None


async def _handle_todo_summary(text: str) -> QuickCommandResult | None:
    """Match: my tasks, todo list, what do i have to do, task summary"""
    triggers = [
        "todo list",
        "task list",
        "my tasks",
        "my todos",
        "what do i have to do",
        "pending tasks",
        "task summary",
        "todo summary",
        "whats on my list",
    ]
    if _contains_any(text, triggers):
        try:
            from src.assistant.tools.builtin.todos import _get_conn

            conn = _get_conn()
            today = date.today().isoformat()
            pending = conn.execute(
                "SELECT COUNT(*) as c FROM todos WHERE status='pending'"
            ).fetchone()["c"]
            overdue = conn.execute(
                "SELECT COUNT(*) as c FROM todos WHERE due_date<? AND status='pending'", (today,)
            ).fetchone()["c"]
            due_today = conn.execute(
                "SELECT COUNT(*) as c FROM todos WHERE due_date=? AND status='pending'", (today,)
            ).fetchone()["c"]
            conn.close()

            parts = []
            if overdue:
                parts.append(f"{overdue} overdue")
            if due_today:
                parts.append(f"{due_today} due today")
            parts.append(f"{pending} total pending")

            return QuickCommandResult(
                response=f"You have {', '.join(parts)}.",
                tool_used="list_todos",
            )
        except Exception:
            return None
    return None


async def _handle_spending(text: str) -> QuickCommandResult | None:
    """Match: how much did i spend, spending today, todays expenses"""
    triggers = [
        "spend today",
        "spent today",
        "spending today",
        "todays expenses",
        "how much did i spend",
        "how much have i spent",
        "todays spending",
    ]
    if _contains_any(text, triggers):
        try:
            from src.assistant.tools.builtin.expenses import _get_conn
            from datetime import date as dm

            conn = _get_conn()
            today = dm.today().isoformat()
            row = conn.execute(
                "SELECT SUM(amount) as total FROM expenses WHERE date=?", (today,)
            ).fetchone()
            conn.close()
            total = row["total"] if row["total"] else 0
            return QuickCommandResult(
                response=f"You've spent {total:.2f} today.",
                tool_used="expense_daily_summary",
            )
        except Exception:
            return None
    return None


async def _handle_reminders(text: str) -> QuickCommandResult | None:
    """Match: my reminders, pending reminders, list reminders"""
    triggers = [
        "my reminders",
        "pending reminders",
        "list reminders",
        "what reminders",
        "any reminders",
        "active timers",
    ]
    if _contains_any(text, triggers):
        try:
            from src.assistant.tools.builtin.reminders import _reminders

            pending = [r for r in _reminders.values() if r["status"] == "pending"]
            if not pending:
                return QuickCommandResult(response="No pending reminders or timers.")

            now = datetime.now()
            lines = []
            for r in sorted(pending, key=lambda x: x["trigger_time"]):
                mins = max(0, int((r["trigger_time"] - now).total_seconds() / 60))
                lines.append(f"{r['message']} in {mins} minutes")
            return QuickCommandResult(
                response=f"You have {len(pending)} reminder(s): " + "; ".join(lines),
                tool_used="list_reminders",
            )
        except Exception:
            return None
    return None


# ── Main Matcher ──

_HANDLERS = [
    _handle_time,
    _handle_date,
    _handle_greeting,
    _handle_todo_summary,
    _handle_spending,
    _handle_reminders,
]


async def try_quick_command(message: str) -> QuickCommandResult | None:
    """Try to match a message against quick command patterns.

    Uses fuzzy keyword matching instead of rigid regex.
    Returns QuickCommandResult if matched, None to fall through to LLM.
    """
    normalized = _normalize(message)

    # Skip if message is too long (complex queries should go to LLM)
    if len(normalized.split()) > 12:
        return None

    for handler in _HANDLERS:
        try:
            result = await handler(normalized)
            if result is not None:
                log.info(
                    "quick_command_matched", handler=handler.__name__, response=result.response[:60]
                )
                return result
        except Exception as e:
            log.warning("quick_command_error", handler=handler.__name__, error=str(e))

    return None
