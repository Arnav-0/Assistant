"""Scheduled jobs and task definitions."""

from __future__ import annotations

from datetime import date, datetime, timezone

import structlog

log = structlog.get_logger()


async def morning_briefing(agent, notification_queue) -> None:
    """Generate a real morning briefing with actual data from todos, expenses, memories."""
    log.info("job_running", job="morning_briefing")
    try:
        # Gather real data
        parts = []
        now = datetime.now()
        parts.append(f"Good morning! It's {now.strftime('%A, %B %d, %Y')}.")

        # Todos
        try:
            from src.assistant.tools.builtin.todos import _get_conn

            conn = _get_conn()
            today = date.today().isoformat()
            overdue = conn.execute(
                "SELECT COUNT(*) as c FROM todos WHERE due_date<? AND status='pending'", (today,)
            ).fetchone()["c"]
            due_today = conn.execute(
                "SELECT COUNT(*) as c FROM todos WHERE due_date=? AND status='pending'", (today,)
            ).fetchone()["c"]
            pending = conn.execute(
                "SELECT COUNT(*) as c FROM todos WHERE status='pending'"
            ).fetchone()["c"]
            conn.close()

            if overdue:
                parts.append(f"You have {overdue} overdue tasks and {due_today} due today.")
            elif due_today:
                parts.append(f"You have {due_today} tasks due today.")
            elif pending:
                parts.append(f"You have {pending} pending tasks, none due today.")
            else:
                parts.append("Your task list is clear.")
        except Exception:
            pass

        # Yesterday's spending
        try:
            from src.assistant.tools.builtin.expenses import _get_conn as get_expense_conn
            from datetime import timedelta

            conn = get_expense_conn()
            yesterday = (date.today() - timedelta(days=1)).isoformat()
            row = conn.execute(
                "SELECT SUM(amount) as total FROM expenses WHERE date=?", (yesterday,)
            ).fetchone()
            conn.close()
            if row["total"]:
                parts.append(f"Yesterday you spent {row['total']:.2f}.")
        except Exception:
            pass

        # Relevant memories
        try:
            memories = await agent.long_term.get_all(limit=3)
            if memories:
                recent = memories[0]
                parts.append(f"Reminder: {recent.content}")
        except Exception:
            pass

        briefing = " ".join(parts)

        await notification_queue.put(
            {
                "type": "briefing",
                "title": "Morning Briefing",
                "message": briefing,
                "priority": "normal",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        log.info("morning_briefing_done", length=len(briefing))
    except Exception as e:
        log.error("morning_briefing_failed", error=str(e))


async def memory_maintenance(agent) -> None:
    """Periodic memory cleanup: remove low-value duplicates."""
    log.info("job_running", job="memory_maintenance")
    try:
        memories = await agent.long_term.get_all(limit=100)
        if len(memories) < 20:
            return

        removed = 0
        seen_contents = []
        for mem in memories:
            is_dup = False
            for seen in seen_contents:
                overlap = len(set(mem.content.lower().split()) & set(seen.lower().split()))
                ratio = overlap / max(len(mem.content.split()), len(seen.split()), 1)
                if ratio > 0.8:
                    is_dup = True
                    break
            if is_dup and mem.importance < 0.7:
                await agent.long_term.delete(mem.id)
                removed += 1
            else:
                seen_contents.append(mem.content)

        log.info("memory_maintenance_done", total=len(memories), removed=removed)
    except Exception as e:
        log.error("memory_maintenance_failed", error=str(e))


async def health_check_job(notification_queue) -> None:
    """Periodic health check — notify if services are down."""
    import httpx

    log.info("job_running", job="health_check")
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get("http://localhost:8100/health")
            data = resp.json()
            if data.get("status") != "healthy":
                await notification_queue.put(
                    {
                        "type": "alert",
                        "title": "Health Alert",
                        "message": f"System status: {data.get('status')}",
                        "priority": "high",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                )
    except Exception as e:
        log.error("health_check_failed", error=str(e))
