"""Scheduler and notification API endpoints."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from src.assistant.api.deps import get_agent
from src.assistant.core.agent import Agent

router = APIRouter()

# Singleton scheduler
_scheduler = None
_notifications: list[dict] = []
_collector_task = None


def _get_scheduler():
    global _scheduler
    if _scheduler is None:
        from src.assistant.scheduler.engine import TaskScheduler

        _scheduler = TaskScheduler()
    return _scheduler


class JobConfig(BaseModel):
    job_id: str
    type: str = "interval"  # "interval" or "cron"
    # For interval:
    minutes: int = 60
    # For cron:
    hour: int = 7
    minute: int = 0


class NotificationPayload(BaseModel):
    title: str
    message: str
    priority: str = "normal"  # "low", "normal", "high"


# ── Scheduler endpoints ──


@router.post("/scheduler/start")
async def start_scheduler(agent: Agent = Depends(get_agent)) -> dict:
    """Start the task scheduler with default jobs."""
    scheduler = _get_scheduler()
    scheduler.set_agent(agent)
    scheduler.setup_default_jobs()
    scheduler.start()

    # Start background notification collector (prevent duplicates)
    global _collector_task
    if _collector_task is None or _collector_task.done():
        _collector_task = asyncio.create_task(_collect_notifications(scheduler))

    return {"status": "started", "jobs": scheduler.list_jobs()}


@router.post("/scheduler/stop")
async def stop_scheduler() -> dict:
    """Stop the task scheduler."""
    global _collector_task
    if _collector_task and not _collector_task.done():
        _collector_task.cancel()
        _collector_task = None
    scheduler = _get_scheduler()
    scheduler.stop()
    return {"status": "stopped"}


@router.get("/scheduler/jobs")
async def list_jobs() -> dict:
    """List all scheduled jobs."""
    scheduler = _get_scheduler()
    return {"jobs": scheduler.list_jobs()}


@router.post("/scheduler/jobs/{job_id}/run")
async def run_job(job_id: str) -> dict:
    """Trigger a job to run immediately."""
    scheduler = _get_scheduler()
    success = await scheduler.run_job_now(job_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return {"status": "triggered", "job_id": job_id}


@router.delete("/scheduler/jobs/{job_id}")
async def remove_job(job_id: str) -> dict:
    """Remove a scheduled job."""
    scheduler = _get_scheduler()
    if scheduler.remove_job(job_id):
        return {"status": "removed", "job_id": job_id}
    raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")


# ── Notification endpoints ──


@router.get("/notifications")
async def get_notifications(limit: int = 20, priority: str | None = None) -> dict:
    """Get recent notifications."""
    filtered = _notifications
    if priority:
        filtered = [n for n in filtered if n.get("priority") == priority]
    return {"notifications": filtered[-limit:]}


@router.post("/notifications")
async def push_notification(payload: NotificationPayload) -> dict:
    """Push a custom notification."""
    notif = {
        "type": "custom",
        "title": payload.title,
        "message": payload.message,
        "priority": payload.priority,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "read": False,
    }
    _notifications.append(notif)
    return {"status": "pushed", "notification": notif}


@router.post("/notifications/clear")
async def clear_notifications() -> dict:
    """Clear all notifications."""
    count = len(_notifications)
    _notifications.clear()
    return {"status": "cleared", "count": count}


async def _collect_notifications(scheduler) -> None:
    """Background task to collect notifications from the scheduler queue."""
    while True:
        try:
            notif = await asyncio.wait_for(scheduler.notification_queue.get(), timeout=5.0)
            notif["read"] = False
            _notifications.append(notif)
            # Keep only last 100
            if len(_notifications) > 100:
                _notifications[:] = _notifications[-100:]
        except asyncio.TimeoutError:
            continue
        except Exception:
            await asyncio.sleep(1)
