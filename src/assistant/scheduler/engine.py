"""Scheduler engine: manages recurring jobs via APScheduler."""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
import structlog

log = structlog.get_logger()


class TaskScheduler:
    """Manages scheduled/recurring tasks."""

    def __init__(self) -> None:
        self._scheduler = AsyncIOScheduler()
        self._notification_queue: asyncio.Queue = asyncio.Queue()
        self._agent = None

    def set_agent(self, agent) -> None:
        """Set the agent reference for jobs that need it."""
        self._agent = agent

    @property
    def notification_queue(self) -> asyncio.Queue:
        return self._notification_queue

    def start(self) -> None:
        """Start the scheduler."""
        self._scheduler.start()
        log.info("scheduler_started")

    def stop(self) -> None:
        """Stop the scheduler."""
        self._scheduler.shutdown(wait=False)
        log.info("scheduler_stopped")

    def add_cron_job(
        self,
        job_id: str,
        func: Callable,
        hour: int,
        minute: int = 0,
        kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Add a cron-style recurring job (runs daily at specified time)."""
        self._scheduler.add_job(
            func,
            trigger=CronTrigger(hour=hour, minute=minute),
            id=job_id,
            replace_existing=True,
            kwargs=kwargs or {},
        )
        log.info("job_added", job_id=job_id, schedule=f"{hour:02d}:{minute:02d} daily")

    def add_interval_job(
        self,
        job_id: str,
        func: Callable,
        minutes: int = 60,
        kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Add an interval-based recurring job."""
        self._scheduler.add_job(
            func,
            trigger=IntervalTrigger(minutes=minutes),
            id=job_id,
            replace_existing=True,
            kwargs=kwargs or {},
        )
        log.info("job_added", job_id=job_id, schedule=f"every {minutes}m")

    def remove_job(self, job_id: str) -> bool:
        """Remove a scheduled job."""
        try:
            self._scheduler.remove_job(job_id)
            log.info("job_removed", job_id=job_id)
            return True
        except Exception:
            return False

    def list_jobs(self) -> list[dict]:
        """List all scheduled jobs."""
        jobs = []
        for job in self._scheduler.get_jobs():
            next_run = job.next_run_time
            jobs.append(
                {
                    "id": job.id,
                    "name": job.name or job.id,
                    "next_run": next_run.isoformat() if next_run else None,
                    "trigger": str(job.trigger),
                }
            )
        return jobs

    async def run_job_now(self, job_id: str) -> bool:
        """Trigger a job to run immediately."""
        job = self._scheduler.get_job(job_id)
        if not job:
            return False
        # Run the job function directly
        if asyncio.iscoroutinefunction(job.func):
            await job.func(**(job.kwargs or {}))
        else:
            job.func(**(job.kwargs or {}))
        return True

    def setup_default_jobs(self) -> None:
        """Set up default recurring jobs."""
        from src.assistant.scheduler.jobs import (
            morning_briefing,
            memory_maintenance,
            health_check_job,
        )

        if self._agent:
            self.add_cron_job(
                "morning_briefing",
                morning_briefing,
                hour=7,
                minute=0,
                kwargs={"agent": self._agent, "notification_queue": self._notification_queue},
            )

            self.add_interval_job(
                "memory_maintenance",
                memory_maintenance,
                minutes=360,  # Every 6 hours
                kwargs={"agent": self._agent},
            )

        self.add_interval_job(
            "health_check",
            health_check_job,
            minutes=30,
            kwargs={"notification_queue": self._notification_queue},
        )
