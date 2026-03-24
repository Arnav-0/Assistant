"""Tests for Phase 5: scheduler, notifications, stats, web UI."""

from __future__ import annotations

from unittest.mock import patch
import pytest


class TestScheduler:
    def test_scheduler_init(self):
        from src.assistant.scheduler.engine import TaskScheduler

        sched = TaskScheduler()
        assert sched.list_jobs() == []

    @pytest.mark.asyncio
    async def test_add_interval_job(self):
        from src.assistant.scheduler.engine import TaskScheduler

        sched = TaskScheduler()
        sched.start()
        sched.add_interval_job("test_job", lambda: None, minutes=60)
        jobs = sched.list_jobs()
        assert len(jobs) == 1
        assert jobs[0]["id"] == "test_job"
        sched.stop()

    @pytest.mark.asyncio
    async def test_remove_job(self):
        from src.assistant.scheduler.engine import TaskScheduler

        sched = TaskScheduler()
        sched.start()
        sched.add_interval_job("to_remove", lambda: None, minutes=60)
        assert len(sched.list_jobs()) == 1
        assert sched.remove_job("to_remove")
        assert len(sched.list_jobs()) == 0
        assert not sched.remove_job("nonexistent")
        sched.stop()

    @pytest.mark.asyncio
    async def test_add_cron_job(self):
        from src.assistant.scheduler.engine import TaskScheduler

        sched = TaskScheduler()
        sched.start()
        sched.add_cron_job("daily_task", lambda: None, hour=8, minute=30)
        jobs = sched.list_jobs()
        assert len(jobs) == 1
        assert "cron" in jobs[0]["trigger"]
        sched.stop()


class TestSchedulerAPI:
    def test_list_jobs_empty(self):
        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app
            from fastapi.testclient import TestClient

            client = TestClient(app, raise_server_exceptions=False)
            resp = client.get("/scheduler/jobs")
            assert resp.status_code == 200

    def test_notifications_empty(self):
        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app
            from fastapi.testclient import TestClient

            client = TestClient(app, raise_server_exceptions=False)
            resp = client.get("/notifications")
            assert resp.status_code == 200

    def test_push_notification(self):
        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app
            from fastapi.testclient import TestClient

            client = TestClient(app, raise_server_exceptions=False)

            resp = client.post(
                "/notifications", json={"title": "Test", "message": "Hello", "priority": "high"}
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["notification"]["title"] == "Test"
            assert data["notification"]["priority"] == "high"


class TestStats:
    def test_stats_endpoint(self):
        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app
            from fastapi.testclient import TestClient

            client = TestClient(app, raise_server_exceptions=False)

            resp = client.get("/stats")
            assert resp.status_code == 200
            data = resp.json()
            assert "uptime" in data
            assert "tools" in data
            assert "memory" in data
            assert "llm_tiers" in data


class TestWebUI:
    def test_ui_served(self):
        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app
            from fastapi.testclient import TestClient

            client = TestClient(app, raise_server_exceptions=False)

            resp = client.get("/ui/")
            assert resp.status_code == 200
            assert "Jarvis" in resp.text
            assert "text/html" in resp.headers.get("content-type", "")
