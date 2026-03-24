"""Tests for the FastAPI API routes."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient


class TestHealthEndpoint:
    def test_health_returns_200(self):
        """Health endpoint should always return 200."""
        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert "status" in data
            assert "services" in data
            assert "assistant_name" in data


class TestChatEndpoint:
    def test_empty_message_rejected(self):
        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/chat", json={"message": ""})
            assert response.status_code == 422

    def test_missing_message_rejected(self):
        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/chat", json={})
            assert response.status_code == 422


class TestMemoryEndpoints:
    def test_memory_search_requires_query(self):
        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.get("/memory/search")
            assert response.status_code == 422  # Missing required query param
