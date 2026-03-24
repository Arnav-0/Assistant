from __future__ import annotations


import pytest


@pytest.fixture(autouse=True)
def temp_env(monkeypatch, tmp_path):
    """Set up a clean test environment."""
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("ASSISTANT_NAME", "TestJarvis")
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
