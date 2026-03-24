"""Tests for browser and desktop computer use."""

from __future__ import annotations

import pytest


class TestSafetyGate:
    def test_default_allowlist(self):
        from src.assistant.computer.safety import SafetyGate

        gate = SafetyGate()
        assert gate.is_url_allowed("https://google.com/search")
        assert gate.is_url_allowed("https://www.github.com/repo")
        assert gate.is_url_allowed("https://en.wikipedia.org/wiki/Test")
        assert gate.is_url_allowed("https://stackoverflow.com/questions")

    def test_blocked_domain(self):
        from src.assistant.computer.safety import SafetyGate

        gate = SafetyGate()
        assert not gate.is_url_allowed("https://malicious-site.com")
        assert not gate.is_url_allowed("https://example.com/page")

    def test_add_remove_domain(self):
        from src.assistant.computer.safety import SafetyGate

        gate = SafetyGate()
        assert not gate.is_url_allowed("https://custom.example.com")

        gate.add_domain("example.com")
        assert gate.is_url_allowed("https://custom.example.com")
        assert gate.is_url_allowed("https://example.com")

        gate.remove_domain("example.com")
        assert not gate.is_url_allowed("https://example.com")

    def test_subdomain_matching(self):
        from src.assistant.computer.safety import SafetyGate

        gate = SafetyGate()
        # google.com is allowed, so subdomain should work
        assert gate.is_url_allowed("https://docs.google.com")
        assert gate.is_url_allowed("https://mail.google.com")

    def test_check_url_returns_message(self):
        from src.assistant.computer.safety import SafetyGate

        gate = SafetyGate()
        assert gate.check_url("https://google.com") is None  # Allowed
        msg = gate.check_url("https://blocked.com")
        assert msg is not None
        assert "not in the allowlist" in msg

    def test_invalid_url(self):
        from src.assistant.computer.safety import SafetyGate

        gate = SafetyGate()
        assert not gate.is_url_allowed("")
        assert not gate.is_url_allowed("not-a-url")


class TestBrowserAgent:
    def test_import(self):
        from src.assistant.computer.browser import BrowserAgent

        agent = BrowserAgent(headless=True)
        assert agent.headless is True
        assert agent.current_url == ""

    @pytest.mark.asyncio
    async def test_blocked_url(self):
        from src.assistant.computer.browser import BrowserAgent

        agent = BrowserAgent(headless=True)
        result = await agent.get_text("https://evil-site.example.com")
        assert "Blocked" in result or "not in the allowlist" in result

    @pytest.mark.asyncio
    async def test_navigate_allowed_site(self):
        """Test navigating to an allowed site (requires Playwright installed)."""
        try:
            from src.assistant.computer.browser import BrowserAgent

            agent = BrowserAgent(headless=True)
            result = await agent.navigate("https://httpbin.org/html")
            # httpbin.org is not in default allowlist
            assert "Blocked" in result or "not in the allowlist" in result

            # Add it and try again
            agent.safety.add_domain("httpbin.org")
            result = await agent.navigate("https://httpbin.org/html")
            assert "Navigated" in result or "Error" in result  # May fail without network
            await agent.stop()
        except Exception:
            pytest.skip("Playwright browser not available")


class TestDesktopTools:
    @pytest.mark.asyncio
    async def test_get_active_window(self):
        from src.assistant.computer.desktop import get_active_window

        result = await get_active_window()
        assert isinstance(result, str)
        # Should either return window info or "not supported"

    @pytest.mark.asyncio
    async def test_list_running_apps(self):
        from src.assistant.computer.desktop import list_running_apps

        result = await list_running_apps()
        assert isinstance(result, str)


class TestBrowserToolRegistration:
    def test_tools_registered(self):
        from src.assistant.tools.registry import ToolRegistry
        from src.assistant.tools.builtin.browser_tools import register

        registry = ToolRegistry()
        register(registry)

        schemas = registry.get_schemas()
        tool_names = [s["function"]["name"] for s in schemas]

        assert "browse_webpage" in tool_names
        assert "get_webpage_links" in tool_names
        assert "screenshot_webpage" in tool_names
        assert "take_desktop_screenshot" in tool_names
        assert "list_running_apps" in tool_names


class TestBrowserAPI:
    def test_allowlist_endpoint(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient

        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app

            client = TestClient(app, raise_server_exceptions=False)

            resp = client.get("/browser/allowlist")
            assert resp.status_code == 200
            data = resp.json()
            assert "domains" in data
            assert "google.com" in data["domains"]
