"""Tests for new features: reminders, weather, notifications, fuzzy commands, client pooling."""

from __future__ import annotations

from datetime import datetime

import pytest

from src.assistant.tools.registry import ToolRegistry


class TestReminders:
    @pytest.mark.asyncio
    async def test_set_reminder(self):
        from src.assistant.tools.builtin.reminders import register

        reg = ToolRegistry()
        register(reg)

        result = await reg.execute(
            "set_reminder", {"message": "Call mom", "time_str": "in 5 minutes"}
        )
        assert "Call mom" in result
        assert "minutes" in result

    @pytest.mark.asyncio
    async def test_set_timer(self):
        from src.assistant.tools.builtin.reminders import register

        reg = ToolRegistry()
        register(reg)

        result = await reg.execute("set_timer", {"minutes": 25, "label": "Focus"})
        assert "25 minutes" in result
        assert "Focus" in result

    @pytest.mark.asyncio
    async def test_list_reminders(self):
        from src.assistant.tools.builtin.reminders import register, _reminders

        _reminders.clear()
        reg = ToolRegistry()
        register(reg)

        await reg.execute("set_reminder", {"message": "Test reminder", "time_str": "in 60 minutes"})
        result = await reg.execute("list_reminders", {})
        assert "Test reminder" in result
        assert "1 reminder" in result

    @pytest.mark.asyncio
    async def test_cancel_reminder(self):
        from src.assistant.tools.builtin.reminders import register, _reminders

        _reminders.clear()
        reg = ToolRegistry()
        register(reg)

        await reg.execute("set_reminder", {"message": "Cancel me", "time_str": "in 30 minutes"})
        # Find the ID
        rid = max(_reminders.keys())
        result = await reg.execute("cancel_reminder", {"id": rid})
        assert "Cancelled" in result

    @pytest.mark.asyncio
    async def test_pomodoro(self):
        from src.assistant.tools.builtin.reminders import register, _reminders

        _reminders.clear()
        reg = ToolRegistry()
        register(reg)

        result = await reg.execute("start_pomodoro", {"work_minutes": 25, "break_minutes": 5})
        assert "Pomodoro started" in result
        assert "25 min" in result

    @pytest.mark.asyncio
    async def test_bad_time_format(self):
        from src.assistant.tools.builtin.reminders import register

        reg = ToolRegistry()
        register(reg)

        result = await reg.execute(
            "set_reminder", {"message": "Test", "time_str": "next full moon"}
        )
        assert "Could not parse" in result


class TestTimeParser:
    def test_in_minutes(self):
        from src.assistant.tools.builtin.reminders import _parse_time

        result = _parse_time("in 5 minutes")
        assert result is not None
        assert (result - datetime.now()).total_seconds() > 250

    def test_in_hours(self):
        from src.assistant.tools.builtin.reminders import _parse_time

        result = _parse_time("in 2 hours")
        assert result is not None
        assert (result - datetime.now()).total_seconds() > 7000

    def test_at_time_pm(self):
        from src.assistant.tools.builtin.reminders import _parse_time

        result = _parse_time("at 5pm")
        assert result is not None
        assert result.hour == 17

    def test_at_time_with_minutes(self):
        from src.assistant.tools.builtin.reminders import _parse_time

        result = _parse_time("at 3:30 pm")
        assert result is not None
        assert result.hour == 15
        assert result.minute == 30

    def test_invalid(self):
        from src.assistant.tools.builtin.reminders import _parse_time

        assert _parse_time("whenever") is None
        assert _parse_time("") is None


class TestWeather:
    @pytest.mark.asyncio
    async def test_weather_tool_registered(self):
        from src.assistant.tools.builtin.weather import register

        reg = ToolRegistry()
        register(reg)
        names = [s["function"]["name"] for s in reg.get_schemas()]
        assert "get_weather" in names


class TestFuzzyQuickCommands:
    @pytest.mark.asyncio
    async def test_time_variations(self):
        from src.assistant.core.quick_commands import try_quick_command

        for query in [
            "what time is it",
            "whats the time",
            "What's the time?",
            "time",
            "what time is it right now",
            "current time",
        ]:
            result = await try_quick_command(query)
            assert result is not None, f"Failed: '{query}'"

    @pytest.mark.asyncio
    async def test_date_variations(self):
        from src.assistant.core.quick_commands import try_quick_command

        for query in [
            "whats todays date",
            "what day is it",
            "What's the date?",
            "what is todays date",
        ]:
            result = await try_quick_command(query)
            assert result is not None, f"Failed: '{query}'"

    @pytest.mark.asyncio
    async def test_greeting_variations(self):
        from src.assistant.core.quick_commands import try_quick_command

        for query in ["hi", "hello", "hey", "good morning", "Hello!", "hey there"]:
            result = await try_quick_command(query)
            assert result is not None, f"Failed: '{query}'"

    @pytest.mark.asyncio
    async def test_no_match_for_complex(self):
        from src.assistant.core.quick_commands import try_quick_command

        for query in [
            "explain quantum computing in detail please",
            "write a python script to parse CSV files",
            "what are the implications of quantum gravity",
        ]:
            result = await try_quick_command(query)
            assert result is None, f"Should not match: '{query}'"

    @pytest.mark.asyncio
    async def test_fake_music_commands_removed(self):
        from src.assistant.core.quick_commands import try_quick_command

        # These should NOT match (we removed fake music commands)
        result = await try_quick_command("skip song")
        assert result is None
        result = await try_quick_command("pause music")
        assert result is None


class TestClientPooling:
    def test_client_reuse(self):
        from src.assistant.core.llm import _get_client, _client_cache

        _client_cache.clear()
        client1, name1 = _get_client("ollama/llama3.1:8b")
        client2, name2 = _get_client("ollama/phi4-mini")

        # Same provider = same client
        assert client1 is client2
        assert name1 == "llama3.1:8b"
        assert name2 == "phi4-mini"

    def test_different_providers(self):
        from src.assistant.core.llm import _get_client, _client_cache

        _client_cache.clear()
        c1, _ = _get_client("ollama/test")
        c2, _ = _get_client("groq/test")

        # Different providers = different clients
        assert c1 is not c2


class TestToolRegistration:
    def test_all_new_tools_registered(self):
        from src.assistant.tools.builtin import register_all

        reg = ToolRegistry()
        register_all(reg)

        names = [s["function"]["name"] for s in reg.get_schemas()]

        # New tools
        assert "set_reminder" in names
        assert "set_timer" in names
        assert "start_pomodoro" in names
        assert "list_reminders" in names
        assert "cancel_reminder" in names
        assert "get_weather" in names

        # Total should be 30+
        assert len(names) >= 30, f"Expected 30+ tools, got {len(names)}"
