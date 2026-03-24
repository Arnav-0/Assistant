"""Tests for voice improvements: quick commands, formatter, streaming, tones."""

from __future__ import annotations


import numpy as np
import pytest


class TestQuickCommands:
    @pytest.mark.asyncio
    async def test_time_query(self):
        from src.assistant.core.quick_commands import try_quick_command

        result = await try_quick_command("What time is it?")
        assert result is not None
        assert ":" in result.response  # Should contain time like "3:45 PM"

    @pytest.mark.asyncio
    async def test_date_query(self):
        from src.assistant.core.quick_commands import try_quick_command

        result = await try_quick_command("What's today's date?")
        assert result is not None
        assert "2026" in result.response or "day" in result.response.lower()

    @pytest.mark.asyncio
    async def test_greeting(self):
        from src.assistant.core.quick_commands import try_quick_command

        result = await try_quick_command("Hello!")
        assert result is not None
        assert (
            "help" in result.response.lower()
            or "morning" in result.response.lower()
            or "evening" in result.response.lower()
        )

    @pytest.mark.asyncio
    async def test_no_match_falls_through(self):
        from src.assistant.core.quick_commands import try_quick_command

        result = await try_quick_command("Explain quantum computing in detail")
        assert result is None  # Should fall through to LLM

    @pytest.mark.asyncio
    async def test_time_variations(self):
        from src.assistant.core.quick_commands import try_quick_command

        for query in ["What's the time?", "time?", "What is the time?"]:
            result = await try_quick_command(query)
            assert result is not None, f"Failed to match: {query}"

    @pytest.mark.asyncio
    async def test_date_variations(self):
        from src.assistant.core.quick_commands import try_quick_command

        for query in ["What's the date?", "What day is it?", "What is today's date?"]:
            result = await try_quick_command(query)
            assert result is not None, f"Failed to match: {query}"

    @pytest.mark.asyncio
    async def test_quick_command_model_name(self):
        from src.assistant.core.quick_commands import try_quick_command

        result = await try_quick_command("Hello")
        assert result is not None
        assert result.tool_used == "" or isinstance(result.tool_used, str)


class TestVoiceFormatter:
    def test_strip_markdown_bold(self):
        from src.assistant.voice.formatter import format_for_speech

        assert format_for_speech("This is **bold** text") == "This is bold text"

    def test_strip_markdown_italic(self):
        from src.assistant.voice.formatter import format_for_speech

        assert format_for_speech("This is *italic* text") == "This is italic text"

    def test_strip_code_blocks(self):
        from src.assistant.voice.formatter import format_for_speech

        text = "Here is code:\n```python\nprint('hello')\n```\nEnd."
        result = format_for_speech(text)
        assert "```" not in result
        assert "code block omitted" in result

    def test_strip_inline_code(self):
        from src.assistant.voice.formatter import format_for_speech

        assert "Use the `print` function" not in format_for_speech("Use the `print` function")
        assert "print" in format_for_speech("Use the `print` function")

    def test_strip_urls(self):
        from src.assistant.voice.formatter import format_for_speech

        result = format_for_speech("Visit https://example.com for more info")
        assert "https://" not in result

    def test_convert_links(self):
        from src.assistant.voice.formatter import format_for_speech

        result = format_for_speech("See [Python docs](https://python.org) for details")
        assert "Python docs" in result
        assert "https://" not in result

    def test_expand_abbreviations(self):
        from src.assistant.voice.formatter import format_for_speech

        result = format_for_speech("e.g. this is an example")
        assert "for example" in result

    def test_expand_units(self):
        from src.assistant.voice.formatter import format_for_speech

        result = format_for_speech("The file is 500 MB and costs $10")
        assert "megabytes" in result
        assert "dollars" in result

    def test_strip_emoji(self):
        from src.assistant.voice.formatter import format_for_speech

        result = format_for_speech("Great job! 🎉🚀")
        assert "🎉" not in result
        assert "🚀" not in result

    def test_truncate_long_response(self):
        from src.assistant.voice.formatter import truncate_for_speech

        long_text = ". ".join([f"Sentence {i}" for i in range(20)]) + "."
        result = truncate_for_speech(long_text, max_sentences=3)
        assert "continue" in result.lower()
        assert "Sentence 0" in result
        assert "Sentence 19" not in result


class TestAudioTones:
    def test_tone_generation(self):
        from src.assistant.voice.pipeline import (
            TONE_LISTENING,
            TONE_PROCESSING,
            TONE_ERROR,
            TONE_DONE,
        )

        for name, tone in [
            ("listening", TONE_LISTENING),
            ("processing", TONE_PROCESSING),
            ("error", TONE_ERROR),
            ("done", TONE_DONE),
        ]:
            assert isinstance(tone, np.ndarray), f"{name} is not ndarray"
            assert tone.dtype == np.float32, f"{name} wrong dtype"
            assert len(tone) > 0, f"{name} is empty"
            assert np.max(np.abs(tone)) <= 1.0, f"{name} exceeds amplitude bounds"

    def test_tone_frequency(self):
        from src.assistant.voice.pipeline import _generate_tone

        tone = _generate_tone(440, 0.1, 24000)
        assert len(tone) == 2400  # 0.1s * 24000 samples/s
        assert tone.dtype == np.float32


class TestPipelineState:
    def test_states(self):
        from src.assistant.voice.pipeline import PipelineState

        assert PipelineState.IDLE.value == "idle"
        assert PipelineState.LISTENING.value == "listening"
        assert PipelineState.PROCESSING.value == "processing"
        assert PipelineState.SPEAKING.value == "speaking"
        assert PipelineState.STOPPED.value == "stopped"

    def test_persistent_conversation_id(self):
        from unittest.mock import AsyncMock
        from src.assistant.voice.pipeline import VoicePipeline

        agent = AsyncMock()
        pipeline = VoicePipeline(agent=agent)
        assert pipeline._conversation_id is None
        assert pipeline.status["conversation_id"] is None
