"""Tests for voice pipeline components."""

from __future__ import annotations

import wave
from io import BytesIO

import numpy as np
import pytest


class TestAudioIO:
    def test_audio_to_wav_bytes(self):
        from src.assistant.voice.audio_io import audio_to_wav_bytes

        # 1 second of 440Hz sine wave
        t = np.linspace(0, 1.0, 16000, dtype=np.float32)
        audio = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16)

        wav_bytes = audio_to_wav_bytes(audio, 16000)
        assert len(wav_bytes) > 0

        # Verify valid WAV
        buf = BytesIO(wav_bytes)
        with wave.open(buf, "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 16000
            assert wf.getsampwidth() == 2
            assert wf.getnframes() == 16000

    def test_audio_to_wav_bytes_empty(self):
        from src.assistant.voice.audio_io import audio_to_wav_bytes

        audio = np.array([], dtype=np.int16)
        wav_bytes = audio_to_wav_bytes(audio, 16000)
        assert len(wav_bytes) > 0  # WAV header still present

    def test_speaker_init(self):
        from src.assistant.voice.audio_io import Speaker

        speaker = Speaker(sample_rate=24000)
        assert speaker.sample_rate == 24000
        assert not speaker.is_playing

    def test_has_input_device_returns_bool(self):
        from src.assistant.voice.audio_io import has_input_device

        result = has_input_device()
        assert isinstance(result, bool)


class TestVAD:
    def test_load(self):
        from src.assistant.voice.vad import VoiceActivityDetector

        vad = VoiceActivityDetector()
        vad.load()
        assert vad._model is not None

    def test_silence_not_speech(self):
        from src.assistant.voice.vad import VoiceActivityDetector

        vad = VoiceActivityDetector(threshold=0.5, min_speech_ms=100)
        vad.load()

        silence = np.zeros(512, dtype=np.int16)
        for _ in range(20):
            result = vad.process(silence)

        assert not result["is_speaking"]
        assert result["probability"] < 0.5

    def test_reset(self):
        from src.assistant.voice.vad import VoiceActivityDetector

        vad = VoiceActivityDetector()
        vad.load()

        # Process some audio then reset
        noise = np.random.randint(-1000, 1000, 512, dtype=np.int16)
        vad.process(noise)
        vad.reset()

        assert not vad._is_speaking
        assert vad._speech_frames == 0
        assert vad._silence_frames == 0

    def test_process_returns_expected_keys(self):
        from src.assistant.voice.vad import VoiceActivityDetector

        vad = VoiceActivityDetector()
        vad.load()

        chunk = np.zeros(512, dtype=np.int16)
        result = vad.process(chunk)

        assert "probability" in result
        assert "is_speech" in result
        assert "is_speaking" in result
        assert "event" in result
        assert isinstance(result["probability"], float)
        assert isinstance(result["is_speech"], bool)


class TestSTT:
    def test_init(self):
        from src.assistant.voice.stt import STTService

        stt = STTService(model_size="tiny.en", device="cpu", compute_type="int8")
        assert stt.model_size == "tiny.en"
        assert stt._model is None  # Lazy loading

    @pytest.mark.asyncio
    async def test_transcribe_silence(self):
        from src.assistant.voice.stt import STTService

        stt = STTService(model_size="tiny.en", device="cpu", compute_type="int8")
        silence = np.zeros(32000, dtype=np.int16)  # 2 seconds
        text = await stt._transcribe_local(silence, 16000)
        assert isinstance(text, str)
        # Silence should produce empty or near-empty transcription
        assert len(text) < 50


class TestTTS:
    def test_split_sentences(self):
        from src.assistant.voice.tts import split_sentences

        assert split_sentences("Hello. World.") == ["Hello.", "World."]
        assert split_sentences("One! Two? Three.") == ["One!", "Two?", "Three."]
        assert split_sentences("") == []
        assert split_sentences("No period") == ["No period"]
        assert split_sentences("  spaces  ") == ["spaces"]

    def test_init(self):
        from src.assistant.voice.tts import TTSService

        tts = TTSService(voice="af_sarah", speed=1.0)
        assert tts.voice == "af_sarah"
        assert tts._kokoro is None  # Lazy loading

    @pytest.mark.asyncio
    async def test_kokoro_synthesis(self):
        from src.assistant.voice.tts import TTSService

        tts = TTSService(voice="af_sarah", speed=1.0)
        await tts.load()

        if tts._kokoro is None:
            pytest.skip("Kokoro model not available")

        audio = await tts.synthesize("Hello world.")
        assert len(audio) > 0
        assert audio.dtype == np.float32
        assert tts.sample_rate == 24000

    @pytest.mark.asyncio
    async def test_kokoro_streaming(self):
        from src.assistant.voice.tts import TTSService

        tts = TTSService(voice="af_sarah", speed=1.0)
        await tts.load()

        if tts._kokoro is None:
            pytest.skip("Kokoro model not available")

        chunks = []
        async for chunk in tts.stream("First sentence. Second sentence."):
            chunks.append(chunk)

        assert len(chunks) == 2
        for chunk in chunks:
            assert len(chunk) > 0
            assert chunk.dtype == np.float32

    @pytest.mark.asyncio
    async def test_empty_input(self):
        from src.assistant.voice.tts import TTSService

        tts = TTSService(voice="af_sarah")
        await tts.load()

        audio = await tts.synthesize("")
        assert len(audio) == 0


class TestPipeline:
    def test_pipeline_state_enum(self):
        from src.assistant.voice.pipeline import PipelineState

        assert PipelineState.IDLE.value == "idle"
        assert PipelineState.LISTENING.value == "listening"
        assert PipelineState.STOPPED.value == "stopped"

    def test_pipeline_status(self):
        """Test pipeline status dict without starting (no mic needed)."""
        from unittest.mock import AsyncMock
        from src.assistant.voice.pipeline import VoicePipeline, PipelineState

        agent = AsyncMock()
        pipeline = VoicePipeline(agent=agent, mode="push_to_talk")
        assert pipeline.state == PipelineState.STOPPED
        assert pipeline.status["state"] == "stopped"
        assert pipeline.status["mode"] == "push_to_talk"


class TestVoiceAPI:
    def test_voice_status_endpoint(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient

        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app

            client = TestClient(app, raise_server_exceptions=False)

            resp = client.get("/voice/status")
            assert resp.status_code == 200
            data = resp.json()
            assert data["state"] == "stopped"

    def test_voice_listen_without_start(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient

        with patch("src.assistant.db.sqlite.init_db"):
            from src.assistant.main import app

            client = TestClient(app, raise_server_exceptions=False)

            resp = client.post("/voice/listen")
            assert resp.status_code == 400
            assert "not started" in resp.json()["detail"].lower()
