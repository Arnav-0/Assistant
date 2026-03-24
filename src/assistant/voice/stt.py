"""Speech-to-Text using faster-whisper (local) with Groq API fallback."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import structlog

from src.assistant.config import settings
from src.assistant.voice.audio_io import audio_to_wav_bytes

log = structlog.get_logger()


class STTService:
    """Speech-to-text with local faster-whisper and optional cloud fallback."""

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def load(self) -> None:
        """Load the faster-whisper model."""
        from faster_whisper import WhisperModel

        start = time.monotonic()
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        elapsed = time.monotonic() - start
        log.info(
            "stt_loaded", model=self.model_size, device=self.device, load_time_s=round(elapsed, 1)
        )

    async def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe audio to text.

        Tries Groq Whisper API first (if key available), falls back to local.
        """
        if settings.groq_api_key:
            try:
                return await self._transcribe_groq(audio, sample_rate)
            except Exception as e:
                log.warning("groq_stt_failed_using_local", error=str(e))

        return await self._transcribe_local(audio, sample_rate)

    async def _transcribe_local(self, audio: np.ndarray, sample_rate: int) -> str:
        """Transcribe using local faster-whisper model."""
        if self._model is None:
            await asyncio.to_thread(self.load)

        # Convert int16 to float32 normalized
        audio_float = audio.astype(np.float32).flatten() / 32768.0

        start = time.monotonic()
        segments, info = await asyncio.to_thread(
            self._model.transcribe,
            audio_float,
            beam_size=1,
            language="en",
            vad_filter=True,
        )
        # Collect all segment texts
        text = " ".join(seg.text.strip() for seg in segments)
        elapsed = time.monotonic() - start

        log.info("stt_local", text=text[:80], latency_ms=round(elapsed * 1000), lang=info.language)
        return text.strip()

    async def _transcribe_groq(self, audio: np.ndarray, sample_rate: int) -> str:
        """Transcribe using Groq's Whisper API (fast, free tier)."""
        import httpx

        wav_bytes = audio_to_wav_bytes(audio, sample_rate)

        start = time.monotonic()
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                data={"model": "whisper-large-v3", "language": "en"},
            )
            resp.raise_for_status()
            text = resp.json().get("text", "").strip()

        elapsed = time.monotonic() - start
        log.info("stt_groq", text=text[:80], latency_ms=round(elapsed * 1000))
        return text
