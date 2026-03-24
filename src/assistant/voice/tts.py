"""Text-to-Speech using kokoro-onnx (local) with edge-tts fallback."""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import AsyncGenerator

import numpy as np
import structlog

from src.assistant.config import settings

log = structlog.get_logger()

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=\n)\s*")

KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)


def split_sentences(text: str) -> list[str]:
    """Split text into sentence-level chunks for streaming TTS."""
    sentences = _SENTENCE_SPLIT.split(text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _download_file(url: str, dest: Path) -> None:
    """Download a file if it doesn't exist."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading", url=url, dest=str(dest))
    import urllib.request

    urllib.request.urlretrieve(url, str(dest))
    log.info("download_complete", dest=str(dest))


class TTSService:
    """Text-to-speech with kokoro-onnx (local) and edge-tts (cloud fallback)."""

    def __init__(self, voice: str = "af_sarah", speed: float = 1.0) -> None:
        self.voice = voice
        self.speed = speed
        self._kokoro = None
        self._sample_rate = 24000
        self._models_dir = settings.data_dir / "models" / "kokoro"

    async def load(self) -> None:
        """Load the kokoro-onnx model (downloads on first use)."""
        try:
            from kokoro_onnx import Kokoro

            model_path = self._models_dir / "kokoro-v1.0.onnx"
            voices_path = self._models_dir / "voices-v1.0.bin"

            # Download if needed (first run only)
            await asyncio.to_thread(_download_file, KOKORO_MODEL_URL, model_path)
            await asyncio.to_thread(_download_file, KOKORO_VOICES_URL, voices_path)

            start = time.monotonic()
            self._kokoro = await asyncio.to_thread(Kokoro, str(model_path), str(voices_path))
            self._sample_rate = 24000
            elapsed = time.monotonic() - start
            log.info(
                "tts_loaded", engine="kokoro-onnx", voice=self.voice, load_time_s=round(elapsed, 1)
            )
        except Exception as e:
            log.warning("kokoro_load_failed_will_use_edge_tts", error=str(e))
            self._kokoro = None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    async def synthesize(self, text: str) -> np.ndarray:
        """Synthesize full text to audio array."""
        chunks = []
        async for chunk in self.stream(text):
            chunks.append(chunk)
        if not chunks:
            return np.array([], dtype=np.float32)
        return np.concatenate(chunks)

    async def stream(self, text: str) -> AsyncGenerator[np.ndarray, None]:
        """Stream TTS sentence-by-sentence for low latency."""
        sentences = split_sentences(text)
        if not sentences:
            return

        for sentence in sentences:
            if self._kokoro is not None:
                try:
                    audio = await self._synthesize_kokoro(sentence)
                    if audio is not None and len(audio) > 0:
                        yield audio
                        continue
                except Exception as e:
                    log.warning("kokoro_synth_failed", error=str(e), sentence=sentence[:40])

            # Fallback to edge-tts
            async for chunk in self._synthesize_edge(sentence):
                yield chunk

    async def _synthesize_kokoro(self, text: str) -> np.ndarray | None:
        """Synthesize with kokoro-onnx."""
        start = time.monotonic()
        samples, sr = await asyncio.to_thread(
            self._kokoro.create, text, voice=self.voice, speed=self.speed
        )
        elapsed = time.monotonic() - start
        self._sample_rate = sr
        log.debug(
            "tts_kokoro", text=text[:40], latency_ms=round(elapsed * 1000), samples=len(samples)
        )
        return samples

    async def _synthesize_edge(self, text: str) -> AsyncGenerator[np.ndarray, None]:
        """Synthesize with edge-tts (free Microsoft neural voices)."""
        try:
            import edge_tts

            communicate = edge_tts.Communicate(text, voice="en-US-GuyNeural", rate="+0%")
            audio_chunks = bytearray()

            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_chunks.extend(chunk["data"])

            if audio_chunks:
                # edge-tts returns MP3 by default, need to decode
                audio_np = await asyncio.to_thread(self._decode_mp3, bytes(audio_chunks))
                if audio_np is not None and len(audio_np) > 0:
                    yield audio_np

        except Exception as e:
            log.error("tts_edge_failed", error=str(e))

    def _decode_mp3(self, mp3_bytes: bytes) -> np.ndarray | None:
        """Decode MP3 bytes to numpy float32 array."""
        import subprocess
        import shutil

        # Use ffmpeg if available for MP3 decoding
        if shutil.which("ffmpeg"):
            try:
                proc = subprocess.run(
                    [
                        "ffmpeg",
                        "-i",
                        "pipe:0",
                        "-f",
                        "s16le",
                        "-ar",
                        "24000",
                        "-ac",
                        "1",
                        "-acodec",
                        "pcm_s16le",
                        "pipe:1",
                    ],
                    input=mp3_bytes,
                    capture_output=True,
                    timeout=10,
                )
                if proc.returncode == 0 and proc.stdout:
                    self._sample_rate = 24000
                    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
            except Exception:
                pass

        # Without ffmpeg, we can't easily decode MP3
        log.warning("mp3_decode_needs_ffmpeg", hint="Install ffmpeg: brew install ffmpeg")
        return None
