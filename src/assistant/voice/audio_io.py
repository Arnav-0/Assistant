"""Audio I/O: microphone capture and speaker playback via sounddevice."""

from __future__ import annotations

import asyncio
import wave
from io import BytesIO

import numpy as np
import sounddevice as sd
import structlog

log = structlog.get_logger()

SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = "int16"
BLOCK_SIZE = 512  # ~32ms at 16kHz


def has_input_device() -> bool:
    """Check if an audio input device is available."""
    try:
        devices = sd.query_devices()
        if isinstance(devices, dict):
            return devices.get("max_input_channels", 0) > 0
        for d in devices:
            if d.get("max_input_channels", 0) > 0:
                return True
        return False
    except Exception:
        return False


class MicrophoneStream:
    """Async microphone input stream."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, block_size: int = BLOCK_SIZE) -> None:
        self.sample_rate = sample_rate
        self.block_size = block_size
        self._queue: asyncio.Queue[np.ndarray] = asyncio.Queue()
        self._stream: sd.InputStream | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def start(self) -> None:
        if not has_input_device():
            raise RuntimeError(
                "No audio input device found. Voice mode requires a microphone. "
                "Check your audio settings or connect a microphone."
            )
        self._loop = asyncio.get_running_loop()
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=CHANNELS,
            dtype=DTYPE,
            blocksize=self.block_size,
            callback=self._audio_callback,
        )
        self._stream.start()
        log.info("microphone_started", sample_rate=self.sample_rate)

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        log.info("microphone_stopped")

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            log.warning("audio_input_status", status=str(status))
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._queue.put_nowait, indata.copy())

    async def read(self) -> np.ndarray:
        """Read the next audio chunk. Blocks until data is available."""
        return await self._queue.get()

    async def read_seconds(self, seconds: float) -> np.ndarray:
        """Accumulate audio for a given duration."""
        chunks = []
        target_samples = int(seconds * self.sample_rate)
        collected = 0
        while collected < target_samples:
            chunk = await self.read()
            chunks.append(chunk)
            collected += len(chunk)
        return np.concatenate(chunks, axis=0)[:target_samples]


class Speaker:
    """Audio output to speaker."""

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self._playing = False

    async def play(self, audio: np.ndarray, sample_rate: int | None = None) -> None:
        """Play audio array through speakers."""
        sr = sample_rate or self.sample_rate
        self._playing = True
        try:
            await asyncio.to_thread(sd.play, audio, sr)
            await asyncio.to_thread(sd.wait)
        finally:
            self._playing = False

    def stop(self) -> None:
        """Stop any current playback immediately."""
        sd.stop()
        self._playing = False

    @property
    def is_playing(self) -> bool:
        return self._playing


def audio_to_wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Convert numpy audio array to WAV bytes for API calls."""
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())
    return buf.getvalue()
