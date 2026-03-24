"""Voice pipeline: coordinates VAD → STT → Agent → TTS with streaming."""

from __future__ import annotations

import asyncio
import enum
import math
from typing import Any

import numpy as np
import structlog

from src.assistant.core.agent import Agent
from src.assistant.voice.audio_io import MicrophoneStream, Speaker, SAMPLE_RATE
from src.assistant.voice.formatter import format_for_speech
from src.assistant.voice.vad import VoiceActivityDetector
from src.assistant.voice.stt import STTService
from src.assistant.voice.tts import TTSService, split_sentences

log = structlog.get_logger()


class PipelineState(enum.Enum):
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    STOPPED = "stopped"


# Simple feedback tones (generated programmatically — no audio files needed)
def _generate_tone(freq: float, duration: float, sample_rate: int = 24000) -> np.ndarray:
    """Generate a simple sine tone for audio feedback."""
    t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
    # Apply fade in/out to avoid clicks
    envelope = np.ones_like(t)
    fade_samples = int(sample_rate * 0.01)
    envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
    envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)
    return np.sin(2 * math.pi * freq * t) * 0.3 * envelope


TONE_LISTENING = _generate_tone(880, 0.15)  # High beep — "I'm listening"
TONE_PROCESSING = _generate_tone(440, 0.1)  # Mid beep — "Processing"
TONE_ERROR = _generate_tone(220, 0.3)  # Low beep — "Error"
TONE_DONE = np.concatenate(
    [_generate_tone(660, 0.08), np.zeros(400, dtype=np.float32), _generate_tone(880, 0.08)]
)


class VoicePipeline:
    """Full voice pipeline with streaming TTS and audio feedback.

    Key improvement: TTS starts speaking the first sentence while LLM
    is still generating subsequent sentences, cutting perceived latency.
    """

    def __init__(
        self,
        agent: Agent,
        mode: str = "push_to_talk",
        stt_model: str = "base.en",
        tts_voice: str = "af_sarah",
    ) -> None:
        self.agent = agent
        self.mode = mode
        self.state = PipelineState.STOPPED

        self.mic = MicrophoneStream(sample_rate=SAMPLE_RATE)
        self.speaker = Speaker()
        self.vad = VoiceActivityDetector(threshold=0.5, sample_rate=SAMPLE_RATE)
        self.stt = STTService(model_size=stt_model)
        self.tts = TTSService(voice=tts_voice)

        self._audio_buffer: list[np.ndarray] = []
        self._conversation_id: str | None = None  # Persistent across turns
        self._task: asyncio.Task | None = None
        self._listeners: list[Any] = []
        self._background_tasks: set = set()

    async def start(self) -> None:
        log.info("voice_pipeline_starting", mode=self.mode)
        await self.tts.load()
        self.mic.start()
        self.state = PipelineState.IDLE

        if self.mode == "continuous":
            self._task = asyncio.create_task(self._continuous_loop())

        log.info("voice_pipeline_started")

    async def stop(self) -> None:
        self.state = PipelineState.STOPPED
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self.mic.stop()
        self.speaker.stop()
        log.info("voice_pipeline_stopped")

    def on_state_change(self, callback) -> None:
        self._listeners.append(callback)

    def _set_state(self, new_state: PipelineState) -> None:
        old = self.state
        self.state = new_state
        for cb in self._listeners:
            try:
                cb(old, new_state)
            except Exception:
                pass

    async def _play_tone(self, tone: np.ndarray) -> None:
        """Play a feedback tone without blocking."""
        try:
            await self.speaker.play(tone, 24000)
        except Exception:
            pass  # Don't crash on tone failure

    # ── Push-to-talk ──

    async def push_to_talk(self) -> str:
        """Record → transcribe → stream response with overlapping TTS."""
        if self.state == PipelineState.STOPPED:
            raise RuntimeError("Pipeline not started")

        # 1. Play listening tone and start recording
        self._set_state(PipelineState.LISTENING)
        self._audio_buffer = []
        self.vad.reset()

        await self._play_tone(TONE_LISTENING)
        log.info("listening_start")

        speech_started = False
        total_ms = 0
        max_ms = 30_000

        while total_ms < max_ms:
            chunk = await self.mic.read()
            self._audio_buffer.append(chunk)
            total_ms += len(chunk) * 1000 // SAMPLE_RATE

            result = self.vad.process(chunk)

            if result["event"] == "speech_start":
                speech_started = True
            if result["event"] == "speech_end" and speech_started:
                break

        if not self._audio_buffer:
            self._set_state(PipelineState.IDLE)
            return ""

        audio = np.concatenate(self._audio_buffer)
        log.info("listening_end", duration_ms=total_ms)

        # 2. Transcribe
        self._set_state(PipelineState.PROCESSING)
        await self._play_tone(TONE_PROCESSING)
        transcript = await self.stt.transcribe(audio, SAMPLE_RATE)

        if not transcript.strip():
            log.info("empty_transcript")
            self._set_state(PipelineState.IDLE)
            return ""

        log.info("transcript", text=transcript)

        # 3. Stream LLM response with overlapping TTS
        self._set_state(PipelineState.SPEAKING)
        full_response = await self._stream_and_speak(transcript)

        self._set_state(PipelineState.IDLE)
        return full_response

    async def _stream_and_speak(self, user_message: str) -> str:
        """Stream LLM response and speak sentences as they complete.

        This is the key improvement: TTS starts on the first complete sentence
        while the LLM is still generating the rest.
        """
        full_response = ""
        sentence_buffer = ""

        async for chunk in self.agent.chat(user_message, self._conversation_id):
            if chunk["type"] == "text":
                full_response += chunk["content"]
                sentence_buffer += chunk["content"]

                # Check if we have a complete sentence to speak
                sentences = split_sentences(sentence_buffer)
                if len(sentences) >= 2:
                    # Speak all complete sentences, keep the last (possibly incomplete) one
                    to_speak = " ".join(sentences[:-1])
                    sentence_buffer = sentences[-1]

                    spoken_text = format_for_speech(to_speak)
                    if spoken_text:
                        async for audio in self.tts.stream(spoken_text):
                            if self.state != PipelineState.SPEAKING:
                                return full_response  # Barge-in
                            await self.speaker.play(audio, self.tts.sample_rate)

            elif chunk["type"] == "done":
                self._conversation_id = chunk.get("conversation_id", self._conversation_id)

        # Speak any remaining text in the buffer
        if sentence_buffer.strip():
            spoken_text = format_for_speech(sentence_buffer.strip())
            if spoken_text:
                async for audio in self.tts.stream(spoken_text):
                    if self.state != PipelineState.SPEAKING:
                        break
                    await self.speaker.play(audio, self.tts.sample_rate)

        return full_response

    # ── Continuous mode ──

    async def _continuous_loop(self) -> None:
        self.vad.reset()

        while self.state != PipelineState.STOPPED:
            try:
                chunk = await self.mic.read()
                result = self.vad.process(chunk)

                if self.state == PipelineState.IDLE:
                    if result["event"] == "speech_start":
                        self._audio_buffer = list(self._audio_buffer[-10:])
                        self._audio_buffer.append(chunk)
                        self._set_state(PipelineState.LISTENING)
                        await self._play_tone(TONE_LISTENING)
                    else:
                        self._audio_buffer.append(chunk)
                        if len(self._audio_buffer) > 20:
                            self._audio_buffer = self._audio_buffer[-20:]

                elif self.state == PipelineState.LISTENING:
                    self._audio_buffer.append(chunk)
                    if result["event"] == "speech_end":
                        audio = np.concatenate(self._audio_buffer)
                        self._audio_buffer = []
                        task = asyncio.create_task(self._process_and_speak(audio))
                        self._background_tasks.add(task)
                        task.add_done_callback(self._background_tasks.discard)

                elif self.state == PipelineState.SPEAKING:
                    if result["event"] == "speech_start":
                        log.info("barge_in_detected")
                        self.speaker.stop()
                        self._audio_buffer = [chunk]
                        self._set_state(PipelineState.LISTENING)

            except asyncio.CancelledError:
                break
            except Exception as e:
                log.error("voice_loop_error", error=str(e))
                await asyncio.sleep(0.1)

    async def _process_and_speak(self, audio: np.ndarray) -> None:
        self._set_state(PipelineState.PROCESSING)
        await self._play_tone(TONE_PROCESSING)

        transcript = await self.stt.transcribe(audio, SAMPLE_RATE)
        if not transcript.strip():
            self._set_state(PipelineState.IDLE)
            return

        log.info("transcript", text=transcript)

        self._set_state(PipelineState.SPEAKING)
        await self._stream_and_speak(transcript)
        self._set_state(PipelineState.IDLE)

    @property
    def status(self) -> dict:
        return {
            "state": self.state.value,
            "mode": self.mode,
            "conversation_id": self._conversation_id,
        }
