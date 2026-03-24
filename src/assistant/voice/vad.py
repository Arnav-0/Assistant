"""Voice Activity Detection using Silero VAD."""

from __future__ import annotations

import numpy as np
import structlog

log = structlog.get_logger()


class VoiceActivityDetector:
    """Silero VAD wrapper for detecting speech in audio chunks."""

    def __init__(
        self,
        threshold: float = 0.5,
        sample_rate: int = 16000,
        min_speech_ms: int = 250,
        min_silence_ms: int = 700,
    ) -> None:
        self.threshold = threshold
        self.sample_rate = sample_rate
        self.min_speech_ms = min_speech_ms
        self.min_silence_ms = min_silence_ms

        self._model = None
        self._speech_frames = 0
        self._silence_frames = 0
        self._is_speaking = False
        self._ms_per_frame = 0

    def load(self) -> None:
        """Load the Silero VAD model."""
        from silero_vad import load_silero_vad

        self._model = load_silero_vad(onnx=True)
        log.info("vad_loaded", backend="onnx")

    def process(self, audio_chunk: np.ndarray) -> dict:
        """Process an audio chunk and return VAD result.

        Args:
            audio_chunk: int16 numpy array of audio samples

        Returns:
            dict with keys:
            - "probability": float 0.0-1.0
            - "is_speech": bool
            - "event": "speech_start" | "speech_end" | None
        """
        import torch

        if self._model is None:
            self.load()

        # Convert int16 to float32 normalized [-1, 1]
        audio_float = audio_chunk.astype(np.float32).flatten() / 32768.0
        tensor = torch.from_numpy(audio_float)

        # Silero VAD expects 512 samples (32ms) at 16kHz
        prob = float(self._model(tensor, self.sample_rate))
        is_speech = prob >= self.threshold

        chunk_ms = len(audio_chunk) * 1000 // self.sample_rate
        event = None

        if is_speech:
            self._speech_frames += chunk_ms
            self._silence_frames = 0
            if not self._is_speaking and self._speech_frames >= self.min_speech_ms:
                self._is_speaking = True
                event = "speech_start"
                log.debug("vad_speech_start", prob=round(prob, 2))
        else:
            self._silence_frames += chunk_ms
            self._speech_frames = 0
            if self._is_speaking and self._silence_frames >= self.min_silence_ms:
                self._is_speaking = False
                event = "speech_end"
                log.debug("vad_speech_end", silence_ms=self._silence_frames)

        return {
            "probability": prob,
            "is_speech": is_speech,
            "is_speaking": self._is_speaking,
            "event": event,
        }

    def reset(self) -> None:
        """Reset VAD state."""
        self._speech_frames = 0
        self._silence_frames = 0
        self._is_speaking = False
        if self._model is not None:
            self._model.reset_states()
