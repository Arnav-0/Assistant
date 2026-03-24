"""Voice pipeline API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from src.assistant.api.deps import get_agent
from src.assistant.core.agent import Agent

router = APIRouter(prefix="/voice")

# Singleton pipeline reference
_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        raise HTTPException(
            status_code=400, detail="Voice pipeline not started. POST /voice/start first."
        )
    return _pipeline


class VoiceStartRequest(BaseModel):
    mode: str = "push_to_talk"  # "push_to_talk" or "continuous"
    stt_model: str = "base.en"
    tts_voice: str = "af_heart"


@router.post("/start")
async def start_voice(
    request: VoiceStartRequest,
    agent: Agent = Depends(get_agent),
) -> dict:
    """Start the voice pipeline."""
    global _pipeline
    try:
        from src.assistant.voice.pipeline import VoicePipeline
    except ImportError:
        raise HTTPException(
            status_code=400,
            detail="Voice dependencies not installed. Install with: uv sync --extra voice",
        )

    if _pipeline is not None:
        await _pipeline.stop()

    _pipeline = VoicePipeline(
        agent=agent,
        mode=request.mode,
        stt_model=request.stt_model,
        tts_voice=request.tts_voice,
    )
    try:
        await _pipeline.start()
    except RuntimeError as e:
        _pipeline = None
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "started", **_pipeline.status}


@router.post("/stop")
async def stop_voice() -> dict:
    """Stop the voice pipeline."""
    global _pipeline
    if _pipeline is None:
        return {"status": "already_stopped"}
    await _pipeline.stop()
    _pipeline = None
    return {"status": "stopped"}


@router.get("/status")
async def voice_status() -> dict:
    """Get voice pipeline status."""
    if _pipeline is None:
        return {"state": "stopped", "mode": None, "conversation_id": None}
    return _pipeline.status


@router.post("/listen")
async def push_to_talk() -> dict:
    """Trigger one push-to-talk cycle: listen → transcribe → respond → speak."""
    pipeline = _get_pipeline()
    if pipeline.mode != "push_to_talk":
        raise HTTPException(
            status_code=400, detail="Pipeline is in continuous mode, not push-to-talk"
        )

    response = await pipeline.push_to_talk()
    return {"response": response, **pipeline.status}


@router.post("/interrupt")
async def interrupt() -> dict:
    """Stop current TTS playback (barge-in)."""
    pipeline = _get_pipeline()
    pipeline.speaker.stop()
    return {"status": "interrupted"}
