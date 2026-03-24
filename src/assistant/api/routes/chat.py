from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse

from src.assistant.api.deps import get_agent
from src.assistant.core.agent import Agent

router = APIRouter()


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=32000)
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    response: str
    conversation_id: str
    model: str


@router.post("/chat")
async def chat(
    request: ChatRequest,
    agent: Agent = Depends(get_agent),
) -> ChatResponse:
    """Non-streaming chat endpoint."""
    full_response = ""
    conversation_id = ""
    model = ""

    try:
        async for chunk in agent.chat(request.message.strip(), request.conversation_id):
            if chunk["type"] == "text":
                full_response += chunk["content"]
            elif chunk["type"] == "done":
                conversation_id = chunk.get("conversation_id", "")
                model = chunk.get("model", "")
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"LLM unavailable: {e}")

    return ChatResponse(
        response=full_response,
        conversation_id=conversation_id,
        model=model,
    )


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    agent: Agent = Depends(get_agent),
) -> StreamingResponse:
    """SSE streaming chat endpoint."""

    async def generate():
        try:
            async for chunk in agent.chat(request.message.strip(), request.conversation_id):
                data = json.dumps(chunk)
                yield f"data: {data}\n\n"
        except RuntimeError as e:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
