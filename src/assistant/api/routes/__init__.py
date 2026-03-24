from __future__ import annotations

from fastapi import APIRouter

from src.assistant.api.routes import (
    browser,
    chat,
    health,
    mcp,
    memory,
    privacy,
    scheduler,
    stats,
    voice,
)

api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(chat.router, tags=["chat"])
api_router.include_router(memory.router, tags=["memory"])
api_router.include_router(voice.router, tags=["voice"])
api_router.include_router(mcp.router, tags=["mcp"])
api_router.include_router(browser.router, tags=["browser"])
api_router.include_router(scheduler.router, tags=["scheduler"])
api_router.include_router(stats.router, tags=["stats"])
api_router.include_router(privacy.router, tags=["privacy"])
