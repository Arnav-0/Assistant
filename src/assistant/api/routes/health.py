from __future__ import annotations

import httpx
import redis.asyncio as aioredis
from fastapi import APIRouter

from src.assistant.config import settings

router = APIRouter()


@router.get("/health")
async def health_check() -> dict:
    """Check health of all services."""
    checks = {}

    # Redis
    r = None
    try:
        r = aioredis.from_url(settings.redis_url)
        await r.ping()
        checks["redis"] = "ok"
    except Exception as e:
        checks["redis"] = f"error: {e}"
    finally:
        if r:
            await r.aclose()

    # Ollama
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            if resp.status_code == 200:
                models = [m["name"] for m in resp.json().get("models", [])]
                checks["ollama"] = {"status": "ok", "models": models}
            else:
                checks["ollama"] = f"error: status {resp.status_code}"
    except Exception as e:
        checks["ollama"] = f"error: {e}"

    # LLM providers (optional — not required for health)
    checks["groq"] = "configured" if settings.groq_api_key else "not configured"
    checks["gemini"] = "configured" if settings.gemini_api_key else "not configured"

    # Healthy if core services (Redis + at least one LLM) work
    redis_ok = checks["redis"] == "ok"
    ollama_ok = isinstance(checks.get("ollama"), dict) and checks["ollama"].get("status") == "ok"
    has_any_llm = ollama_ok or checks["groq"] == "configured" or checks["gemini"] == "configured"

    if redis_ok and has_any_llm:
        status = "healthy"
    elif has_any_llm:
        status = "degraded"  # LLM works but Redis is down
    else:
        status = "unhealthy"

    return {
        "status": status,
        "services": checks,
        "assistant_name": settings.assistant_name,
    }


@router.get("/health/startup")
async def startup_check() -> dict:
    """Run full startup self-test on demand."""
    from src.assistant.core.startup import run_self_test

    results = await run_self_test()
    return {"checks": results}
