"""Startup self-test: validates all dependencies before serving requests."""

from __future__ import annotations

import shutil

import httpx
import redis.asyncio as aioredis
import structlog

from src.assistant.config import settings

log = structlog.get_logger()


async def run_self_test() -> dict[str, str]:
    """Run startup checks. Returns dict of service → status message."""
    results = {}

    # 1. Redis
    try:
        r = aioredis.from_url(settings.redis_url)
        await r.ping()
        await r.aclose()
        results["redis"] = "OK"
    except Exception as e:
        results["redis"] = f"WARN: {e} — will use in-memory fallback"

    # 2. Ollama
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            if resp.status_code == 200:
                models = [m["name"] for m in resp.json().get("models", [])]
                chat_model = settings.ollama_chat_model
                embed_model = settings.ollama_embed_model
                has_chat = any(chat_model in m for m in models)
                has_embed = any(embed_model in m for m in models)

                if has_chat and has_embed:
                    results["ollama"] = f"OK — {len(models)} models ({chat_model}, {embed_model})"
                else:
                    missing = []
                    if not has_chat:
                        missing.append(f"chat: {chat_model}")
                    if not has_embed:
                        missing.append(f"embed: {embed_model}")
                    results["ollama"] = (
                        f"WARN: Missing models: {', '.join(missing)}. Run: ollama pull <model>"
                    )
            else:
                results["ollama"] = f"WARN: Ollama returned status {resp.status_code}"
    except Exception:
        results["ollama"] = "DOWN — Run: ollama serve"

    # 3. API Keys
    if settings.groq_api_key:
        results["groq_key"] = "OK — configured"
    else:
        results["groq_key"] = "NOT SET — add GROQ_API_KEY to .env for cloud LLM (free)"

    if settings.gemini_api_key:
        results["gemini_key"] = "OK — configured"
    else:
        results["gemini_key"] = "NOT SET — add GEMINI_API_KEY to .env for cloud LLM (free)"

    # 4. Data directories
    data_dir = settings.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    results["data_dir"] = f"OK — {data_dir}"

    # 5. Disk space
    disk = shutil.disk_usage(str(data_dir))
    free_gb = disk.free / (1024**3)
    if free_gb < 1:
        results["disk"] = f"WARN: Only {free_gb:.1f} GB free"
    else:
        results["disk"] = f"OK — {free_gb:.0f} GB free"

    # 6. System prompt
    prompt_file = data_dir.parent / "data" / "prompts" / "system.md"
    if prompt_file.exists():
        results["system_prompt"] = f"OK — {prompt_file.stat().st_size} bytes"
    else:
        results["system_prompt"] = "WARN: Using default prompt (data/prompts/system.md not found)"

    # 7. SQLite + sqlite-vec
    try:
        from src.assistant.db.sqlite import get_connection

        conn = get_connection()
        conn.execute("SELECT 1")
        conn.close()
        results["sqlite"] = "OK"
    except Exception as e:
        results["sqlite"] = f"ERROR: {e}"

    return results


def print_startup_report(results: dict[str, str]) -> None:
    """Print a formatted startup report."""
    has_errors = any("ERROR" in v for v in results.values())
    has_warnings = any("WARN" in v or "NOT SET" in v or "DOWN" in v for v in results.values())

    header = f"=== {settings.assistant_name} Startup Check ==="
    log.info(header)

    for service, status in results.items():
        if "OK" in status:
            icon = "✓"
        elif "WARN" in status or "NOT SET" in status:
            icon = "⚠"
        elif "DOWN" in status or "ERROR" in status:
            icon = "✗"
        else:
            icon = "?"
        log.info(f"  {icon} {service}: {status}")

    if has_errors:
        log.error("startup_has_errors — some services unavailable")
    elif has_warnings:
        log.warning("startup_has_warnings — running in degraded mode")
    else:
        log.info("all_checks_passed")
