from __future__ import annotations

import traceback
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from src.assistant.api.deps import get_agent, shutdown_agent
from src.assistant.api.routes import api_router
from src.assistant.config import settings
from src.assistant.db.sqlite import init_db
from src.assistant.utils.logging import setup_logging

log = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown."""
    setup_logging()

    # Run startup self-test
    from src.assistant.core.startup import run_self_test, print_startup_report

    results = await run_self_test()
    print_startup_report(results)

    init_db()
    await get_agent()
    log.info("assistant_ready", name=settings.assistant_name, port=8100)
    yield
    await shutdown_agent()
    log.info("assistant_stopped")


app = FastAPI(
    title=f"{settings.assistant_name} API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8100", "http://127.0.0.1:8100"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return JSON error responses instead of plain text."""
    log.error(
        "unhandled_error",
        path=request.url.path,
        method=request.method,
        error=str(exc),
        traceback=traceback.format_exc(),
    )
    # Don't expose internals — log full detail, return generic message
    detail = str(exc) if settings.log_level == "DEBUG" else "Internal server error"
    return JSONResponse(
        status_code=500,
        content={
            "error": type(exc).__name__,
            "detail": detail,
            "path": request.url.path,
        },
    )


app.include_router(api_router)

# Serve web UI
_static_dir = settings.data_dir.parent / "static"
if _static_dir.exists():
    app.mount("/ui", StaticFiles(directory=str(_static_dir), html=True), name="static")


def cli_entry():
    """Entry point for `assistant` command."""
    import uvicorn

    uvicorn.run(
        "src.assistant.main:app",
        host="0.0.0.0",
        port=8100,
        reload=True,
    )
