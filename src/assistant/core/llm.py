from __future__ import annotations

import time
from typing import Any, AsyncGenerator

import structlog
from openai import AsyncOpenAI

from src.assistant.config import settings

log = structlog.get_logger()


# Cached clients — one per provider, reused across requests
_client_cache: dict[str, AsyncOpenAI] = {}


def _get_client(model: str) -> tuple[AsyncOpenAI, str]:
    """Get or create a cached AsyncOpenAI client for a model string.

    Reuses connections across requests (HTTP connection pooling).
    """
    provider = model.split("/")[0] if "/" in model else "ollama"

    if provider not in _client_cache:
        if provider == "groq":
            _client_cache[provider] = AsyncOpenAI(
                api_key=settings.groq_api_key,
                base_url="https://api.groq.com/openai/v1",
                timeout=30.0,
            )
        elif provider == "gemini":
            _client_cache[provider] = AsyncOpenAI(
                api_key=settings.gemini_api_key,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                timeout=60.0,
            )
        else:  # ollama or bare model name
            _client_cache[provider] = AsyncOpenAI(
                api_key="ollama",
                base_url=f"{settings.ollama_base_url}/v1",
                timeout=120.0,
            )

    model_name = model.split("/", 1)[1] if "/" in model else model
    return _client_cache[provider], model_name


class LLMGateway:
    """Unified LLM interface with tiered fallback across providers.

    Uses the OpenAI-compatible API that Groq, Gemini, and Ollama all support.
    """

    def __init__(self) -> None:
        self.tiers = settings.llm_tiers
        from src.assistant.core.health import health_monitor

        self._health = health_monitor

    def _provider_name(self, model: str) -> str:
        """Extract provider name for health tracking."""
        return model.split("/")[0] if "/" in model else "ollama"

    async def complete(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        """Non-streaming completion with fallback chain + circuit breakers."""
        errors = []
        models_to_try = [model] if model else [t.model for t in self.tiers]

        for m in models_to_try:
            provider = self._provider_name(m)
            if self._health.is_circuit_open(provider):
                log.debug("circuit_open_skipping", model=m)
                continue
            try:
                result = await self._call(
                    m,
                    messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                self._health.record_success(provider)
                return result
            except Exception as e:
                self._health.record_failure(provider)
                log.warning("llm_call_failed", model=m, error=str(e))
                errors.append((m, e))
                continue

        raise RuntimeError(f"All LLM tiers failed: {errors}")

    async def stream(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Streaming completion with fallback chain.

        Yields dicts:
        - {"type": "text", "content": str}
        - {"type": "tool_call", "tool_calls": list}
        - {"type": "done", "model": str}
        """
        models_to_try = [model] if model else [t.model for t in self.tiers]
        errors = []
        first_attempt = True

        for m in models_to_try:
            provider = self._provider_name(m)
            if self._health.is_circuit_open(provider):
                log.debug("circuit_open_skipping", model=m)
                continue
            try:
                if first_attempt:
                    # First actual attempt: stream normally
                    async for chunk in self._stream_call(
                        m,
                        messages,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    ):
                        yield chunk
                else:
                    # Fallback: use non-streaming to avoid partial output corruption
                    result = await self._call(
                        m,
                        messages,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    if result.get("content"):
                        yield {"type": "text", "content": result["content"]}
                    if result.get("tool_calls"):
                        yield {"type": "tool_call", "tool_calls": result["tool_calls"]}
                    yield {"type": "done", "model": m}
                self._health.record_success(provider)
                return
            except Exception as e:
                self._health.record_failure(provider)
                log.warning("llm_failed", model=m, error=str(e))
                errors.append((m, e))
                first_attempt = False
                continue

        raise RuntimeError(f"All LLM tiers failed: {errors}")

    async def _call(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        """Single non-streaming LLM call."""
        client, model_name = _get_client(model)
        start = time.monotonic()

        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = await client.chat.completions.create(**kwargs)

        elapsed = time.monotonic() - start
        message = response.choices[0].message
        usage = response.usage

        log.info(
            "llm_call",
            model=model,
            latency_ms=round(elapsed * 1000),
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )

        result: dict[str, Any] = {
            "content": message.content or "",
            "model": model,
            "usage": usage.model_dump() if usage else {},
        }
        if message.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ]
        return result

    async def _stream_call(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Single streaming LLM call."""
        client, model_name = _get_client(model)
        start = time.monotonic()

        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = await client.chat.completions.create(**kwargs)

        collected_content = ""
        collected_tool_calls: dict[int, dict] = {}

        async for chunk in response:
            delta = chunk.choices[0].delta if chunk.choices else None
            if not delta:
                continue

            if delta.content:
                collected_content += delta.content
                yield {"type": "text", "content": delta.content}

            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in collected_tool_calls:
                        collected_tool_calls[idx] = {
                            "id": tc.id or "",
                            "function": {"name": "", "arguments": ""},
                        }
                    if tc.id:
                        collected_tool_calls[idx]["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            collected_tool_calls[idx]["function"]["name"] = tc.function.name
                        if tc.function.arguments:
                            collected_tool_calls[idx]["function"]["arguments"] += (
                                tc.function.arguments
                            )

        elapsed = time.monotonic() - start

        if collected_tool_calls:
            yield {
                "type": "tool_call",
                "tool_calls": list(collected_tool_calls.values()),
            }

        log.info(
            "llm_stream",
            model=model,
            latency_ms=round(elapsed * 1000),
            content_len=len(collected_content),
            tool_calls=len(collected_tool_calls),
        )

        yield {"type": "done", "model": model}
