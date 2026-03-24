from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

import redis.asyncio as redis
import structlog

from src.assistant.config import settings

log = structlog.get_logger()

CONVERSATION_TTL = 86400  # 24 hours


class WorkingMemory:
    """Redis-backed working memory with in-memory fallback."""

    def __init__(self) -> None:
        self._redis: redis.Redis | None = None
        # In-memory fallback when Redis is unavailable
        self._fallback: dict[str, list[dict[str, Any]]] = defaultdict(list)

    async def connect(self) -> None:
        try:
            self._redis = redis.from_url(settings.redis_url, decode_responses=True)
            await self._redis.ping()
            log.info("redis_connected")
        except Exception as e:
            log.warning("redis_unavailable_using_memory_fallback", error=str(e))
            self._redis = None

    async def close(self) -> None:
        if self._redis:
            await self._redis.aclose()

    @property
    def available(self) -> bool:
        return self._redis is not None

    async def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        """Get recent messages for a conversation."""
        if self._redis:
            try:
                key = f"conv:{conversation_id}:messages"
                raw = await self._redis.lrange(key, 0, -1)
                return [json.loads(m) for m in raw]
            except redis.RedisError as e:
                log.warning("redis_read_error", error=str(e))
        return list(self._fallback.get(conversation_id, []))

    async def add_message(self, conversation_id: str, message: dict[str, Any]) -> None:
        """Append a message to conversation history."""
        if self._redis:
            try:
                key = f"conv:{conversation_id}:messages"
                await self._redis.rpush(key, json.dumps(message))
                await self._redis.ltrim(key, -settings.max_conversation_messages, -1)
                await self._redis.expire(key, CONVERSATION_TTL)
                return
            except redis.RedisError as e:
                log.warning("redis_write_error", error=str(e))

        # Fallback to in-memory
        self._fallback[conversation_id].append(message)
        # Trim
        max_msgs = settings.max_conversation_messages
        if len(self._fallback[conversation_id]) > max_msgs:
            self._fallback[conversation_id] = self._fallback[conversation_id][-max_msgs:]

    async def clear_conversation(self, conversation_id: str) -> None:
        """Clear a conversation's working memory."""
        if self._redis:
            try:
                await self._redis.delete(f"conv:{conversation_id}:messages")
            except redis.RedisError:
                pass
        self._fallback.pop(conversation_id, None)
