from __future__ import annotations

import json
from datetime import datetime, timezone

import structlog

from src.assistant.config import settings
from src.assistant.db.sqlite import get_connection, _serialize_vector
from src.assistant.memory.embeddings import EmbeddingService
from src.assistant.memory.models import Memory

log = structlog.get_logger()


class LongTermMemory:
    """SQLite + sqlite-vec backed long-term memory store."""

    def __init__(self, embeddings: EmbeddingService) -> None:
        self.embeddings = embeddings

    async def store(self, content: str, category: str = "fact", importance: float = 0.5) -> int:
        """Store a memory with its embedding."""
        embedding = await self.embeddings.embed(content)
        conn = get_connection()
        try:
            cursor = conn.execute(
                "INSERT INTO memories (content, category, importance) VALUES (?, ?, ?)",
                (content, category, importance),
            )
            memory_id = cursor.lastrowid
            conn.execute(
                "INSERT INTO memory_vectors (memory_id, embedding) VALUES (?, ?)",
                (memory_id, _serialize_vector(embedding)),
            )
            conn.commit()
            log.info("memory_stored", id=memory_id, category=category)
            return memory_id
        finally:
            conn.close()

    async def search(self, query: str, limit: int | None = None) -> list[Memory]:
        """Search memories by semantic similarity."""
        limit = limit or settings.memory_search_limit
        embedding = await self.embeddings.embed(query)
        conn = get_connection()
        try:
            rows = conn.execute(
                """
                SELECT m.id, m.content, m.category, m.importance,
                       m.created_at, m.accessed_at, m.access_count,
                       v.distance
                FROM memory_vectors v
                JOIN memories m ON m.id = v.memory_id
                WHERE v.embedding MATCH ?
                  AND k = ?
                ORDER BY v.distance
                """,
                (_serialize_vector(embedding), limit),
            ).fetchall()

            memories = []
            for row in rows:
                # Update access metadata
                conn.execute(
                    "UPDATE memories SET accessed_at = ?, access_count = access_count + 1 WHERE id = ?",
                    (datetime.now(timezone.utc).isoformat(), row["id"]),
                )
                memories.append(
                    Memory(
                        id=row["id"],
                        content=row["content"],
                        category=row["category"],
                        importance=row["importance"],
                        created_at=datetime.fromisoformat(row["created_at"]),
                        accessed_at=datetime.now(timezone.utc),
                        access_count=row["access_count"] + 1,
                    )
                )
            conn.commit()
            return memories
        finally:
            conn.close()

    async def get_all(self, limit: int = 100) -> list[Memory]:
        """Get all memories ordered by importance."""
        conn = get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM memories ORDER BY importance DESC, accessed_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                Memory(
                    id=row["id"],
                    content=row["content"],
                    category=row["category"],
                    importance=row["importance"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    accessed_at=datetime.fromisoformat(row["accessed_at"]),
                    access_count=row["access_count"],
                )
                for row in rows
            ]
        finally:
            conn.close()

    async def delete(self, memory_id: int) -> None:
        """Delete a memory."""
        conn = get_connection()
        try:
            conn.execute("DELETE FROM memory_vectors WHERE memory_id = ?", (memory_id,))
            conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.commit()
        finally:
            conn.close()

    def store_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        tool_call_id: str | None = None,
        tool_calls: list | None = None,
    ) -> None:
        """Store a message in the conversations archive (sync, for background use)."""
        conn = get_connection()
        try:
            conn.execute(
                """INSERT INTO messages (conversation_id, role, content, tool_call_id, tool_calls_json)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    conversation_id,
                    role,
                    content,
                    tool_call_id,
                    json.dumps(tool_calls) if tool_calls else None,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def create_conversation(self, title: str = "New Conversation") -> int:
        """Create a new conversation and return its ID."""
        conn = get_connection()
        try:
            cursor = conn.execute("INSERT INTO conversations (title) VALUES (?)", (title,))
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()
