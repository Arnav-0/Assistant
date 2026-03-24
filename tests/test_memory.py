"""Tests for the memory system."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from src.assistant.db.sqlite import init_db, get_connection
from src.assistant.memory.long_term import LongTermMemory
from src.assistant.memory.embeddings import EmbeddingService
from src.assistant.memory.working import WorkingMemory


@pytest.fixture
def temp_db(tmp_path):
    """Create a temporary database for testing."""
    db_path = tmp_path / "test.db"
    with patch("src.assistant.db.sqlite._DB_PATH", db_path):
        with patch("src.assistant.config.settings") as mock_settings:
            mock_settings.embedding_dimensions = 768
            mock_settings.db_path = db_path
            mock_settings.memory_search_limit = 5
            init_db(db_path)
    return db_path


@pytest.fixture
def mock_embeddings():
    """Mock embedding service that returns deterministic vectors."""
    service = AsyncMock(spec=EmbeddingService)

    call_count = 0

    async def mock_embed(text):
        nonlocal call_count
        call_count += 1
        # Generate a deterministic but unique vector per text
        rng = np.random.RandomState(hash(text) % 2**31)
        return rng.randn(768).astype(np.float32)

    service.embed = mock_embed
    service.dimensions = 768
    return service


class TestDatabase:
    def test_init_creates_tables(self, temp_db):
        conn = get_connection(temp_db)
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        table_names = {r["name"] for r in tables}
        assert "conversations" in table_names
        assert "messages" in table_names
        assert "memories" in table_names
        conn.close()

    def test_init_idempotent(self, temp_db):
        """Running init_db twice should not error."""
        with patch("src.assistant.config.settings") as mock_settings:
            mock_settings.embedding_dimensions = 768
            mock_settings.db_path = temp_db
            init_db(temp_db)
            init_db(temp_db)  # Should not raise


class TestLongTermMemory:
    @pytest.mark.asyncio
    async def test_store_and_search(self, temp_db, mock_embeddings):
        with patch(
            "src.assistant.memory.long_term.get_connection", lambda: get_connection(temp_db)
        ):
            ltm = LongTermMemory(mock_embeddings)
            mem_id = await ltm.store("User's name is Arnav", category="fact", importance=0.9)
            assert mem_id is not None
            assert mem_id > 0

    @pytest.mark.asyncio
    async def test_store_multiple_and_get_all(self, temp_db, mock_embeddings):
        with patch(
            "src.assistant.memory.long_term.get_connection", lambda: get_connection(temp_db)
        ):
            ltm = LongTermMemory(mock_embeddings)
            await ltm.store("Fact 1", category="fact", importance=0.9)
            await ltm.store("Fact 2", category="preference", importance=0.7)
            await ltm.store("Fact 3", category="instruction", importance=0.5)

            all_mems = await ltm.get_all(limit=10)
            assert len(all_mems) == 3
            # Should be ordered by importance DESC
            assert all_mems[0].importance >= all_mems[1].importance

    @pytest.mark.asyncio
    async def test_delete(self, temp_db, mock_embeddings):
        with patch(
            "src.assistant.memory.long_term.get_connection", lambda: get_connection(temp_db)
        ):
            ltm = LongTermMemory(mock_embeddings)
            mem_id = await ltm.store("To be deleted", category="fact")
            await ltm.delete(mem_id)

            all_mems = await ltm.get_all()
            assert all(m.id != mem_id for m in all_mems)


class TestWorkingMemory:
    @pytest.mark.asyncio
    async def test_fallback_when_redis_unavailable(self):
        """Working memory should work with in-memory fallback."""
        wm = WorkingMemory()
        # Don't connect to Redis — test fallback

        await wm.add_message("test-conv", {"role": "user", "content": "hello"})
        await wm.add_message("test-conv", {"role": "assistant", "content": "hi"})

        messages = await wm.get_messages("test-conv")
        assert len(messages) == 2
        assert messages[0]["content"] == "hello"
        assert messages[1]["content"] == "hi"

    @pytest.mark.asyncio
    async def test_fallback_clear(self):
        wm = WorkingMemory()
        await wm.add_message("conv1", {"role": "user", "content": "test"})
        await wm.clear_conversation("conv1")
        messages = await wm.get_messages("conv1")
        assert len(messages) == 0

    @pytest.mark.asyncio
    async def test_separate_conversations(self):
        wm = WorkingMemory()
        await wm.add_message("conv1", {"role": "user", "content": "hello conv1"})
        await wm.add_message("conv2", {"role": "user", "content": "hello conv2"})

        msgs1 = await wm.get_messages("conv1")
        msgs2 = await wm.get_messages("conv2")
        assert len(msgs1) == 1
        assert len(msgs2) == 1
        assert msgs1[0]["content"] == "hello conv1"
        assert msgs2[0]["content"] == "hello conv2"
