from __future__ import annotations

import sqlite3
import struct
from pathlib import Path

import numpy as np
import sqlite_vec
import structlog

from src.assistant.config import settings

log = structlog.get_logger()

_DB_PATH = settings.db_path


def _serialize_vector(vec: np.ndarray) -> bytes:
    """Serialize a numpy float32 vector to bytes for sqlite-vec."""
    return struct.pack(f"{len(vec)}f", *vec)


def _deserialize_vector(data: bytes, dim: int) -> np.ndarray:
    """Deserialize bytes to numpy float32 vector."""
    return np.array(struct.unpack(f"{dim}f", data), dtype=np.float32)


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Get a SQLite connection with sqlite-vec loaded."""
    path = db_path or _DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Create tables and vector index."""
    conn = get_connection(db_path)
    dim = settings.embedding_dimensions

    conn.executescript(f"""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL DEFAULT 'New Conversation',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            tool_call_id TEXT,
            tool_calls_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (conversation_id) REFERENCES conversations(id)
        );

        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'fact',
            importance REAL NOT NULL DEFAULT 0.5,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            accessed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            access_count INTEGER DEFAULT 0
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS memory_vectors USING vec0(
            memory_id INTEGER PRIMARY KEY,
            embedding float[{dim}]
        );
    """)
    conn.commit()
    conn.close()
    log.info("db_initialized", path=str(db_path or _DB_PATH))
