from __future__ import annotations

import httpx
import numpy as np
import structlog

from src.assistant.config import settings

log = structlog.get_logger()


class EmbeddingService:
    """Generate embeddings via Ollama's local embedding model."""

    def __init__(self) -> None:
        self.base_url = settings.ollama_base_url
        self.model = settings.embedding_model
        self.dimensions = settings.embedding_dimensions
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=30.0)
        return self._client

    async def embed(self, text: str) -> np.ndarray:
        """Embed a single text string. Returns a numpy array."""
        client = await self._get_client()
        try:
            resp = await client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": text},
            )
            resp.raise_for_status()
            data = resp.json()
            return np.array(data["embeddings"][0], dtype=np.float32)
        except Exception as e:
            log.error("embedding_failed", error=str(e))
            # Return zero vector as fallback (won't match anything well)
            return np.zeros(self.dimensions, dtype=np.float32)

    async def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        """Embed multiple texts."""
        client = await self._get_client()
        try:
            resp = await client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json()
            return [np.array(e, dtype=np.float32) for e in data["embeddings"]]
        except Exception:
            return [np.zeros(self.dimensions, dtype=np.float32) for _ in texts]

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
