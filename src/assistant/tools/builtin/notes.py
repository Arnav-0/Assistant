from __future__ import annotations

from src.assistant.tools.registry import ToolRegistry

# Lazy reference to the shared memory instance from the agent
_long_term = None


def _get_memory():
    global _long_term
    if _long_term is None:
        # Fallback: create standalone instance (only if not wired from agent)
        from src.assistant.memory.embeddings import EmbeddingService
        from src.assistant.memory.long_term import LongTermMemory

        _long_term = LongTermMemory(EmbeddingService())
    return _long_term


def set_memory(long_term_memory) -> None:
    """Set the shared LongTermMemory instance (called from Agent)."""
    global _long_term
    _long_term = long_term_memory


def register(registry: ToolRegistry) -> None:
    """Register note-taking tools."""

    @registry.tool(
        name="save_note",
        description="Save a note or piece of information for later recall. Use this when the user asks you to remember something.",
    )
    async def save_note(content: str) -> str:
        memory = _get_memory()
        memory_id = await memory.store(content, category="instruction", importance=0.8)
        return f"Saved note (id={memory_id}): {content}"

    @registry.tool(
        name="search_notes",
        description="Search through saved notes and memories by semantic similarity. Use this when the user asks about something they previously told you.",
    )
    async def search_notes(query: str) -> str:
        memory = _get_memory()
        results = await memory.search(query, limit=5)
        if not results:
            return "No matching notes found."
        lines = []
        for m in results:
            lines.append(f"- [{m.category}] {m.content}")
        return "\n".join(lines)
