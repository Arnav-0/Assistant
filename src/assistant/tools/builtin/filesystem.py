from __future__ import annotations

from pathlib import Path

from src.assistant.tools.registry import ToolRegistry

# Sandboxed to home directory by default
ALLOWED_ROOTS = [Path.home()]


def _is_allowed(path: Path) -> bool:
    """Check if a path is within allowed roots."""
    resolved = path.resolve()
    return any(resolved.is_relative_to(root) for root in ALLOWED_ROOTS)


def register(registry: ToolRegistry) -> None:
    """Register filesystem tools."""

    @registry.tool(
        name="read_file",
        description="Read the contents of a file. Path must be within the user's home directory.",
    )
    async def read_file(path: str) -> str:
        p = Path(path).expanduser()
        if not _is_allowed(p):
            return f"Error: Access denied. Path must be within: {', '.join(str(r) for r in ALLOWED_ROOTS)}"
        if not p.exists():
            return f"Error: File not found: {path}"
        if not p.is_file():
            return f"Error: Not a file: {path}"
        try:
            content = p.read_text(errors="replace")
            if len(content) > 10000:
                return content[:10000] + f"\n\n... [truncated, {len(content)} total characters]"
            return content
        except Exception as e:
            return f"Error reading file: {e}"

    @registry.tool(
        name="list_directory",
        description="List files and directories at a given path. Path must be within the user's home directory.",
    )
    async def list_directory(path: str) -> str:
        p = Path(path).expanduser()
        if not _is_allowed(p):
            return "Error: Access denied."
        if not p.exists():
            return f"Error: Directory not found: {path}"
        if not p.is_dir():
            return f"Error: Not a directory: {path}"
        try:
            entries = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
            lines = []
            for entry in entries[:100]:  # Limit to 100 entries
                prefix = "📁 " if entry.is_dir() else "📄 "
                size = ""
                if entry.is_file():
                    s = entry.stat().st_size
                    if s < 1024:
                        size = f" ({s} B)"
                    elif s < 1024 * 1024:
                        size = f" ({s / 1024:.1f} KB)"
                    else:
                        size = f" ({s / (1024 * 1024):.1f} MB)"
                lines.append(f"{prefix}{entry.name}{size}")
            result = "\n".join(lines)
            if len(entries) > 100:
                result += f"\n\n... and {len(entries) - 100} more entries"
            return result
        except Exception as e:
            return f"Error listing directory: {e}"
