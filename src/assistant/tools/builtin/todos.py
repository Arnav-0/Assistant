"""Local todo/task management backed by SQLite."""

from __future__ import annotations

import sqlite3
from datetime import datetime, date

from src.assistant.config import settings
from src.assistant.tools.registry import ToolRegistry

_DB_PATH = settings.data_dir / "todos.db"


def _get_conn() -> sqlite3.Connection:
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS todos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            description TEXT DEFAULT '',
            status TEXT DEFAULT 'pending',
            priority TEXT DEFAULT 'normal',
            project TEXT DEFAULT '',
            due_date TEXT,
            tags TEXT DEFAULT '',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            completed_at TEXT
        );
    """)
    return conn


def register(registry: ToolRegistry) -> None:
    """Register todo tools."""

    @registry.tool(
        name="add_todo",
        description="Add a new todo/task. Parameters: title (required), description, priority (low/normal/high/urgent), project, due_date (YYYY-MM-DD), tags (comma-separated).",
    )
    async def add_todo(
        title: str,
        description: str = "",
        priority: str = "normal",
        project: str = "",
        due_date: str = "",
        tags: str = "",
    ) -> str:
        conn = _get_conn()
        try:
            cursor = conn.execute(
                "INSERT INTO todos (title, description, priority, project, due_date, tags) VALUES (?,?,?,?,?,?)",
                (title, description, priority, project, due_date or None, tags),
            )
            conn.commit()
            return f"Todo added (id={cursor.lastrowid}): {title}" + (
                f" [due: {due_date}]" if due_date else ""
            )
        finally:
            conn.close()

    @registry.tool(
        name="list_todos",
        description="List todos. Optional filters: status (pending/done/all), priority (low/normal/high/urgent), project, due_date (YYYY-MM-DD or 'today' or 'overdue').",
    )
    async def list_todos(
        status: str = "pending",
        priority: str = "",
        project: str = "",
        due_date: str = "",
    ) -> str:
        conn = _get_conn()
        try:
            query = "SELECT * FROM todos WHERE 1=1"
            params: list = []

            if status != "all":
                query += " AND status = ?"
                params.append(status)
            if priority:
                query += " AND priority = ?"
                params.append(priority)
            if project:
                query += " AND project LIKE ?"
                params.append(f"%{project}%")
            if due_date == "today":
                query += " AND due_date = ?"
                params.append(date.today().isoformat())
            elif due_date == "overdue":
                query += " AND due_date < ? AND status = 'pending'"
                params.append(date.today().isoformat())
            elif due_date:
                query += " AND due_date = ?"
                params.append(due_date)

            query += " ORDER BY CASE priority WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 WHEN 'normal' THEN 2 ELSE 3 END, due_date ASC NULLS LAST"
            rows = conn.execute(query, params).fetchall()

            if not rows:
                return "No todos found matching your filters."

            lines = []
            for r in rows:
                line = f"- [{r['priority']}] {r['title']} (id={r['id']})"
                if r["due_date"]:
                    line += f" [due: {r['due_date']}]"
                if r["project"]:
                    line += f" #{r['project']}"
                if r["status"] == "done":
                    line += " ✓"
                lines.append(line)

            return f"{len(rows)} todo(s):\n" + "\n".join(lines)
        finally:
            conn.close()

    @registry.tool(
        name="complete_todo",
        description="Mark a todo as done by its ID.",
    )
    async def complete_todo(id: int) -> str:
        conn = _get_conn()
        try:
            conn.execute(
                "UPDATE todos SET status='done', completed_at=? WHERE id=?",
                (datetime.now().isoformat(), id),
            )
            conn.commit()
            row = conn.execute("SELECT title FROM todos WHERE id=?", (id,)).fetchone()
            return f"Completed: {row['title']}" if row else f"Todo {id} not found."
        finally:
            conn.close()

    @registry.tool(
        name="delete_todo",
        description="Delete a todo by its ID.",
    )
    async def delete_todo(id: int) -> str:
        conn = _get_conn()
        try:
            row = conn.execute("SELECT title FROM todos WHERE id=?", (id,)).fetchone()
            conn.execute("DELETE FROM todos WHERE id=?", (id,))
            conn.commit()
            return f"Deleted: {row['title']}" if row else f"Todo {id} not found."
        finally:
            conn.close()

    @registry.tool(
        name="todo_daily_summary",
        description="Get a summary of today's todos: due today, overdue, and recently completed.",
    )
    async def todo_daily_summary() -> str:
        conn = _get_conn()
        try:
            today = date.today().isoformat()
            due_today = conn.execute(
                "SELECT * FROM todos WHERE due_date=? AND status='pending'", (today,)
            ).fetchall()
            overdue = conn.execute(
                "SELECT * FROM todos WHERE due_date<? AND status='pending'", (today,)
            ).fetchall()
            done_today = conn.execute(
                "SELECT * FROM todos WHERE completed_at LIKE ? AND status='done'",
                (f"{today}%",),
            ).fetchall()

            parts = []
            if overdue:
                parts.append(f"⚠ {len(overdue)} overdue: " + ", ".join(r["title"] for r in overdue))
            if due_today:
                parts.append(
                    f"📋 {len(due_today)} due today: " + ", ".join(r["title"] for r in due_today)
                )
            if done_today:
                parts.append(f"✓ {len(done_today)} completed today")
            if not parts:
                parts.append("No todos due today and nothing overdue.")
            return "\n".join(parts)
        finally:
            conn.close()
