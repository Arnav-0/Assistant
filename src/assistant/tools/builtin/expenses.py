"""Local expense tracking — all financial data stays on your machine."""

from __future__ import annotations

import sqlite3
from datetime import date as date_module

from src.assistant.config import settings
from src.assistant.tools.registry import ToolRegistry

_DB_PATH = settings.data_dir / "expenses.db"

DEFAULT_CATEGORIES = [
    "food",
    "groceries",
    "transport",
    "fuel",
    "shopping",
    "entertainment",
    "bills",
    "rent",
    "medical",
    "education",
    "subscriptions",
    "personal",
    "gifts",
    "travel",
    "other",
]


def _get_conn() -> sqlite3.Connection:
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS expenses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            amount REAL NOT NULL,
            currency TEXT DEFAULT 'USD',
            category TEXT NOT NULL,
            description TEXT DEFAULT '',
            merchant TEXT DEFAULT '',
            payment_method TEXT DEFAULT '',
            date TEXT DEFAULT CURRENT_DATE,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS budgets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL UNIQUE,
            monthly_limit REAL NOT NULL,
            currency TEXT DEFAULT 'USD'
        );
        CREATE TABLE IF NOT EXISTS income (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            amount REAL NOT NULL,
            source TEXT DEFAULT '',
            date TEXT DEFAULT CURRENT_DATE,
            description TEXT DEFAULT ''
        );
    """)
    return conn


def register(registry: ToolRegistry) -> None:
    """Register expense tracking tools."""

    @registry.tool(
        name="add_expense",
        description=f"Log an expense. Parameters: amount (required), category (required, one of: {', '.join(DEFAULT_CATEGORIES)}), description, merchant, payment_method, date (YYYY-MM-DD, defaults to today).",
    )
    async def add_expense(
        amount: float,
        category: str,
        description: str = "",
        merchant: str = "",
        payment_method: str = "",
        date: str = "",
    ) -> str:
        conn = _get_conn()
        try:
            conn.execute(
                "INSERT INTO expenses (amount, category, description, merchant, payment_method, date) VALUES (?,?,?,?,?,?)",
                (
                    amount,
                    category.lower(),
                    description,
                    merchant,
                    payment_method,
                    date or date_module.today().isoformat(),
                ),
            )
            conn.commit()
            return f"Expense logged: {amount} on {category}" + (
                f" at {merchant}" if merchant else ""
            )
        finally:
            conn.close()

    @registry.tool(
        name="expense_daily_summary",
        description="Get today's spending summary broken down by category.",
    )
    async def expense_daily_summary() -> str:
        conn = _get_conn()
        try:
            today = date_module.today().isoformat()
            rows = conn.execute(
                "SELECT category, SUM(amount) as total, COUNT(*) as count FROM expenses WHERE date=? GROUP BY category ORDER BY total DESC",
                (today,),
            ).fetchall()
            total_row = conn.execute(
                "SELECT SUM(amount) as total FROM expenses WHERE date=?", (today,)
            ).fetchone()

            if not rows:
                return "No expenses logged today."

            total = total_row["total"] or 0
            lines = [f"Today's spending: {total:.2f}"]
            for r in rows:
                lines.append(f"  {r['category']}: {r['total']:.2f} ({r['count']} item(s))")
            return "\n".join(lines)
        finally:
            conn.close()

    @registry.tool(
        name="expense_monthly_summary",
        description="Get this month's spending summary with category breakdown.",
    )
    async def expense_monthly_summary() -> str:
        conn = _get_conn()
        try:
            month_prefix = date_module.today().strftime("%Y-%m")
            rows = conn.execute(
                "SELECT category, SUM(amount) as total, COUNT(*) as count FROM expenses WHERE date LIKE ? GROUP BY category ORDER BY total DESC",
                (f"{month_prefix}%",),
            ).fetchall()
            total_row = conn.execute(
                "SELECT SUM(amount) as total FROM expenses WHERE date LIKE ?",
                (f"{month_prefix}%",),
            ).fetchone()

            if not rows:
                return f"No expenses logged for {month_prefix}."

            total = total_row["total"] or 0
            lines = [f"Monthly spending ({month_prefix}): {total:.2f}"]
            for r in rows:
                pct = (r["total"] / total * 100) if total > 0 else 0
                lines.append(
                    f"  {r['category']}: {r['total']:.2f} ({pct:.0f}%, {r['count']} item(s))"
                )

            # Check budgets
            budgets = conn.execute("SELECT * FROM budgets").fetchall()
            if budgets:
                lines.append("\nBudget status:")
                for b in budgets:
                    spent = sum(r["total"] for r in rows if r["category"] == b["category"])
                    remaining = b["monthly_limit"] - spent
                    status = "OK" if remaining > 0 else "OVER"
                    lines.append(
                        f"  {b['category']}: {spent:.2f}/{b['monthly_limit']:.2f} [{status}]"
                    )

            return "\n".join(lines)
        finally:
            conn.close()

    @registry.tool(
        name="set_budget",
        description="Set a monthly budget for a category. Parameters: category, monthly_limit.",
    )
    async def set_budget(category: str, monthly_limit: float) -> str:
        conn = _get_conn()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO budgets (category, monthly_limit) VALUES (?, ?)",
                (category.lower(), monthly_limit),
            )
            conn.commit()
            return f"Budget set: {category} = {monthly_limit}/month"
        finally:
            conn.close()

    @registry.tool(
        name="add_income",
        description="Log income. Parameters: amount (required), source, date (YYYY-MM-DD).",
    )
    async def add_income(amount: float, source: str = "", date: str = "") -> str:
        conn = _get_conn()
        try:
            conn.execute(
                "INSERT INTO income (amount, source, date) VALUES (?,?,?)",
                (amount, source, date or date_module.today().isoformat()),
            )
            conn.commit()
            return f"Income logged: {amount}" + (f" from {source}" if source else "")
        finally:
            conn.close()
