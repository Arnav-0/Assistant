"""Tests for extended tools: todos, expenses, system monitor."""

from __future__ import annotations


import pytest

from src.assistant.tools.registry import ToolRegistry


class TestTodos:
    @pytest.fixture(autouse=True)
    def tmp_db(self, tmp_path, monkeypatch):
        db_path = tmp_path / "todos.db"
        monkeypatch.setattr("src.assistant.tools.builtin.todos._DB_PATH", db_path)

    @pytest.mark.asyncio
    async def test_add_and_list(self):
        from src.assistant.tools.builtin.todos import register

        reg = ToolRegistry()
        register(reg)

        result = await reg.execute("add_todo", {"title": "Buy groceries", "priority": "high"})
        assert "Buy groceries" in result

        result = await reg.execute("list_todos", {"status": "pending"})
        assert "Buy groceries" in result
        assert "high" in result

    @pytest.mark.asyncio
    async def test_complete_todo(self):
        from src.assistant.tools.builtin.todos import register

        reg = ToolRegistry()
        register(reg)

        await reg.execute("add_todo", {"title": "Test task"})
        result = await reg.execute("complete_todo", {"id": 1})
        assert "Completed" in result

    @pytest.mark.asyncio
    async def test_delete_todo(self):
        from src.assistant.tools.builtin.todos import register

        reg = ToolRegistry()
        register(reg)

        await reg.execute("add_todo", {"title": "To delete"})
        result = await reg.execute("delete_todo", {"id": 1})
        assert "Deleted" in result

        result = await reg.execute("list_todos", {"status": "all"})
        assert "No todos" in result

    @pytest.mark.asyncio
    async def test_daily_summary(self):
        from src.assistant.tools.builtin.todos import register

        reg = ToolRegistry()
        register(reg)

        result = await reg.execute("todo_daily_summary", {})
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_empty_list(self):
        from src.assistant.tools.builtin.todos import register

        reg = ToolRegistry()
        register(reg)

        result = await reg.execute("list_todos", {})
        assert "No todos" in result


class TestExpenses:
    @pytest.fixture(autouse=True)
    def tmp_db(self, tmp_path, monkeypatch):
        db_path = tmp_path / "expenses.db"
        monkeypatch.setattr("src.assistant.tools.builtin.expenses._DB_PATH", db_path)

    @pytest.mark.asyncio
    async def test_add_expense(self):
        from src.assistant.tools.builtin.expenses import register

        reg = ToolRegistry()
        register(reg)

        result = await reg.execute(
            "add_expense", {"amount": 25.50, "category": "food", "merchant": "Subway"}
        )
        assert "25.5" in result
        assert "food" in result

    @pytest.mark.asyncio
    async def test_daily_summary(self):
        from src.assistant.tools.builtin.expenses import register

        reg = ToolRegistry()
        register(reg)

        await reg.execute("add_expense", {"amount": 10, "category": "food"})
        await reg.execute("add_expense", {"amount": 20, "category": "transport"})

        result = await reg.execute("expense_daily_summary", {})
        assert "30.00" in result
        assert "food" in result
        assert "transport" in result

    @pytest.mark.asyncio
    async def test_set_budget(self):
        from src.assistant.tools.builtin.expenses import register

        reg = ToolRegistry()
        register(reg)

        result = await reg.execute("set_budget", {"category": "food", "monthly_limit": 500})
        assert "Budget set" in result
        assert "food" in result

    @pytest.mark.asyncio
    async def test_add_income(self):
        from src.assistant.tools.builtin.expenses import register

        reg = ToolRegistry()
        register(reg)

        result = await reg.execute("add_income", {"amount": 5000, "source": "salary"})
        assert "5000" in result
        assert "salary" in result

    @pytest.mark.asyncio
    async def test_monthly_summary_empty(self):
        from src.assistant.tools.builtin.expenses import register

        reg = ToolRegistry()
        register(reg)

        result = await reg.execute("expense_monthly_summary", {})
        assert "No expenses" in result


class TestSystemMonitor:
    @pytest.mark.asyncio
    async def test_system_status(self):
        from src.assistant.tools.builtin.system_monitor import register

        reg = ToolRegistry()
        register(reg)

        result = await reg.execute("get_system_status", {})
        assert "Disk" in result  # Should always have disk info

    @pytest.mark.asyncio
    async def test_top_processes(self):
        from src.assistant.tools.builtin.system_monitor import register

        reg = ToolRegistry()
        register(reg)

        result = await reg.execute("get_top_processes", {})
        assert isinstance(result, str)


class TestToolRegistration:
    def test_all_new_tools_registered(self):
        from src.assistant.tools.builtin import register_all

        reg = ToolRegistry()
        register_all(reg)

        schemas = reg.get_schemas()
        names = [s["function"]["name"] for s in schemas]

        # New tools
        assert "add_todo" in names
        assert "list_todos" in names
        assert "complete_todo" in names
        assert "todo_daily_summary" in names
        assert "add_expense" in names
        assert "expense_daily_summary" in names
        assert "expense_monthly_summary" in names
        assert "set_budget" in names
        assert "add_income" in names
        assert "get_system_status" in names
        assert "get_top_processes" in names

        # Original tools still present
        assert "web_search" in names
        assert "calculate" in names
        assert "read_file" in names
        assert "save_note" in names

        # Total count
        assert len(names) >= 20, f"Expected at least 20 tools, got {len(names)}: {names}"
