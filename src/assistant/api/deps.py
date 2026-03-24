from __future__ import annotations

from src.assistant.core.agent import Agent

# Singleton agent instance
_agent: Agent | None = None


async def get_agent() -> Agent:
    """Get the shared Agent instance."""
    global _agent
    if _agent is None:
        _agent = Agent()
        await _agent.startup()
    return _agent


async def shutdown_agent() -> None:
    """Shut down the agent."""
    global _agent
    if _agent is not None:
        await _agent.shutdown()
        _agent = None
