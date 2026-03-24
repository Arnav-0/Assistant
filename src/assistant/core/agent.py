from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator
from uuid import uuid4

import structlog

from src.assistant.config import settings
from src.assistant.core.llm import LLMGateway
from src.assistant.core.prompt import build_system_message, MEMORY_EXTRACTION_PROMPT
from src.assistant.memory.embeddings import EmbeddingService
from src.assistant.memory.long_term import LongTermMemory
from src.assistant.memory.working import WorkingMemory
from src.assistant.tools.registry import ToolRegistry
from src.assistant.tools.mcp_client import MCPManager
from src.assistant.core.security import (
    OutputValidator,
    ToolRateLimiter,
    wrap_external_content,
)

log = structlog.get_logger()

MAX_TOOL_ITERATIONS = 5


class Agent:
    """Main agent orchestrating LLM calls, tools, and memory."""

    def __init__(self) -> None:
        self.llm = LLMGateway()
        self.embeddings = EmbeddingService()
        self.long_term = LongTermMemory(self.embeddings)
        self.working = WorkingMemory()
        self.tools = ToolRegistry()
        self.mcp = MCPManager()
        self.validator = OutputValidator()
        self.rate_limiter = ToolRateLimiter()
        self._background_tasks: set = set()
        self._register_tools()

    def _register_tools(self) -> None:
        from src.assistant.tools.builtin import register_all
        from src.assistant.tools.builtin.notes import set_memory

        set_memory(self.long_term)  # Share memory instance, avoid leak
        register_all(self.tools)

    async def startup(self) -> None:
        """Initialize connections."""
        await self.working.connect()

    async def shutdown(self) -> None:
        """Clean up resources."""
        await self.working.close()
        await self.embeddings.close()
        await self.mcp.shutdown()

    async def chat(
        self,
        user_message: str,
        conversation_id: str | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Process a user message and stream the response.

        Yields dicts:
        - {"type": "text", "content": str}
        - {"type": "tool_use", "name": str, "arguments": dict}
        - {"type": "tool_result", "name": str, "result": str}
        - {"type": "done", "model": str, "conversation_id": str}
        """
        conversation_id = conversation_id or uuid4().hex[:12]

        # 0. Try quick command match (instant, no LLM needed)
        from src.assistant.core.quick_commands import try_quick_command

        quick = await try_quick_command(user_message)
        if quick is not None:
            yield {"type": "text", "content": quick.response}
            await self.working.add_message(
                conversation_id, {"role": "user", "content": user_message}
            )
            await self.working.add_message(
                conversation_id, {"role": "assistant", "content": quick.response}
            )
            yield {"type": "done", "model": "quick_command", "conversation_id": conversation_id}
            return

        # 1. Retrieve relevant long-term memories
        memories = await self.long_term.search(user_message)

        # 2. Build system prompt with memories
        system_prompt = build_system_message(memories)

        # 3. Get conversation history from working memory
        history = await self.working.get_messages(conversation_id)

        # 4. Build messages
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": user_message},
        ]

        # 5. Get tool schemas (built-in + MCP)
        tool_schemas = self.tools.get_schemas() + self.mcp.get_all_tools()

        # 5b. Privacy: route sensitive content to local model
        from src.assistant.core.privacy import should_route_local

        force_model = None
        if should_route_local(user_message):
            force_model = f"ollama/{settings.ollama_chat_model}"
            log.info("privacy_routing_local", reason="sensitive_content")

        # 5c. Token budget: trim messages to fit context window
        from src.assistant.core.context import trim_messages_to_budget

        target_model = force_model or (
            self.llm.tiers[0].model if self.llm.tiers else "ollama/llama3.1:8b"
        )
        messages = trim_messages_to_budget(messages, tools=tool_schemas, model=target_model)

        # 6. Iterative tool-use loop
        full_response = ""
        model_used = ""

        for iteration in range(MAX_TOOL_ITERATIONS):
            tool_calls_received = None

            async for chunk in self.llm.stream(
                messages=messages,
                model=force_model,
                tools=tool_schemas if tool_schemas else None,
            ):
                if chunk["type"] == "text":
                    full_response += chunk["content"]
                    yield chunk

                elif chunk["type"] == "tool_call":
                    tool_calls_received = chunk["tool_calls"]

                elif chunk["type"] == "done":
                    model_used = chunk.get("model", "")

            # If no tool calls, we're done
            if not tool_calls_received:
                break

            # Execute tool calls
            # Add assistant message with tool calls to context
            messages.append(
                {
                    "role": "assistant",
                    "content": full_response or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": tc["function"],
                        }
                        for tc in tool_calls_received
                    ],
                }
            )
            full_response = ""  # Reset for next LLM call

            recent_tool_names: list[str] = []
            for tc in tool_calls_received:
                name = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError:
                    args = {}

                # Security: validate tool call
                block_reason = self.validator.validate_tool_call(
                    name, args, trigger_source="USER", recent_tools=recent_tool_names
                )
                if block_reason:
                    log.warning("tool_call_blocked", tool=name, reason=block_reason)
                    result_str = f"Blocked: {block_reason}"
                    yield {"type": "tool_result", "name": name, "result": result_str}
                    messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": result_str}
                    )
                    continue

                # Rate limit check
                if not self.rate_limiter.check(name):
                    result_str = f"Rate limited: tool '{name}' called too frequently."
                    yield {"type": "tool_result", "name": name, "result": result_str}
                    messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": result_str}
                    )
                    continue

                yield {"type": "tool_use", "name": name, "arguments": args}

                # Execute tool
                if name in self.tools._tools:
                    result = await self.tools.execute(name, args)
                else:
                    result = await self.mcp.call_tool(name, args)
                result_str = str(result)
                recent_tool_names.append(name)

                # Wrap external content (web search, email reads) for isolation
                if name in ("web_search", "browse_webpage", "gmail_read", "gmail_search"):
                    result_str = wrap_external_content(result_str)

                yield {"type": "tool_result", "name": name, "result": result_str}

                # Track for stats
                from src.assistant.api.routes.stats import track_tool_call

                track_tool_call(name)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result_str,
                    }
                )

        # 7. Store in working memory + archive to SQLite for persistence
        await self.working.add_message(conversation_id, {"role": "user", "content": user_message})
        if full_response:
            await self.working.add_message(
                conversation_id, {"role": "assistant", "content": full_response}
            )

        # Archive to long-term storage (survives past Redis TTL)
        try:
            self.long_term.store_message(0, "user", user_message)
            if full_response:
                self.long_term.store_message(0, "assistant", full_response)
        except Exception:
            pass  # Archive is best-effort

        # 8. Background: extract and store long-term memories (prevent GC)
        task = asyncio.create_task(self._extract_memories(user_message, full_response))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

        yield {
            "type": "done",
            "model": model_used,
            "conversation_id": conversation_id,
        }

    async def _extract_memories(self, user_message: str, assistant_message: str) -> None:
        """Extract important personal facts from conversation for long-term storage."""
        if not assistant_message or len(user_message) < 15:
            return  # Skip trivial exchanges

        try:
            prompt = MEMORY_EXTRACTION_PROMPT.format(
                user_message=user_message,
                assistant_message=assistant_message,
            )
            result = await self.llm.complete(
                messages=[{"role": "user", "content": prompt}],
                model=f"ollama/{settings.ollama_chat_model}",  # Use local model to save cloud quota
                temperature=0.1,
                max_tokens=300,
            )

            content = result.get("content", "").strip()
            # Try to extract JSON from the response
            if content.startswith("["):
                memories = json.loads(content)
            elif "[" in content:
                start = content.index("[")
                end = content.rindex("]") + 1
                memories = json.loads(content[start:end])
            else:
                return

            for mem in memories:
                if not isinstance(mem, dict) or "content" not in mem:
                    continue
                mem_content = mem["content"].strip()
                # Skip too-short or too-generic memories
                if len(mem_content) < 10:
                    continue
                # Privacy: filter out credentials
                from src.assistant.core.privacy import filter_for_memory

                mem_content = filter_for_memory(mem_content)
                if mem_content is None:
                    log.debug("memory_blocked_credential", original=mem["content"][:30])
                    continue
                # Check for near-duplicate before storing
                existing = await self.long_term.search(mem_content, limit=1)
                if existing and _is_duplicate(mem_content, existing[0].content):
                    log.debug("memory_skipped_duplicate", content=mem_content[:50])
                    continue
                await self.long_term.store(
                    content=mem_content,
                    category=mem.get("category", "fact"),
                    importance=float(mem.get("importance", 0.5)),
                )
                log.info("memory_extracted", content=mem_content[:50])

        except Exception as e:
            log.warning("memory_extraction_failed", error=str(e))


def _is_duplicate(new: str, existing: str) -> bool:
    """Check if two memory strings are near-duplicates."""
    new_lower = new.lower().strip()
    existing_lower = existing.lower().strip()
    # Exact match
    if new_lower == existing_lower:
        return True
    # One contains the other
    if new_lower in existing_lower or existing_lower in new_lower:
        return True
    # Simple word overlap ratio
    new_words = set(new_lower.split())
    existing_words = set(existing_lower.split())
    if not new_words or not existing_words:
        return False
    overlap = len(new_words & existing_words)
    ratio = overlap / max(len(new_words), len(existing_words))
    return ratio > 0.8
