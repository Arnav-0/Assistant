"""Rich terminal chat client for the assistant."""

from __future__ import annotations

import asyncio
import json
import sys

import httpx
from rich.console import Console
from rich.panel import Panel

BASE_URL = "http://localhost:8100"
console = Console()


async def stream_chat(message: str, conversation_id: str | None = None) -> tuple[str, str]:
    """Send a message and stream the response."""
    payload = {"message": message}
    if conversation_id:
        payload["conversation_id"] = conversation_id

    full_response = ""
    conv_id = conversation_id or ""
    model_used = ""

    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", f"{BASE_URL}/chat/stream", json=payload) as response:
            response.raise_for_status()

            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if chunk["type"] == "text":
                    full_response += chunk["content"]
                    sys.stdout.write(chunk["content"])
                    sys.stdout.flush()

                elif chunk["type"] == "tool_use":
                    console.print(
                        f"\n  [dim]Using tool:[/dim] [cyan]{chunk['name']}[/cyan]"
                        f"({json.dumps(chunk.get('arguments', {}), indent=None)[:80]})",
                    )

                elif chunk["type"] == "tool_result":
                    result_preview = chunk.get("result", "")[:200]
                    console.print(f"  [dim]Result:[/dim] {result_preview}")
                    console.print()

                elif chunk["type"] == "done":
                    conv_id = chunk.get("conversation_id", conv_id)
                    model_used = chunk.get("model", "")

    return conv_id, model_used


async def voice_mode() -> None:
    """Run voice mode: push-to-talk via spacebar."""
    console.print(
        Panel.fit(
            "[bold blue]Jarvis[/bold blue] Voice Mode\n"
            "[dim]Press Enter to speak, Ctrl+C to exit.[/dim]\n"
            "[dim]Type '/text' to switch to text mode.[/dim]",
            border_style="blue",
        )
    )

    # Start voice pipeline via API
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{BASE_URL}/voice/start", json={"mode": "push_to_talk"})
            if resp.status_code != 200:
                console.print(f"[red]Failed to start voice: {resp.text}[/red]")
                return
            console.print("[dim]Voice pipeline started.[/dim]\n")
    except Exception as e:
        console.print(f"[red]Voice not available: {e}[/red]")
        console.print(
            "[dim]Make sure voice dependencies are installed: uv sync --extra voice[/dim]\n"
        )
        return

    try:
        while True:
            try:
                cmd = console.input(
                    "[bold green]Press Enter to speak[/bold green] (or /text to switch): "
                ).strip()
            except (KeyboardInterrupt, EOFError):
                break

            if cmd.lower() == "/text":
                break

            console.print("[yellow]Listening...[/yellow]")
            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    resp = await client.post(f"{BASE_URL}/voice/listen")
                    data = resp.json()
                    response_text = data.get("response", "")
                    if response_text:
                        console.print(f"[bold blue]Jarvis:[/bold blue] {response_text}\n")
                    else:
                        console.print("[dim]No speech detected.[/dim]\n")
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]\n")
    finally:
        # Stop voice pipeline
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(f"{BASE_URL}/voice/stop")
        except Exception:
            pass


async def main() -> None:
    console.print(
        Panel.fit(
            "[bold blue]Jarvis[/bold blue] Personal Assistant\n"
            "[dim]Type your message and press Enter. Commands:[/dim]\n"
            "[dim]  /voice  - Switch to voice mode[/dim]\n"
            "[dim]  /new    - New conversation[/dim]\n"
            "[dim]  /memories - List saved memories[/dim]\n"
            "[dim]  quit    - Exit[/dim]",
            border_style="blue",
        )
    )

    # Check if server is running
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{BASE_URL}/health")
            health = resp.json()
            status = health.get("status", "unknown")
            console.print(f"[dim]Server status: {status}[/dim]\n")
    except Exception:
        console.print("[red]Error: Server is not running. Start it with 'make dev'[/red]")
        return

    conversation_id: str | None = None

    while True:
        try:
            user_input = console.input("[bold green]You:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "/quit"):
            console.print("[dim]Goodbye![/dim]")
            break

        if user_input.lower() == "/voice":
            await voice_mode()
            continue

        if user_input.lower() == "/new":
            conversation_id = None
            console.print("[dim]Started new conversation.[/dim]\n")
            continue

        if user_input.lower() == "/memories":
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.get(f"{BASE_URL}/memory/all?limit=10")
                    data = resp.json()
                    memories = data.get("memories", [])
                    if not memories:
                        console.print("[dim]No memories stored yet.[/dim]\n")
                    else:
                        for m in memories:
                            console.print(
                                f"  [{m['category']}] {m['content']} "
                                f"[dim](importance: {m['importance']})[/dim]"
                            )
                        console.print()
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]\n")
            continue

        # Send message
        console.print("[bold blue]Jarvis:[/bold blue] ", end="")
        try:
            conversation_id, model = await stream_chat(user_input, conversation_id)
            console.print()
            if model:
                console.print(f"[dim]({model})[/dim]\n")
            else:
                console.print()
        except httpx.ConnectError:
            console.print("[red]Connection lost. Is the server running?[/red]\n")
        except Exception as e:
            console.print(f"\n[red]Error: {e}[/red]\n")


if __name__ == "__main__":
    asyncio.run(main())
