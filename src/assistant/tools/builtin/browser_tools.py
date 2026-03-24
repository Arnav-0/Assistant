"""Browser and desktop tools registered into the agent's tool registry."""

from __future__ import annotations

from src.assistant.tools.registry import ToolRegistry

# Shared browser instance
_browser_agent = None


async def _get_browser():
    global _browser_agent
    if _browser_agent is None:
        try:
            from src.assistant.computer.browser import BrowserAgent

            _browser_agent = BrowserAgent(headless=True)
            await _browser_agent.start()
        except ImportError:
            return None
    return _browser_agent


def register(registry: ToolRegistry) -> None:
    """Register browser and desktop tools."""

    @registry.tool(
        name="browse_webpage",
        description="Fetch and extract the text content from a webpage URL. Use this to read articles, documentation, or any web page. The URL must be from an allowed domain.",
    )
    async def browse_webpage(url: str) -> str:
        browser = await _get_browser()
        if not browser:
            return (
                "Error: Browser dependencies not installed. Install with: uv sync --extra browser"
            )
        return await browser.get_text(url)

    @registry.tool(
        name="get_webpage_links",
        description="Get all links from a webpage URL. Useful for finding related pages or resources.",
    )
    async def get_webpage_links(url: str) -> str:
        browser = await _get_browser()
        if not browser:
            return "Error: Browser dependencies not installed."
        return await browser.get_links(url)

    @registry.tool(
        name="screenshot_webpage",
        description="Take a screenshot of a webpage and save it. Returns the file path of the screenshot.",
    )
    async def screenshot_webpage(url: str) -> str:
        browser = await _get_browser()
        if not browser:
            return "Error: Browser dependencies not installed."
        try:
            import time
            from src.assistant.config import settings

            path = str(settings.data_dir / f"screenshot_{int(time.time())}.png")
            await browser.navigate(url)
            png_bytes = await browser.screenshot()
            with open(path, "wb") as f:
                f.write(png_bytes)
            return f"Screenshot saved: {path} ({len(png_bytes)} bytes)"
        except Exception as e:
            return f"Error: {e}"

    @registry.tool(
        name="take_desktop_screenshot",
        description="Capture a screenshot of the entire desktop screen. Returns the file path.",
    )
    async def take_desktop_screenshot() -> str:
        try:
            from src.assistant.computer.desktop import take_screenshot

            result = await take_screenshot()
            return str(result)
        except ImportError:
            return "Error: Desktop tools not available."

    @registry.tool(
        name="list_running_apps",
        description="List all currently running applications on the computer.",
    )
    async def list_running_apps_tool() -> str:
        try:
            from src.assistant.computer.desktop import list_running_apps

            return await list_running_apps()
        except ImportError:
            return "Error: Desktop tools not available."
