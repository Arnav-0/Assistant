"""Browser agent: Playwright-based web browsing with safety controls."""

from __future__ import annotations


import structlog

from src.assistant.computer.safety import SafetyGate

log = structlog.get_logger()


class BrowserAgent:
    """Controlled browser for web tasks: fetch pages, extract content, take screenshots."""

    def __init__(self, headless: bool = True, safety: SafetyGate | None = None) -> None:
        self.headless = headless
        self.safety = safety or SafetyGate()
        self._pw = None
        self._browser = None
        self._context = None
        self._page = None

    async def start(self) -> None:
        """Launch the browser."""
        from playwright.async_api import async_playwright

        self._pw = await async_playwright().start()
        try:
            self._browser = await self._pw.chromium.launch(headless=self.headless)
            self._context = await self._browser.new_context(
                viewport={"width": 1280, "height": 720},
                user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            )
            self._page = await self._context.new_page()
            log.info("browser_started", headless=self.headless)
        except Exception:
            await self._pw.stop()
            self._pw = None
            raise

    async def stop(self) -> None:
        """Close the browser and all resources."""
        try:
            if self._context:
                await self._context.close()
            if self._browser:
                await self._browser.close()
            if self._pw:
                await self._pw.stop()
        except Exception as e:
            log.debug("browser_stop_error", error=str(e))
        finally:
            self._pw = None
            self._browser = None
            self._context = None
            self._page = None
        log.info("browser_stopped")

    async def _ensure_started(self) -> None:
        if not self._page:
            await self.start()

    async def navigate(self, url: str) -> str:
        """Navigate to a URL and return the page title."""
        block_reason = self.safety.check_url(url)
        if block_reason:
            return f"Blocked: {block_reason}"

        await self._ensure_started()
        try:
            await self._page.goto(url, timeout=30000, wait_until="domcontentloaded")
            title = await self._page.title()
            log.info("browser_navigated", url=url, title=title)
            return f"Navigated to: {title} ({url})"
        except Exception as e:
            return f"Error navigating to {url}: {e}"

    async def get_text(self, url: str | None = None) -> str:
        """Get the visible text content of the current page or a URL."""
        if url:
            nav_result = await self.navigate(url)
            if nav_result.startswith("Blocked:") or nav_result.startswith("Error"):
                return nav_result

        await self._ensure_started()
        try:
            # Extract meaningful text, skip scripts/styles
            text = await self._page.evaluate("""
                () => {
                    const elements = document.querySelectorAll('body *');
                    const texts = [];
                    for (const el of elements) {
                        const tag = el.tagName.toLowerCase();
                        if (['script', 'style', 'noscript', 'svg', 'path'].includes(tag)) continue;
                        if (el.offsetParent === null && tag !== 'body') continue;
                        const t = el.innerText || el.textContent || '';
                        if (t.trim().length > 0) texts.push(t.trim());
                    }
                    // Deduplicate (child text appears in parent too)
                    const unique = [...new Set(texts)];
                    return unique.join('\\n').substring(0, 10000);
                }
            """)
            return text or "(empty page)"
        except Exception as e:
            return f"Error extracting text: {e}"

    async def get_links(self, url: str | None = None) -> str:
        """Get all links from the current page or a URL."""
        if url:
            nav_result = await self.navigate(url)
            if nav_result.startswith("Blocked:") or nav_result.startswith("Error"):
                return nav_result

        await self._ensure_started()
        try:
            links = await self._page.evaluate("""
                () => {
                    const anchors = document.querySelectorAll('a[href]');
                    return Array.from(anchors).slice(0, 50).map(a => ({
                        text: (a.innerText || a.textContent || '').trim().substring(0, 100),
                        href: a.href,
                    })).filter(l => l.text && l.href.startsWith('http'));
                }
            """)
            if not links:
                return "No links found on this page."
            return "\n".join(f"- [{link['text']}]({link['href']})" for link in links)
        except Exception as e:
            return f"Error extracting links: {e}"

    async def screenshot(self, url: str | None = None) -> bytes:
        """Take a screenshot of the current page or a URL. Returns PNG bytes."""
        if url:
            await self.navigate(url)

        await self._ensure_started()
        return await self._page.screenshot(type="png", full_page=False)

    async def search_and_extract(self, query: str) -> str:
        """Search Google and extract results."""
        from urllib.parse import quote_plus

        search_url = f"https://www.google.com/search?q={quote_plus(query)}"
        block = self.safety.check_url(search_url)
        if block:
            return f"Blocked: {block}"

        await self._ensure_started()
        try:
            await self._page.goto(search_url, timeout=30000, wait_until="domcontentloaded")
            await self._page.wait_for_timeout(2000)

            results = await self._page.evaluate("""
                () => {
                    const items = document.querySelectorAll('div.g, div[data-sokoban-container]');
                    return Array.from(items).slice(0, 5).map(item => {
                        const title = item.querySelector('h3');
                        const link = item.querySelector('a');
                        const snippet = item.querySelector('[data-sncf], .VwiC3b, .st');
                        return {
                            title: title ? title.innerText : '',
                            url: link ? link.href : '',
                            snippet: snippet ? snippet.innerText : '',
                        };
                    }).filter(r => r.title);
                }
            """)

            if not results:
                return f"No search results found for: {query}"

            formatted = []
            for r in results:
                formatted.append(f"**{r['title']}**\n{r['snippet']}\n{r['url']}")
            return "\n\n".join(formatted)
        except Exception as e:
            return f"Error searching: {e}"

    @property
    def current_url(self) -> str:
        if self._page:
            return self._page.url
        return ""
