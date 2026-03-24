"""Browser control API endpoints."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/browser")


@router.get("/allowlist")
async def get_allowlist() -> dict:
    """Get the current domain allowlist."""
    from src.assistant.computer.safety import DEFAULT_ALLOWED_DOMAINS

    return {"domains": sorted(DEFAULT_ALLOWED_DOMAINS)}


@router.post("/allowlist")
async def add_to_allowlist(domain: str) -> dict:
    """Add a domain to the browser allowlist."""
    from src.assistant.tools.builtin.browser_tools import _get_browser

    browser = await _get_browser()
    if browser:
        browser.safety.add_domain(domain)
    # Also add to the default set for new instances
    from src.assistant.computer.safety import DEFAULT_ALLOWED_DOMAINS

    DEFAULT_ALLOWED_DOMAINS.add(domain.lower())
    return {"status": "added", "domain": domain}


@router.delete("/allowlist")
async def remove_from_allowlist(domain: str) -> dict:
    """Remove a domain from the browser allowlist."""
    from src.assistant.tools.builtin.browser_tools import _get_browser

    browser = await _get_browser()
    if browser:
        browser.safety.remove_domain(domain)
    from src.assistant.computer.safety import DEFAULT_ALLOWED_DOMAINS

    DEFAULT_ALLOWED_DOMAINS.discard(domain.lower())
    return {"status": "removed", "domain": domain}
