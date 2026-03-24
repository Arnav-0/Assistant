"""Safety controls for computer use: domain allowlists, action confirmation."""

from __future__ import annotations

from urllib.parse import urlparse

import structlog

log = structlog.get_logger()

# Default allowlist — user can extend via config
DEFAULT_ALLOWED_DOMAINS = {
    "google.com",
    "github.com",
    "stackoverflow.com",
    "wikipedia.org",
    "python.org",
    "pypi.org",
    "docs.python.org",
    "reddit.com",
    "news.ycombinator.com",
    "arxiv.org",
    "developer.mozilla.org",
}

# Actions that always require confirmation
CONFIRM_ACTIONS = {
    "form_submit",
    "purchase",
    "send_email",
    "delete",
    "post_comment",
}


class SafetyGate:
    """Safety controls for browser and desktop actions."""

    def __init__(self, allowed_domains: set[str] | None = None) -> None:
        self.allowed_domains = allowed_domains or DEFAULT_ALLOWED_DOMAINS.copy()
        self._pending_confirmations: dict[str, dict] = {}

    def add_domain(self, domain: str) -> None:
        """Add a domain to the allowlist."""
        self.allowed_domains.add(domain.lower())

    def remove_domain(self, domain: str) -> None:
        """Remove a domain from the allowlist."""
        self.allowed_domains.discard(domain.lower())

    def is_url_allowed(self, url: str) -> bool:
        """Check if a URL's domain is in the allowlist."""
        try:
            parsed = urlparse(url)
            hostname = parsed.hostname or ""
            # Check exact match and parent domain
            parts = hostname.lower().split(".")
            for i in range(len(parts)):
                domain = ".".join(parts[i:])
                if domain in self.allowed_domains:
                    return True
            return False
        except Exception:
            return False

    def check_url(self, url: str) -> str | None:
        """Return error message if URL is blocked, None if allowed."""
        if not self.is_url_allowed(url):
            domain = urlparse(url).hostname or url
            return (
                f"Domain '{domain}' is not in the allowlist. "
                f"Allowed domains: {', '.join(sorted(self.allowed_domains))}. "
                f"Add it via the /browser/allowlist endpoint."
            )
        return None
