"""Privacy controller: sensitive content routing, credential filtering, data retention."""

from __future__ import annotations

import re

import structlog

log = structlog.get_logger()

SENSITIVE_KEYWORDS = [
    "password",
    "medical",
    "diagnosis",
    "salary",
    "bank",
    "ssn",
    "social security",
    "credit card",
    "private",
    "secret",
    "confidential",
    "health",
    "prescription",
    "therapy",
    "legal",
    "attorney",
    "tax",
    "debt",
]

CREDENTIAL_PATTERNS = [
    r"(?i)(api[_\s]?key|token|secret|password)\s*[:=]\s*\S+",
    r"sk-[a-zA-Z0-9]{20,}",  # OpenAI-style keys
    r"AIza[a-zA-Z0-9_\-]{35}",  # Google API keys
    r"gsk_[a-zA-Z0-9]{20,}",  # Groq keys
    r"\b\d{3}-\d{2}-\d{4}\b",  # SSN pattern
    r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",  # Credit card
    r"ghp_[a-zA-Z0-9]{36}",  # GitHub tokens
    r"Bearer\s+[a-zA-Z0-9\-._~+/]+=*",  # Bearer tokens
]


def should_route_local(message: str) -> bool:
    """Return True if message contains sensitive content that should stay local."""
    message_lower = message.lower()
    return any(kw in message_lower for kw in SENSITIVE_KEYWORDS)


def filter_for_memory(text: str) -> str | None:
    """Filter text before storing in memory. Returns None if it contains credentials."""
    for pattern in CREDENTIAL_PATTERNS:
        if re.search(pattern, text):
            log.warning("credential_blocked_from_memory", pattern=pattern[:30])
            return None
    return text


def redact_credentials(text: str) -> str:
    """Redact credentials from text for logging/display."""
    result = text
    for pattern in CREDENTIAL_PATTERNS:
        result = re.sub(pattern, "[REDACTED]", result)
    return result


def get_routing_label(model: str) -> dict:
    """Return human-readable routing info for the UI."""
    if model.startswith("ollama/"):
        return {"local": True, "label": "Processed locally"}
    elif model.startswith("groq/"):
        return {"local": False, "label": "Sent to Groq"}
    elif model.startswith("gemini/"):
        return {"local": False, "label": "Sent to Google"}
    return {"local": False, "label": "Sent to cloud"}
