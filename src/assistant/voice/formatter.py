"""Voice response formatter: converts LLM text output to speech-friendly text."""

from __future__ import annotations

import re


def format_for_speech(text: str) -> str:
    """Convert LLM markdown/code output to natural spoken text."""
    result = text

    # Remove markdown formatting
    result = re.sub(r"\*\*(.+?)\*\*", r"\1", result)  # **bold** → bold
    result = re.sub(r"\*(.+?)\*", r"\1", result)  # *italic* → italic
    result = re.sub(r"__(.+?)__", r"\1", result)  # __underline__
    result = re.sub(r"~~(.+?)~~", r"\1", result)  # ~~strikethrough~~

    # Remove code blocks
    result = re.sub(r"```[\s\S]*?```", " (code block omitted) ", result)
    result = re.sub(r"`([^`]+)`", r"\1", result)  # `inline code` → inline code

    # Remove markdown headers
    result = re.sub(r"^#{1,6}\s+", "", result, flags=re.MULTILINE)

    # Convert markdown links to just the text
    result = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", result)

    # Remove raw URLs (they're unreadable in speech)
    result = re.sub(r"https?://\S+", "", result)

    # Convert bullet lists to spoken form
    result = re.sub(r"^\s*[-*•]\s+", "  ", result, flags=re.MULTILINE)
    result = re.sub(r"^\s*\d+\.\s+", "  ", result, flags=re.MULTILINE)

    # Convert common abbreviations
    abbreviations = {
        "e.g.": "for example",
        "i.e.": "that is",
        "etc.": "and so on",
        "vs.": "versus",
        "approx.": "approximately",
        "min.": "minutes",
        "max.": "maximum",
        "avg.": "average",
    }
    for abbr, full in abbreviations.items():
        result = result.replace(abbr, full)

    # Expand common units
    result = re.sub(r"(\d+)\s*%", r"\1 percent", result)
    result = re.sub(r"\$(\d+(?:\.\d{2})?)", r"\1 dollars", result)
    result = re.sub(r"(\d+)\s*GB", r"\1 gigabytes", result)
    result = re.sub(r"(\d+)\s*MB", r"\1 megabytes", result)
    result = re.sub(r"(\d+)\s*ms", r"\1 milliseconds", result)

    # Clean up excessive whitespace
    result = re.sub(r"\n{3,}", "\n\n", result)
    result = re.sub(r"  +", " ", result)
    result = result.strip()

    # Remove emoji (TTS handles them poorly)
    result = re.sub(
        r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
        r"\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U0001F900-\U0001F9FF"
        r"\U00002600-\U000026FF\U00002700-\U000027BF]+",
        "",
        result,
    )

    return result.strip()


def truncate_for_speech(text: str, max_sentences: int = 5) -> str:
    """Truncate long responses for voice output, keeping first N sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) <= max_sentences:
        return text
    truncated = " ".join(sentences[:max_sentences])
    remaining = len(sentences) - max_sentences
    truncated += f" I have {remaining} more points. Would you like me to continue?"
    return truncated
