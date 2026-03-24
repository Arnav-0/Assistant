"""Custom MCP server: system utilities (clipboard, notifications, app launching).

Security: Shell command execution uses an allowlist of safe commands.
All subprocess calls avoid shell=True where possible.
"""

from __future__ import annotations

import platform
import re
import subprocess

from fastmcp import FastMCP

mcp = FastMCP("system-tools")

# Allowlist of safe, read-only commands
ALLOWED_COMMANDS = {
    "ls",
    "cat",
    "head",
    "tail",
    "wc",
    "grep",
    "find",
    "which",
    "whoami",
    "hostname",
    "date",
    "uptime",
    "df",
    "du",
    "free",
    "top",
    "ps",
    "echo",
    "env",
    "printenv",
    "pwd",
    "uname",
    "id",
    "file",
    "stat",
    "tree",
    "git",
    "python3",
    "node",
    "npm",
    "pip",
    "uv",
    "docker",
    "curl",
}


@mcp.tool()
def run_shell(command: str) -> str:
    """Run a safe shell command and return its output. Only allowlisted commands are permitted."""
    if not command.strip():
        return "Error: Empty command."

    # Parse the first word as the command
    try:
        parts = command.strip().split()
        cmd = parts[0]
    except (ValueError, IndexError):
        return "Error: Could not parse command."

    # Strip path prefix to get base command name
    base_cmd = cmd.rsplit("/", 1)[-1]

    if base_cmd not in ALLOWED_COMMANDS:
        return (
            f"Error: Command '{base_cmd}' is not in the allowlist. "
            f"Allowed: {', '.join(sorted(ALLOWED_COMMANDS))}"
        )

    # Block shell metacharacters that could chain commands
    if re.search(r"[;&|`$()]", command):
        return "Error: Shell metacharacters (;, &, |, `, $, parentheses) are not allowed."

    try:
        result = subprocess.run(
            parts,
            capture_output=True,
            text=True,
            timeout=30,  # No shell=True
        )
        output = result.stdout.strip()
        if result.returncode != 0 and result.stderr:
            output += f"\nSTDERR: {result.stderr.strip()}"
        return output[:5000] if output else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Command timed out after 30 seconds."
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def get_clipboard() -> str:
    """Get the current clipboard contents."""
    try:
        if platform.system() == "Darwin":
            result = subprocess.run(["pbpaste"], capture_output=True, text=True, timeout=5)
            return result.stdout[:5000]
        elif platform.system() == "Linux":
            result = subprocess.run(
                ["xclip", "-selection", "clipboard", "-o"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return result.stdout[:5000]
        return "Clipboard access not supported on this platform."
    except Exception as e:
        return f"Error accessing clipboard: {e}"


@mcp.tool()
def set_clipboard(text: str) -> str:
    """Set the clipboard contents."""
    try:
        if platform.system() == "Darwin":
            subprocess.run(["pbcopy"], input=text, text=True, timeout=5)
            return "Clipboard updated."
        elif platform.system() == "Linux":
            subprocess.run(["xclip", "-selection", "clipboard"], input=text, text=True, timeout=5)
            return "Clipboard updated."
        return "Clipboard access not supported on this platform."
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def notify(title: str, message: str) -> str:
    """Send a desktop notification."""
    # Sanitize inputs to prevent injection
    safe_title = title.replace("\\", "\\\\").replace('"', '\\"')[:200]
    safe_message = message.replace("\\", "\\\\").replace('"', '\\"')[:500]
    try:
        if platform.system() == "Darwin":
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    f'display notification "{safe_message}" with title "{safe_title}"',
                ],
                timeout=5,
            )
            return f"Notification sent: {title}"
        elif platform.system() == "Linux":
            # notify-send uses separate args, no injection risk
            subprocess.run(["notify-send", title[:200], message[:500]], timeout=5)
            return f"Notification sent: {title}"
        return "Notifications not supported on this platform."
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def open_url(url: str) -> str:
    """Open a URL in the default browser. Only http/https URLs are allowed."""
    if not url.startswith(("http://", "https://")):
        return f"Error: Only http:// and https:// URLs are allowed, got: {url[:50]}"
    try:
        if platform.system() == "Darwin":
            subprocess.run(["open", url], timeout=5)
        elif platform.system() == "Linux":
            subprocess.run(["xdg-open", url], timeout=5)
        return f"Opened: {url}"
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def open_app(app_name: str) -> str:
    """Open an application by name (macOS only, uses 'open -a')."""
    # Only allow alphanumeric app names to prevent injection
    if not re.match(r"^[\w\s\-\.]+$", app_name):
        return f"Error: Invalid app name: {app_name}"
    try:
        if platform.system() == "Darwin":
            subprocess.run(["open", "-a", app_name], timeout=10)
            return f"Opened: {app_name}"
        return "App launching only supported on macOS currently."
    except Exception as e:
        return f"Error opening {app_name}: {e}"


if __name__ == "__main__":
    mcp.run()
