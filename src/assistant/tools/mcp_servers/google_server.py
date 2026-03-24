"""Custom MCP server: Google Gmail + Calendar integration.

Setup:
1. Go to https://console.cloud.google.com
2. Create a project, enable Gmail API and Calendar API
3. Create OAuth2 credentials (Desktop app type)
4. Download credentials.json to data/google/credentials.json
5. Run this server — it will prompt for browser auth on first use
6. Token is cached in data/google/token.json
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastmcp import FastMCP

mcp = FastMCP("google-workspace")

# Paths for credentials
_DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "google"
_CREDENTIALS_FILE = _DATA_DIR / "credentials.json"
_TOKEN_FILE = _DATA_DIR / "token.json"

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/calendar.events",
]


def _get_google_creds():
    """Get or refresh Google OAuth2 credentials."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = None
    if _TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(_TOKEN_FILE), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not _CREDENTIALS_FILE.exists():
                return None
            flow = InstalledAppFlow.from_client_secrets_file(str(_CREDENTIALS_FILE), SCOPES)
            creds = flow.run_local_server(port=0)

        _TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        _TOKEN_FILE.write_text(creds.to_json())

    return creds


def _get_gmail_service():
    from googleapiclient.discovery import build

    creds = _get_google_creds()
    if not creds:
        raise RuntimeError("Google credentials not configured. See setup instructions.")
    return build("gmail", "v1", credentials=creds)


def _get_calendar_service():
    from googleapiclient.discovery import build

    creds = _get_google_creds()
    if not creds:
        raise RuntimeError("Google credentials not configured. See setup instructions.")
    return build("calendar", "v3", credentials=creds)


# ── Gmail Tools ──


@mcp.tool()
def gmail_search(query: str, max_results: int = 10) -> str:
    """Search Gmail inbox. Uses Gmail search syntax (e.g., 'from:boss subject:urgent', 'is:unread')."""
    try:
        service = _get_gmail_service()
        results = (
            service.users().messages().list(userId="me", q=query, maxResults=max_results).execute()
        )

        messages = results.get("messages", [])
        if not messages:
            return "No emails found matching your query."

        output = []
        for msg_info in messages:
            msg = (
                service.users()
                .messages()
                .get(
                    userId="me",
                    id=msg_info["id"],
                    format="metadata",
                    metadataHeaders=["Subject", "From", "Date"],
                )
                .execute()
            )

            headers = {h["name"]: h["value"] for h in msg.get("payload", {}).get("headers", [])}
            output.append(
                f"- **{headers.get('Subject', 'No Subject')}**\n"
                f"  From: {headers.get('From', 'Unknown')}\n"
                f"  Date: {headers.get('Date', 'Unknown')}\n"
                f"  ID: {msg_info['id']}"
            )

        return "\n\n".join(output)
    except Exception as e:
        return f"Error searching Gmail: {e}"


@mcp.tool()
def gmail_read(message_id: str) -> str:
    """Read a specific email by its message ID."""
    try:
        service = _get_gmail_service()
        msg = service.users().messages().get(userId="me", id=message_id, format="full").execute()

        headers = {h["name"]: h["value"] for h in msg.get("payload", {}).get("headers", [])}

        # Extract body
        body = ""
        payload = msg.get("payload", {})
        if "parts" in payload:
            for part in payload["parts"]:
                if part.get("mimeType") == "text/plain":
                    import base64

                    body = base64.urlsafe_b64decode(part["body"]["data"]).decode(
                        "utf-8", errors="replace"
                    )
                    break
        elif payload.get("body", {}).get("data"):
            import base64

            body = base64.urlsafe_b64decode(payload["body"]["data"]).decode(
                "utf-8", errors="replace"
            )

        return (
            f"Subject: {headers.get('Subject', 'No Subject')}\n"
            f"From: {headers.get('From', 'Unknown')}\n"
            f"Date: {headers.get('Date', 'Unknown')}\n"
            f"To: {headers.get('To', 'Unknown')}\n\n"
            f"{body[:5000]}"
        )
    except Exception as e:
        return f"Error reading email: {e}"


@mcp.tool()
def gmail_send(to: str, subject: str, body: str) -> str:
    """Send an email. IMPORTANT: Always confirm with the user before calling this."""
    try:
        import base64
        from email.mime.text import MIMEText

        service = _get_gmail_service()
        message = MIMEText(body)
        message["to"] = to
        message["subject"] = subject

        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        service.users().messages().send(userId="me", body={"raw": raw}).execute()

        return f"Email sent to {to} with subject: {subject}"
    except Exception as e:
        return f"Error sending email: {e}"


# ── Calendar Tools ──


@mcp.tool()
def calendar_today() -> str:
    """Get today's calendar events."""
    return _get_events(days=1)


@mcp.tool()
def calendar_upcoming(days: int = 7) -> str:
    """Get upcoming calendar events for the next N days."""
    return _get_events(days=days)


def _get_events(days: int = 1) -> str:
    try:
        service = _get_calendar_service()
        now = datetime.now(timezone.utc)
        time_min = now.isoformat() + "Z"
        time_max = (now + timedelta(days=days)).isoformat() + "Z"

        events_result = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=time_min,
                timeMax=time_max,
                maxResults=20,
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )

        events = events_result.get("items", [])
        if not events:
            return f"No events in the next {days} day(s)."

        output = []
        for event in events:
            start = event["start"].get("dateTime", event["start"].get("date"))
            end = event["end"].get("dateTime", event["end"].get("date"))
            summary = event.get("summary", "Untitled")
            location = event.get("location", "")

            line = f"- **{summary}**\n  {start} → {end}"
            if location:
                line += f"\n  Location: {location}"
            output.append(line)

        return "\n\n".join(output)
    except Exception as e:
        return f"Error fetching calendar: {e}"


@mcp.tool()
def calendar_create(
    summary: str, start_time: str, end_time: str, description: str = "", location: str = ""
) -> str:
    """Create a calendar event. Times should be in ISO format (e.g., '2026-03-25T14:00:00'). IMPORTANT: Always confirm with the user before calling this."""
    try:
        service = _get_calendar_service()
        event = {
            "summary": summary,
            "start": {"dateTime": start_time, "timeZone": "America/Los_Angeles"},
            "end": {"dateTime": end_time, "timeZone": "America/Los_Angeles"},
        }
        if description:
            event["description"] = description
        if location:
            event["location"] = location

        created = service.events().insert(calendarId="primary", body=event).execute()
        return f"Event created: {summary} ({start_time} → {end_time})\nLink: {created.get('htmlLink', '')}"
    except Exception as e:
        return f"Error creating event: {e}"


if __name__ == "__main__":
    mcp.run()
