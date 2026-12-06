"""The words authored by a message sender, excluding embedded reply material."""
import json


def authored_text(message):
    text = message.get("text", "")
    if not isinstance(text, str):
        return ""
    try:
        structured = json.loads(text)
    except ValueError:
        return text
    if isinstance(structured, dict):
        own = structured.get("text")
        return own if isinstance(own, str) else ""
    return text
