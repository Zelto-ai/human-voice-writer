"""Slack: workspace export (channel folders with daily JSON files) or connector dumps.

Each message: {"user": "U123", "user_name"/"user_profile": {...}, "text": "...", "ts": "1700000000.0001",
"thread_ts": "...", "channel": "..."}. Agent dumps may add "is_me": true.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .common import Message

SKIP_SUBTYPES = {"channel_join", "channel_leave", "bot_message", "channel_topic", "channel_purpose",
                 "channel_name", "pinned_item", "tombstone", "joiner_notification_for_inviter"}


def clean_markup(text: str, users: dict[str, str]) -> str:
    text = re.sub(r"<@(\w+)(?:\|([^>]+))?>", lambda m: m.group(2) or users.get(m.group(1), "@" + m.group(1)), text)
    text = re.sub(r"<#\w+\|([^>]+)>", r"#\1", text)
    text = re.sub(r"<(https?://[^|>]+)\|([^>]+)>", r"\2 (\1)", text)
    text = re.sub(r"<(https?://[^>]+)>", r"\1", text)
    text = re.sub(r"<mailto:([^|>]+)\|[^>]+>", r"\1", text)
    text = re.sub(r"<!(here|channel|everyone)>", r"@\1", text)
    return text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").strip()


def _records(path: Path) -> list[dict]:
    data = json.loads(path.read_text(errors="replace"))
    if isinstance(data, dict):
        data = data.get("messages") or data.get("items") or []
    return [r for r in data if isinstance(r, dict)]


def parse(path: Path) -> list[Message]:
    recs = _records(path)
    users: dict[str, str] = {}
    for r in recs:
        prof = r.get("user_profile") or {}
        name = prof.get("real_name") or prof.get("display_name") or r.get("user_name") or r.get("username")
        if r.get("user") and name:
            users[r["user"]] = name
    channel_name = path.parent.name if path.parent.name not in ("slack", "raw") else path.stem
    out = []
    for r in recs:
        if r.get("subtype") in SKIP_SUBTYPES or r.get("bot_id"):
            continue
        text = clean_markup(str(r.get("text") or ""), users)
        if not text:
            continue
        uid = r.get("user") or r.get("user_id") or r.get("user_name") or ""
        name = users.get(uid, r.get("user_name") or uid)
        try:
            ts = float(r.get("ts") or 0)
        except (TypeError, ValueError):
            ts = 0.0
        thread = f"{r.get('channel') or channel_name}:{r.get('thread_ts') or 'main'}"
        is_user = r.get("is_me") if "is_me" in r else None
        out.append(Message("slack", "slack", thread, str(uid), text, ts, is_user,
                           names=[name] if name and name != uid else []))
    # store display names too, so user matching by name works
    for m in out:
        if m.names:
            m.sender = f"{m.sender} {m.names[0]}"
    return out
