"""X (Twitter) archive: data/tweets.js (+ direct-messages.js when account.js is present).

Also accepts JSON dumps from a browser tool: [{"text": "...", "created_at": "..."}].
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from .common import Message, to_ts


def load_js(path: Path):
    text = path.read_text(errors="replace")
    text = re.sub(r"^\s*window\.YTD\.[\w.]+\s*=\s*", "", text)
    return json.loads(text)


def _date(s: str) -> float:
    for fmt in ("%a %b %d %H:%M:%S %z %Y", "%Y-%m-%dT%H:%M:%S.%f%z"):
        try:
            return to_ts(datetime.strptime(s, fmt))
        except (ValueError, TypeError):
            pass
    try:
        return to_ts(datetime.fromisoformat(str(s).replace("Z", "+00:00")))
    except Exception:
        return 0.0


def _account_id(folder: Path) -> str | None:
    p = folder / "account.js"
    if p.exists():
        try:
            return load_js(p)[0]["account"]["accountId"]
        except Exception:
            return None
    return None


def parse_tweets(path: Path) -> list[Message]:
    data = load_js(path) if path.suffix == ".js" else json.loads(path.read_text())
    if isinstance(data, dict):
        data = data.get("tweets") or [data]
    out = []
    for item in data:
        t = item.get("tweet", item)
        text = t.get("full_text") or t.get("text") or ""
        if not text or text.startswith("RT @"):
            continue
        text = re.sub(r"https://t\.co/\w+\s*$", "", text).strip()  # trailing media links
        text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        if text:
            out.append(Message("x", "x", "tweets", "me", text, _date(t.get("created_at", "")), True))
    return out


def parse_dms(path: Path) -> list[Message]:
    me = _account_id(path.parent)
    if not me:
        return []
    out = []
    for conv in load_js(path):
        c = conv.get("dmConversation", {})
        for m in c.get("messages", []):
            mc = m.get("messageCreate")
            if not mc or not mc.get("text"):
                continue
            out.append(Message("x", "x_dm", c.get("conversationId", "dm"), mc.get("senderId", ""),
                               mc["text"], _date(mc.get("createdAt", "")), mc.get("senderId") == me))
    return out


def parse(path: Path) -> list[Message]:
    name = path.name.lower()
    if name.startswith("direct-messages") and not name.startswith("direct-messages-group"):
        return parse_dms(path)
    if name.startswith(("tweets", "tweet", "note-tweet")) or path.suffix == ".json":
        return parse_tweets(path)
    return []
