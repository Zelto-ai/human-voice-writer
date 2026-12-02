"""LinkedIn data export: messages.csv (DMs) and Shares.csv (posts).

Also accepts JSON dumps from a browser tool: [{"from": "...", "to": "...", "date": "...",
"text": "...", "conversation_id": "..."}] or posts [{"text": "...", "date": "..."}].
"""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime
from pathlib import Path

from .common import Message, strip_html, to_ts


def _date(s: str) -> float:
    s = (s or "").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S %Z", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%m/%d/%y, %I:%M %p", "%Y-%m-%d"):
        try:
            return to_ts(datetime.strptime(s, fmt))
        except ValueError:
            pass
    try:
        return to_ts(datetime.fromisoformat(s.replace("Z", "+00:00")))
    except Exception:
        return 0.0


def _rows(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = text.splitlines(keepends=True)
    # Some exports start with a "Notes:" preamble; find the real header.
    start = 0
    for i, l in enumerate(lines[:20]):
        up = l.upper()
        if "CONVERSATION ID" in up or "SHARECOMMENTARY" in up or ("FROM" in up and "CONTENT" in up):
            start = i
            break
    return list(csv.DictReader(io.StringIO("".join(lines[start:]))))


def _get(row: dict, *keys: str) -> str:
    low = {k.strip().lower(): v for k, v in row.items() if k}
    for k in keys:
        v = low.get(k.lower())
        if v:
            return v
    return ""


def parse_messages_csv(path: Path) -> list[Message]:
    out = []
    for row in _rows(path):
        text = strip_html(_get(row, "CONTENT")).strip()
        if not text:
            continue
        frm = _get(row, "FROM").strip()
        to = _get(row, "TO").strip()
        out.append(Message(
            source="linkedin", channel="linkedin",
            thread=_get(row, "CONVERSATION ID") or f"{frm}|{to}",
            sender=frm, text=text, ts=_date(_get(row, "DATE")),
            names=[n.strip() for n in (frm + "," + to).split(",") if n.strip()],
        ))
    return out


def parse_shares_csv(path: Path) -> list[Message]:
    out = []
    for row in _rows(path):
        text = strip_html(_get(row, "ShareCommentary")).replace('""', '"').strip()
        if text:
            out.append(Message("linkedin", "linkedin_post", "posts", "me", text, _date(_get(row, "Date")), True))
    return out


def parse_json(path: Path) -> list[Message]:
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = data.get("messages") or data.get("posts") or [data]
    out = []
    for r in data:
        text = strip_html(str(r.get("text") or r.get("content") or r.get("body") or "")).strip()
        if not text:
            continue
        frm = str(r.get("from") or r.get("sender") or "")
        is_post = not frm and not r.get("to")
        out.append(Message(
            source="linkedin", channel="linkedin_post" if is_post else "linkedin",
            thread=str(r.get("conversation_id") or r.get("thread") or ("posts" if is_post else frm)),
            sender=frm or "me", text=text, ts=_date(str(r.get("date") or r.get("timestamp") or "")),
            is_user=True if is_post else (r.get("is_me") if "is_me" in r else None),
            names=[n for n in (frm, str(r.get("to") or "")) if n],
        ))
    return out


def parse(path: Path) -> list[Message]:
    if path.suffix.lower() == ".json":
        return parse_json(path)
    head = path.read_text(encoding="utf-8-sig", errors="replace")[:2000].upper()
    if "SHARECOMMENTARY" in head:
        return parse_shares_csv(path)
    if "CONTENT" in head and "FROM" in head:
        return parse_messages_csv(path)
    return []
