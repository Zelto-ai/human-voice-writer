"""Gmail / Outlook: mbox (Google Takeout) and JSON dumps from an agent's email connector.

JSON dump format (list, {"messages": [...]}, or JSONL). Keys are matched loosely:
  {"from": "Me <me@x.com>", "to": "...", "subject": "...", "date": "...", "body": "...",
   "thread_id": "...", "labels": ["SENT"]}
`body` may also be `text`, `content`, `snippet` or `html`.
"""
from __future__ import annotations

import json
import mailbox
import re
from email.header import decode_header, make_header
from email.utils import getaddresses, parseaddr, parsedate_to_datetime
from pathlib import Path

from .common import Message, clean_email_body, strip_html, to_ts


def _dec(v) -> str:
    if v is None:
        return ""
    try:
        return str(make_header(decode_header(str(v))))
    except Exception:
        return str(v)


def _body(msg) -> str:
    plain, htm = None, None
    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        if part.get_content_maintype() == "multipart":
            continue
        if part.get("Content-Disposition", "").lower().startswith("attachment"):
            continue
        ctype = part.get_content_type()
        try:
            payload = part.get_payload(decode=True)
            if payload is None:
                continue
            text = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        except Exception:
            continue
        if ctype == "text/plain" and plain is None:
            plain = text
        elif ctype == "text/html" and htm is None:
            htm = text
    if plain:
        return plain
    return strip_html(htm or "")


def _names(*headers: str) -> list[str]:
    out = []
    for name, addr in getaddresses([h for h in headers if h]):
        if name:
            out.append(name)
    return out


def _date(s: str) -> float:
    if not s:
        return 0.0
    try:
        return to_ts(parsedate_to_datetime(s))
    except Exception:
        pass
    try:
        from datetime import datetime
        return to_ts(datetime.fromisoformat(s.replace("Z", "+00:00")))
    except Exception:
        pass
    try:
        v = float(s)
        return v / 1000 if v > 1e11 else v
    except Exception:
        return 0.0


def _is_sent(labels: str | list) -> bool | None:
    if not labels:
        return None
    if isinstance(labels, list):
        labels = ",".join(labels)
    labs = {l.strip().lower() for l in labels.split(",")}
    if "sent" in labs or "enviados" in labs:
        return True
    return None


def parse_mbox(path: Path) -> list[Message]:
    out = []
    for msg in mailbox.mbox(str(path)):
        frm = _dec(msg.get("From"))
        to = _dec(msg.get("To"))
        cc = _dec(msg.get("Cc"))
        refs = (msg.get("References") or "").split()
        thread = msg.get("X-GM-THRID") or (refs[0] if refs else None) or msg.get("In-Reply-To") or msg.get("Message-ID") or ""
        body = clean_email_body(_body(msg))
        if not body:
            continue
        out.append(Message(
            source="gmail", channel="email", thread=str(thread),
            sender=parseaddr(frm)[1].lower() or frm, text=body,
            ts=_date(msg.get("Date", "")), is_user=_is_sent(msg.get("X-Gmail-Labels", "")),
            names=_names(frm, to, cc),
        ))
    return out


def _first(d: dict, *keys):
    for k in keys:
        if k in d and d[k]:
            return d[k]
        for kk in d:
            if kk.lower() == k:
                if d[kk]:
                    return d[kk]
    return None


def _addr(v) -> str:
    if isinstance(v, dict):
        return v.get("email") or v.get("address") or v.get("name") or ""
    if isinstance(v, list):
        return ", ".join(_addr(x) for x in v)
    return str(v or "")


def load_json_records(path: Path) -> list[dict]:
    text = path.read_text(errors="replace")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    if isinstance(data, dict):
        for k in ("messages", "emails", "items", "data", "results"):
            if isinstance(data.get(k), list):
                return data[k]
        return [data]
    return data


def parse_json(path: Path) -> list[Message]:
    out = []
    for r in load_json_records(path):
        if not isinstance(r, dict):
            continue
        body = _first(r, "body", "text", "content", "plain", "snippet")
        if not body and _first(r, "html"):
            body = strip_html(_first(r, "html"))
        if isinstance(body, dict):
            body = body.get("text") or body.get("content") or ""
        body = clean_email_body(strip_html(str(body or "")) if "<" in str(body or "") else str(body or ""))
        if not body:
            continue
        frm = _addr(_first(r, "from", "sender", "author"))
        to = _addr(_first(r, "to", "recipients"))
        out.append(Message(
            source="gmail", channel="email",
            thread=str(_first(r, "thread_id", "threadid", "conversation_id", "conversationid", "id") or path.name),
            sender=parseaddr(frm)[1].lower() or frm, text=body,
            ts=_date(str(_first(r, "date", "timestamp", "internaldate", "sent_at", "created_at") or "")),
            is_user=_is_sent(_first(r, "labels", "labelids", "folder") or ""),
            names=_names(frm, to) if "@" in frm + to else [],
        ))
    return out


def parse(path: Path) -> list[Message]:
    with path.open("rb") as f:
        head = f.read(5)
    if path.suffix.lower() == ".mbox" or head == b"From ":
        return parse_mbox(path)
    return parse_json(path)
