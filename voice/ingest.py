"""Source-agnostic ingestion.

The tool does not parse Gmail, LinkedIn, WhatsApp, Slack or anything else. The agent wires each
source with the tools it has and writes canonical records into ~/.voice/raw/ as JSONL (or a JSON
array), one message per record:

  {"text": "...",                 # required: the message body as written
   "is_me": true,                 # true if the user wrote it (strongly recommended)
   "from": "Sender Name",         # sender display name or handle
   "to": ["Recipient Name"],      # optional: other participants (helps de-identification)
   "thread": "conversation-id",   # optional: groups messages into a conversation (default: file name)
   "channel": "email",            # email | linkedin | linkedin_post | whatsapp | slack | x | x_dm | sms | notes | other
   "ts": "2026-03-01T10:00:00Z",  # optional: ISO 8601 or unix seconds/ms
   "source": "gmail"}             # optional: free label for stats

From here on it is all process: email cleanup (quoted replies, signatures), chat bursts (~2 min),
context from the other side, user detection fallback, then de-identification in prepare.py.
"""
from __future__ import annotations

import html
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

CHAT_CHANNELS = {"whatsapp", "slack", "x_dm", "sms", "imessage", "telegram", "signal", "discord", "chat", "teams"}
CHANNEL_ALIASES = {"gmail": "email", "outlook": "email", "mail": "email", "twitter": "x", "wa": "whatsapp",
                   "linkedin_dm": "linkedin", "post": "linkedin_post", "note": "notes", "docs": "notes"}
INVISIBLE = "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\ufeff"


@dataclass
class Message:
    source: str  # free label from the record (gmail, linkedin, ...) or the channel
    channel: str
    thread: str  # conversation id; ordering + context happen per thread
    sender: str
    text: str
    ts: float = 0.0  # unix seconds, 0 if unknown
    is_user: bool | None = None  # None = decide later (name match, most frequent sender)
    names: list[str] = field(default_factory=list)  # third-party names (for de-identification)


@dataclass
class Turn:
    """One training target: a user's message (or burst), with the preceding context."""
    source: str
    channel: str
    thread: str
    ts: float
    parts: list[str]  # >1 for chat bursts
    context: list[str]  # previous messages from the other side, oldest first
    names: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.parts)


def strip_html(s: str) -> str:
    s = re.sub(r"(?is)<(script|style).*?</\1>", "", s)
    s = re.sub(r"(?i)<br\s*/?>|</p>|</div>", "\n", s)
    s = re.sub(r"<[^>]+>", "", s)
    return html.unescape(s)


_QUOTE_HEADERS = [
    r"^On .{0,200}wrote:\s*$",
    r"^El .{0,200}escribi[óo]:\s*$",
    r"^Le .{0,200}a écrit\s*:\s*$",
    r"^Am .{0,200}schrieb .{0,100}:\s*$",
    r"^-{2,}\s*Original Message\s*-{2,}",
    r"^-{2,}\s*Mensaje original\s*-{2,}",
    r"^-{5,}\s*Forwarded message\s*-{5,}",
    r"^From: .+$\n^(Sent|Date|Enviado): ",
    r"^De: .+$\n^(Enviado|Fecha): ",
]
_SIG_LINES = re.compile(
    r"^(Sent from my \w+|Enviado desde mi \w+|Get Outlook for \w+|Sent from Outlook|"
    r"Sent with Superhuman|Sent via .{1,40})\s*$",
    re.I | re.M,
)


def clean_email_body(body: str) -> str:
    """Strip quoted replies, forwarded blocks and signatures. Keeps the user's own sign-off."""
    text = body.replace("\r\n", "\n").replace("\r", "\n")
    cut = len(text)
    for pat in _QUOTE_HEADERS:
        m = re.search(pat, text, re.M | re.I)
        if m:
            cut = min(cut, m.start())
    text = text[:cut]
    # signature delimiter "-- "
    m = re.search(r"^-- ?$", text, re.M)
    if m:
        text = text[: m.start()]
    text = _SIG_LINES.sub("", text)
    lines = [l for l in text.split("\n") if not l.lstrip().startswith(">")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def to_ts(dt: datetime | None) -> float:
    if dt is None:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def matches_user(sender: str, user_ids: list[str]) -> bool:
    """True if the sender string matches any of the user's names/emails/ids."""
    s = norm(sender)
    if not s:
        return False
    for u in user_ids:
        u = norm(u)
        if not u:
            continue
        if s == u or (("@" in u) and u in s) or (len(u) > 3 and u in s and "@" not in s):
            return True
    return False


def resolve_users(msgs: list[Message], user_ids: list[str], per: str = "count") -> None:
    """Fill is_user where unknown: match the user's ids, else pick the most frequent sender.

    per="threads" picks the sender present in the most threads (WhatsApp exports: you are in
    every chat; each contact is usually in one).
    """
    pending = [m for m in msgs if m.is_user is None]
    if not pending:
        return
    # Senders already known to be the user (Sent label, "from me" flag) identify the rest.
    known_me = {m.sender for m in msgs if m.is_user is True}
    if known_me:
        for m in pending:
            m.is_user = m.sender in known_me or (bool(user_ids) and matches_user(m.sender, user_ids))
        return
    if user_ids and any(matches_user(m.sender, user_ids) for m in pending):
        for m in pending:
            m.is_user = matches_user(m.sender, user_ids)
        return
    if per == "threads":
        c = Counter()
        for sender, thread in {(m.sender, m.thread) for m in pending}:
            c[sender] += 1
        counts = Counter(m.sender for m in pending)
        top = max(c, key=lambda s: (c[s], counts[s])) if c else None
    else:
        counts = Counter(m.sender for m in pending)
        top = counts.most_common(1)[0][0] if counts else None
    for m in pending:
        m.is_user = m.sender == top


def group_turns(msgs: list[Message], burst_seconds: int = 120, context_n: int = 3) -> list[Turn]:
    """Turn messages into training turns.

    Consecutive user messages in the same thread within `burst_seconds` of each other merge into
    one turn (WhatsApp/Slack bursts). Only chat channels burst; emails stay one message per turn.
    """
    by_thread: dict[str, list[Message]] = {}
    for m in msgs:
        by_thread.setdefault(f"{m.source}:{m.thread}", []).append(m)
    turns: list[Turn] = []
    for _, ms in by_thread.items():
        ms.sort(key=lambda m: m.ts)
        ctx: list[str] = []
        cur: Turn | None = None
        last_ts = 0.0
        for m in ms:
            if not m.text.strip():
                continue
            if not m.is_user:
                if cur:
                    turns.append(cur)
                    cur = None
                ctx.append(m.text)
                ctx = ctx[-context_n:]
                continue
            bursty = m.channel in CHAT_CHANNELS
            if cur and bursty and m.ts and last_ts and (m.ts - last_ts) <= burst_seconds:
                cur.parts.append(m.text)
                cur.names.extend(m.names)
            else:
                if cur:
                    turns.append(cur)
                cur = Turn(m.source, m.channel, m.thread, m.ts, [m.text], list(ctx), list(m.names))
                ctx = []
            last_ts = m.ts
        if cur:
            turns.append(cur)
    return turns


# ---- canonical records -----------------------------------------------------------------------
def parse_ts(v) -> float:
    if v is None or v == "":
        return 0.0
    if isinstance(v, (int, float)) or (isinstance(v, str) and re.fullmatch(r"\d+(\.\d+)?", v.strip())):
        x = float(v)
        return x / 1000 if x > 1e11 else x
    try:
        return to_ts(datetime.fromisoformat(str(v).strip().replace("Z", "+00:00")))
    except ValueError:
        pass
    from email.utils import parsedate_to_datetime
    try:
        return to_ts(parsedate_to_datetime(str(v)))
    except Exception:
        return 0.0


def _names(v) -> list[str]:
    if not v:
        return []
    if isinstance(v, str):
        v = re.split(r"[,;]", v)
    out = []
    for x in v:
        if isinstance(x, dict):
            x = x.get("name") or ""
        x = re.sub(r"<[^>]*@[^>]*>", "", str(x)).strip().strip('"')
        if x and "@" not in x:
            out.append(x)
    return out


def _bool(v):
    if isinstance(v, bool) or v is None:
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "me")


def record_to_message(r: dict, default_thread: str) -> Message | None:
    text = r.get("text")
    if not isinstance(text, str):
        return None
    channel = str(r.get("channel") or "other").strip().lower()
    channel = CHANNEL_ALIASES.get(channel, channel)
    text = text.translate({ord(c): None for c in INVISIBLE})
    if re.search(r"<(p|div|br|span|html|body)\b", text, re.I):
        text = strip_html(text)
    if channel == "email":
        text = clean_email_body(text)
    text = text.strip()
    if not text:
        return None
    sender = str(r.get("from") or "")
    return Message(
        source=str(r.get("source") or channel), channel=channel,
        thread=str(r.get("thread") or default_thread), sender=sender, text=text,
        ts=parse_ts(r.get("ts")), is_user=_bool(r.get("is_me")),
        names=_names(r.get("to")) + ([] if _bool(r.get("is_me")) else _names([sender])),
    )


def load_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            data = data.get("messages") or data.get("records") or [data]
    except json.JSONDecodeError:
        # split on \n only: str.splitlines() also breaks on U+2028 etc., which JSON allows unescaped in strings
        data = [json.loads(line) for line in text.split("\n") if line.strip()]
    return [r for r in data if isinstance(r, dict)]


def import_all(raw: Path, user_ids: list[str]) -> tuple[list[Message], dict, list[Path]]:
    """Load every canonical file under raw/. Returns (messages, per-file report, loaded files)."""
    msgs: list[Message] = []
    report: dict[str, dict] = {}
    parsed: list[Path] = []
    for path in sorted(p for p in raw.rglob("*") if p.is_file() and not p.name.startswith(".")):
        rel = str(path.relative_to(raw))
        if path.suffix.lower() not in (".jsonl", ".json"):
            report[rel] = {"status": "skipped", "reason": "not canonical JSONL; convert it first (see the playbook)"}
            continue
        try:
            recs = load_records(path)
        except Exception as e:  # one bad file never stops the run
            report[rel] = {"status": "error", "error": f"{type(e).__name__}: {e}"}
            continue
        got = [m for m in (record_to_message(r, path.stem) for r in recs) if m]
        missing_me = sum(1 for m in got if m.is_user is None)
        report[rel] = {"status": "ok", "records": len(recs), "messages": len(got),
                       **({"without_is_me": missing_me} if missing_me else {})}
        msgs.extend(got)
        parsed.append(path)
    by_channel: dict[str, list[Message]] = {}
    for m in msgs:
        by_channel.setdefault(m.channel, []).append(m)
    for ch, ms in by_channel.items():
        resolve_users(ms, user_ids, per="threads" if ch in CHAT_CHANNELS else "count")
    return msgs, report, parsed
