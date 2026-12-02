"""Shared types and text cleaning for importers."""
from __future__ import annotations

import html
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class Message:
    source: str  # gmail | linkedin | whatsapp | slack | x | notes
    channel: str  # email | linkedin | whatsapp | slack | x | notes
    thread: str  # conversation id; ordering + context happen per thread
    sender: str  # display name / address / user id as found in the source
    text: str
    ts: float = 0.0  # unix seconds, 0 if unknown
    is_user: bool | None = None  # None = decide later (most frequent sender, name match)
    names: list[str] = field(default_factory=list)  # third-party names seen in metadata (for de-id)


@dataclass
class Turn:
    """One training target: a user's message (or burst), with the preceding context."""
    source: str
    channel: str
    thread: str
    ts: float
    parts: list[str]  # >1 for WhatsApp/Slack bursts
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
            bursty = m.channel in ("whatsapp", "slack")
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
