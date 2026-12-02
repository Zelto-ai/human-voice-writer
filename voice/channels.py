"""Channels come from the user's data. The agent names them (whatsapp, linkedin, imessage, slack, …); the model
learns each one. Every channel has a kind that decides behavior:

  message  DMs and chats: consecutive messages within ~2 min form a burst, and humanize can return several messages
  post     public posts and long-form notes: one block
  email    long-form: quoted replies and signatures are stripped

Defaults when the agent doesn't name a channel: `message`, `post`, `email`. Unknown names are messages.
"""
from __future__ import annotations

import re

DEFAULTS = ("message", "post", "email")
KINDS = ("message", "post", "email")

ALIASES = {
    "gmail": "email", "outlook": "email", "mail": "email", "e-mail": "email",
    "twitter": "x", "tweet": "x", "tweets": "x",
    "wa": "whatsapp", "imsg": "imessage", "text": "sms",
    "dm": "message", "dms": "message", "chat": "message", "messages": "message",
    "posts": "post", "note": "notes", "docs": "notes",
    "linkedin_dm": "linkedin", "linkedin_message": "linkedin",
}
POST_CHANNELS = {"post", "linkedin_post", "x", "threads", "bluesky", "mastodon", "blog", "newsletter", "notes", "substack"}


def normalize(channel: str | None) -> str:
    c = re.sub(r"[\s\-]+", "_", (channel or "message").strip().lower()) or "message"
    return ALIASES.get(c, c)


def kind(channel: str) -> str:
    c = normalize(channel)
    if c == "email" or c.endswith("_email"):
        return "email"
    if c in POST_CHANNELS or c.endswith("_post"):
        return "post"
    return "message"


def resolve(channel: str | None, known: dict[str, dict] | None) -> str:
    """Map a requested channel onto one the model learned: exact name, else the most-used learned channel of the
    same kind, else the generic default for that kind."""
    c = normalize(channel)
    known = known or {}
    if c in known or not known:
        return c
    same = sorted((n for n, p in known.items() if p.get("kind") == kind(c)), key=lambda n: -known[n].get("messages", 0))
    return same[0] if same else c


def profiles(rows: list[dict]) -> dict[str, dict]:
    """Per-channel profile from the dataset: kind, message count, and how often the user splits into bursts."""
    out: dict[str, dict] = {}
    for r in rows:
        p = out.setdefault(r["channel"], {"kind": kind(r["channel"]), "messages": 0, "bursts": 0})
        p["messages"] += 1
        p["bursts"] += len(r.get("parts", [])) > 1
    for p in out.values():
        p["burst_share"] = round(p.pop("bursts") / max(1, p["messages"]), 3)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["messages"]))
