"""Notes/docs: .md and .txt files (e.g. an Obsidian vault). Long files are split by paragraph."""
from __future__ import annotations

import re
from pathlib import Path

from .common import Message

MAX_CHARS = 1200


def _strip_md(text: str) -> str:
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)  # front matter
    text = re.sub(r"```.*?```", "", text, flags=re.S)  # code blocks are not voice
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # images
    text = re.sub(r"\[\[([^\]|]+)(\|([^\]]+))?\]\]", lambda m: m.group(3) or m.group(1), text)  # wikilinks
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.M)  # heading markers
    return text.strip()


def chunks(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > max_chars:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        out.append(cur)
    return out


def parse(path: Path) -> list[Message]:
    text = _strip_md(path.read_text(errors="replace"))
    ts = path.stat().st_mtime
    return [Message("notes", "notes", path.stem, "me", c, ts, True)
            for c in chunks(text) if len(c.split()) >= 5]
