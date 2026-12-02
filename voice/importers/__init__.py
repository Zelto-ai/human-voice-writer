"""Import everything under ~/.voice/raw/. Files are routed by subfolder
(gmail/, linkedin/, whatsapp/, slack/, x/, notes/) or, at the top level, by sniffing."""
from __future__ import annotations


from pathlib import Path

from . import folder, gmail, linkedin, slack, whatsapp, x
from .common import Message, resolve_users

PARSERS = {
    "gmail": gmail.parse,
    "linkedin": linkedin.parse,
    "whatsapp": whatsapp.parse,
    "slack": slack.parse,
    "x": x.parse,
    "notes": folder.parse,
}
ALIASES = {"email": "gmail", "outlook": "gmail", "mail": "gmail", "twitter": "x", "docs": "notes",
           "obsidian": "notes", "folder": "notes"}
SKIP_SUFFIXES = ("-wal", "-shm", "-journal", ".DS_Store")
TEXT_EXT = {".md", ".txt", ".markdown"}


def sniff(path: Path) -> str | None:
    name, suf = path.name.lower(), path.suffix.lower()
    if suf == ".mbox":
        return "gmail"
    if suf in (".sqlite", ".db") and "chatstorage" in name:
        return "whatsapp"
    if suf == ".js" and name.startswith(("tweets", "direct-messages", "note-tweet")):
        return "x"
    if suf == ".csv":
        head = path.read_text(encoding="utf-8-sig", errors="replace")[:2000].upper()
        if "CONVERSATION ID" in head or "SHARECOMMENTARY" in head:
            return "linkedin"
        return None
    if suf == ".txt" and whatsapp.looks_like_export(path):
        return "whatsapp"
    if suf in TEXT_EXT:
        return "notes"
    if suf in (".json", ".jsonl"):
        try:
            recs = gmail.load_json_records(path)
        except Exception:
            return None
        r = next((r for r in recs if isinstance(r, dict)), {})
        keys = {k.lower() for k in r}
        if "ts" in keys and ("user" in keys or "user_name" in keys):
            return "slack"
        if "subject" in keys or "labelids" in keys or ("from" in keys and "to" in keys):
            return "gmail"
        if "full_text" in keys or "tweet" in keys:
            return "x"
    return None


def source_for(path: Path, raw: Path) -> str | None:
    rel = path.relative_to(raw)
    if len(rel.parts) > 1:
        top = rel.parts[0].lower()
        top = ALIASES.get(top, top)
        if top in PARSERS:
            if top == "notes" and path.suffix.lower() not in TEXT_EXT:
                return None
            return top
    return sniff(path)


def import_all(raw: Path, user_ids: list[str]) -> tuple[list[Message], dict, list[Path]]:
    """Parse every file. Returns (messages with is_user resolved, per-file report, parsed files)."""
    by_source: dict[str, list[Message]] = {k: [] for k in PARSERS}
    report: dict[str, dict] = {}
    parsed: list[Path] = []
    for path in sorted(p for p in raw.rglob("*") if p.is_file()):
        if path.name.startswith(".") or path.name.endswith(SKIP_SUFFIXES):
            continue
        src = source_for(path, raw)
        rel = str(path.relative_to(raw))
        if not src:
            report[rel] = {"status": "skipped", "reason": "unrecognized format"}
            continue
        try:
            msgs = PARSERS[src](path)
        except Exception as e:  # one bad file never stops the run
            report[rel] = {"status": "error", "source": src, "error": f"{type(e).__name__}: {e}"}
            continue
        by_source[src].extend(msgs)
        parsed.append(path)
        report[rel] = {"status": "ok", "source": src, "messages": len(msgs)}
    out: list[Message] = []
    for src, msgs in by_source.items():
        resolve_users(msgs, user_ids, per="threads" if src == "whatsapp" else "count")
        out.extend(msgs)
    return out, report, parsed


__all__ = ["Message", "import_all", "sniff", "PARSERS"]
