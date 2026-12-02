"""Local source scan for the setup diagnostic.

Looks in the usual places for exports, app databases and note folders and reports what exists:
paths, sizes and hints. It never opens or reads message content; the agent decides what to wire
after the user confirms the plan.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

SKIP_DIRS = {"Library", "node_modules", ".git", ".Trash", "Applications", ".cache", ".npm", ".venv", "venv",
             ".local", ".cargo", ".rustup", "go", "Pictures", "Movies", "Music"}

# (kind, glob pattern under a scanned folder, hint for the agent)
EXPORT_PATTERNS = [
    ("linkedin_export", "*LinkedInDataExport*", "LinkedIn data export: messages.csv (DMs) and Shares.csv (posts)"),
    ("linkedin_export", "Complete_LinkedInDataExport*", "LinkedIn data export: messages.csv (DMs) and Shares.csv (posts)"),
    ("google_takeout", "takeout-*", "Google Takeout: Mail/*.mbox holds sent email"),
    ("google_takeout", "Takeout", "Google Takeout: Mail/*.mbox holds sent email"),
    ("mbox", "*.mbox", "Mailbox file (mbox): one message per 'From ' line"),
    ("whatsapp_export", "WhatsApp Chat*", "WhatsApp chat export (.txt or .zip, iOS/Android format)"),
    ("x_archive", "twitter-*", "X archive: data/tweets.js and direct-messages.js"),
    ("x_archive", "*x-archive*", "X archive: data/tweets.js and direct-messages.js"),
    ("slack_export", "*Slack export*", "Slack export: one folder per channel with daily JSON files"),
]

APP_DATABASES = [
    ("whatsapp_desktop", "Library/Group Containers/*WhatsApp*/ChatStorage.sqlite",
     "WhatsApp Desktop database: ZWAMESSAGE (ZTEXT, ZISFROMME, ZMESSAGEDATE + 978307200), ZWACHATSESSION (ZPARTNERNAME). Copy it with its -wal/-shm files and read the copy."),
    ("imessage", "Library/Messages/chat.db",
     "iMessage/SMS database: message (text, is_from_me, date in ns since 2001), handle, chat_message_join. Copy it and read the copy."),
]


def _size_mb(p: Path) -> float | None:
    try:
        if p.is_file():
            return round(p.stat().st_size / 2**20, 1)
        total = 0
        for i, f in enumerate(p.rglob("*")):
            if i > 5000:
                break
            if f.is_file():
                total += f.stat().st_size
        return round(total / 2**20, 1)
    except OSError:
        return None


def _find_vaults(home: Path, max_depth: int = 4) -> list[Path]:
    found: list[Path] = []
    roots = [home, home / "Library/Mobile Documents/iCloud~md~obsidian/Documents"]
    for root in roots:
        if not root.is_dir():
            continue
        base_depth = len(root.parts)
        for dirpath, dirnames, _ in os.walk(root):
            depth = len(Path(dirpath).parts) - base_depth
            if ".obsidian" in dirnames:
                found.append(Path(dirpath))
                dirnames[:] = []
                continue
            if depth >= max_depth:
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not (d.startswith(".") and d != ".obsidian")]
    return sorted(set(found))


def scan_local_sources(home: Path | None = None) -> list[dict[str, Any]]:
    """Candidate sources on this machine. Paths and sizes only, never contents."""
    home = home or Path.home()
    out: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for folder in (home / "Downloads", home / "Desktop", home / "Documents"):
        if not folder.is_dir():
            continue
        for kind, pattern, hint in EXPORT_PATTERNS:
            for p in sorted(folder.glob(pattern)):
                if p in seen:
                    continue
                seen.add(p)
                out.append({"kind": kind, "path": str(p), "size_mb": _size_mb(p), "hint": hint})
    for kind, pattern, hint in APP_DATABASES:
        for p in sorted(home.glob(pattern)):
            item: dict[str, Any] = {"kind": kind, "path": str(p), "hint": hint}
            try:
                with p.open("rb"):
                    pass
                item["size_mb"] = _size_mb(p)
            except PermissionError:
                item["needs"] = "Full Disk Access for the terminal (System Settings → Privacy & Security)"
            except OSError:
                continue
            out.append(item)
    for vault in _find_vaults(home):
        notes = sum(1 for _ in vault.rglob("*.md"))
        out.append({"kind": "notes_folder", "path": str(vault), "markdown_files": notes,
                    "hint": "Obsidian vault. Only use notes the user wrote themselves; leave out AI-drafted docs and clippings.",
                    "default": "off"})
    return out
