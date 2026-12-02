"""WhatsApp: iOS/Android .txt chat exports (any locale) and the macOS WhatsApp Desktop
ChatStorage.sqlite (uses the "from me" flag).

macOS DB location (copy it, with its -wal/-shm files, into ~/.voice/raw/whatsapp/):
  ~/Library/Group Containers/group.net.whatsapp.WhatsApp.shared/ChatStorage.sqlite
"""
from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from pathlib import Path

from .common import Message, to_ts

INVISIBLE = "‎‏‪‫‬‭‮﻿"
HEADER = re.compile(
    r"^\[?(?P<date>\d{1,4}[./-]\d{1,2}[./-]\d{1,4}),?\s+"
    r"(?P<time>\d{1,2}[:.]\d{2}(?:[:.]\d{2})?)"
    r"(?:[\s  ]*(?P<ampm>[aApP]\.?[\s  ]?[mM]\.?))?"
    r"\]?(?:\s+[-–]\s+|\s+|:\s)(?P<rest>.*)$"
)
SYSTEM_TEXT = re.compile(
    r"^(<?(media|multimedia) (omitted|omitido)>?|<media omitted>|<multimedia omitido>|"
    r"(image|video|audio|sticker|gif|document|contact card|imagen|video|audio|sticker|documento|tarjeta de contacto)"
    r" (omitted|omitida|omitido)|this message was deleted|you deleted this message|"
    r"se eliminó este mensaje|eliminaste este mensaje|missed (voice|video) call|"
    r"llamada (de voz |de video )?perdida|<attached: .*>|null|waiting for this message.*|"
    r"esperando el mensaje.*|location: https?://\S+|ubicación: https?://\S+|"
    r"(voice|video) call(, .*)?|llamada (de voz|de video)(, .*)?|poll:.*|encuesta:.*)$",
    re.I,
)
EDITED = re.compile(r"\s*<(This message was edited|Se editó este mensaje\.?)>\s*$", re.I)
CORE_DATA_EPOCH = 978307200  # 2001-01-01


def _clean(s: str) -> str:
    return s.translate({ord(c): None for c in INVISIBLE}).strip()


def _date_order(dates: list[str]) -> str:
    """Infer 'dmy', 'mdy' or 'ymd' for a whole file."""
    dmy = mdy = False
    for d in dates:
        a, b, _ = re.split(r"[./-]", d)
        if len(a) == 4:
            return "ymd"
        if int(a) > 12:
            dmy = True
        if int(b) > 12:
            mdy = True
    if mdy and not dmy:
        return "mdy"
    return "dmy"


def _ts(date: str, time: str, ampm: str | None, order: str) -> float:
    a, b, c = (int(x) for x in re.split(r"[./-]", date))
    if order == "ymd":
        y, mo, d = a, b, c
    elif order == "mdy":
        mo, d, y = a, b, c
    else:
        d, mo, y = a, b, c
    if y < 100:
        y += 2000
    tparts = [int(x) for x in re.split(r"[:.]", time)]
    h, mi = tparts[0], tparts[1]
    s = tparts[2] if len(tparts) > 2 else 0
    if ampm:
        ap = re.sub(r"[^ap]", "", ampm.lower())[:1]
        if ap == "p" and h < 12:
            h += 12
        if ap == "a" and h == 12:
            h = 0
    try:
        return to_ts(datetime(y, mo, d, h, mi, s))
    except ValueError:
        return 0.0


def looks_like_export(path: Path) -> bool:
    try:
        head = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()[:15]
    except Exception:
        return False
    hits = sum(1 for l in head if HEADER.match(_clean(l)))
    return hits >= 2


def parse_txt(path: Path) -> list[Message]:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    raw: list[list] = []  # [date, time, ampm, sender, text]
    for line in lines:
        cl = _clean(line)
        m = HEADER.match(cl)
        if m:
            rest = m.group("rest")
            if ": " in rest:
                sender, text = rest.split(": ", 1)
                raw.append([m.group("date"), m.group("time"), m.group("ampm"), _clean(sender), text])
            else:
                raw.append(None)  # system line ("X created group", encryption notice)
        elif raw and raw[-1] is not None:
            raw[-1][4] += "\n" + line
    entries = [r for r in raw if r]
    order = _date_order([r[0] for r in entries])
    thread = path.stem
    out = []
    for date, time, ampm, sender, text in entries:
        text = EDITED.sub("", _clean(text))
        if not text or SYSTEM_TEXT.match(text):
            continue
        out.append(Message("whatsapp", "whatsapp", thread, sender, text, _ts(date, time, ampm, order),
                           names=[sender]))
    return out


def parse_sqlite(path: Path) -> list[Message]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            """
            SELECT m.ZCHATSESSION, m.ZISFROMME, m.ZTEXT, m.ZMESSAGEDATE, s.ZPARTNERNAME, s.ZCONTACTJID
            FROM ZWAMESSAGE m LEFT JOIN ZWACHATSESSION s ON s.Z_PK = m.ZCHATSESSION
            WHERE m.ZTEXT IS NOT NULL AND (m.ZMESSAGETYPE = 0 OR m.ZMESSAGETYPE IS NULL)
            ORDER BY m.ZMESSAGEDATE
            """
        ).fetchall()
    finally:
        con.close()
    out = []
    for chat, from_me, text, date, partner, jid in rows:
        if jid and "status@broadcast" in jid:
            continue
        text = _clean(text or "")
        if not text or SYSTEM_TEXT.match(text):
            continue
        partner = partner or ""
        out.append(Message(
            "whatsapp", "whatsapp", f"db-{chat}", "me" if from_me else (partner or "them"), text,
            (date or 0) + CORE_DATA_EPOCH, is_user=bool(from_me), names=[partner] if partner else [],
        ))
    return out


def parse(path: Path) -> list[Message]:
    if path.suffix.lower() in (".sqlite", ".db") or path.name.startswith("ChatStorage"):
        return parse_sqlite(path)
    return parse_txt(path)
