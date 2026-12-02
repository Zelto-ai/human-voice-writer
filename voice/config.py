"""Paths and persistent state. Everything lives under ~/.voice (override with VOICE_HOME)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def home() -> Path:
    return Path(os.environ.get("VOICE_HOME", Path.home() / ".voice")).expanduser()


def raw_dir() -> Path:
    return home() / "raw"


def dataset_dir() -> Path:
    return home() / "dataset"


def models_dir() -> Path:
    return home() / "models"


def ensure_dirs() -> None:
    for d in (home(), raw_dir(), dataset_dir(), models_dir()):
        d.mkdir(parents=True, exist_ok=True)
    for sub in ("gmail", "linkedin", "whatsapp", "slack", "x", "notes"):
        (raw_dir() / sub).mkdir(exist_ok=True)


def _state_path() -> Path:
    return home() / "state.json"


def load_state() -> dict[str, Any]:
    p = _state_path()
    if p.exists():
        return json.loads(p.read_text())
    return {}


def save_state(state: dict[str, Any]) -> None:
    home().mkdir(parents=True, exist_ok=True)
    tmp = _state_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False))
    tmp.replace(_state_path())


def update_state(**kv: Any) -> dict[str, Any]:
    s = load_state()
    s.update(kv)
    save_state(s)
    return s


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
