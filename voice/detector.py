"""Local AI-text detector hook. Default: a transparent heuristic (no downloads).
Set `detector.hf` in models.yaml to use a local Hugging Face classifier instead (needs transformers)."""
from __future__ import annotations

import math
import re
import statistics
from functools import lru_cache

from .hardware import load_catalog

AI_TELLS = [
    r"i hope (this|my) (email|message|note) finds you well", r"i hope you('| a)re (doing )?well",
    r"i wanted to reach out", r"\bdelve\b", r"\bleverage\b", r"\bstreamline\b", r"\bseamless(ly)?\b",
    r"\brobust\b", r"\bfurthermore\b", r"\bmoreover\b", r"\badditionally\b", r"in today'?s (fast-paced|digital)",
    r"don'?t hesitate to", r"feel free to", r"please let me know if you have any questions",
    r"looking forward to hearing from you", r"\bgame[- ]changer\b", r"\bunlock\b", r"\belevate\b",
    r"\bcomprehensive\b", r"\btailored\b", r"\bempower\b", r"\bsynerg", r"\bcutting[- ]edge\b",
    r"i('| woul)d love to (connect|chat|learn)", r"\bkind regards\b", r"\bbest regards\b",
    r"\bat your earliest convenience\b", r"\bi trust this\b", r"\bit'?s worth noting\b",
    r"espero que (este mensaje|te encuentres|estés) (te encuentre )?bien", r"no dudes en", r"quedo atent[oa]",
    r"me pongo en contacto", r"\bsoluci[oó]n integral\b", r"\bpotenciar\b", r"\boptimizar\b",
]
AI_RX = [re.compile(p, re.I) for p in AI_TELLS]


def heuristic_score(text: str) -> float:
    """0 = reads human, 1 = reads like generic AI output."""
    if not text.strip():
        return 0.0
    words = max(1, len(text.split()))
    tells = sum(1 for rx in AI_RX if rx.search(text))
    dashes = text.count("—")
    semis = text.count(";")
    sentences = [s for s in re.split(r"[.!?]+\s", text) if s.strip()]
    lens = [len(s.split()) for s in sentences]
    uniform = 0.0
    if len(lens) >= 3:
        m = statistics.mean(lens)
        uniform = max(0.0, 1 - statistics.pstdev(lens) / max(m, 1))  # very even sentences read machine-made
    polished = 1.0 if (text[:1].isupper() and text.rstrip()[-1:] in ".!?" and words > 25) else 0.0
    raw = 1.2 * tells + 0.6 * dashes + 0.3 * semis + 0.8 * uniform + 0.3 * polished
    return round(1 - math.exp(-raw / 1.5), 3)


@lru_cache(maxsize=1)
def _hf_pipeline(name: str):
    from transformers import pipeline
    return pipeline("text-classification", model=name, truncation=True)


def score(text: str) -> float:
    cfg = (load_catalog().get("detector") or {})
    if cfg.get("hf"):
        try:
            res = _hf_pipeline(cfg["hf"])(text[:2000])[0]
            label = res["label"].lower()
            ai = any(k in label for k in ("fake", "ai", "machine", "generated", "label_1"))
            return round(res["score"] if ai else 1 - res["score"], 3)
        except Exception:
            pass
    return heuristic_score(text)


def detector_name() -> str:
    cfg = (load_catalog().get("detector") or {})
    return f"hf:{cfg['hf']}" if cfg.get("hf") else "heuristic"
