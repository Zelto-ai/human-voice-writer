"""Local AI-text detector used by voice_eval.

Default: the mean of two small open classifiers that run on your machine (Apache-2.0):
  fakespot-ai/roberta-base-ai-text-detection-v1  (RoBERTa, 125M)
  rasbt/ai-text-detector-modernbert              (ModernBERT, 150M)
On 1,482 real messages vs AI-style rewrites (English + Spanish) this pair scored AUROC 0.76, against 0.59 for
the old heuristic; see README. Needs `torch` + `transformers` (the `[detector]` extra; `voice setup` installs
them). Without them, voice_eval falls back to the transparent heuristic below and says so.
"""
from __future__ import annotations

import math
import os
import re
import statistics
from functools import lru_cache

from .hardware import load_catalog

DEFAULT_MODELS = ["fakespot-ai/roberta-base-ai-text-detection-v1", "rasbt/ai-text-detector-modernbert"]
FILLERS = {"PERSON": "Alex", "COMPANY": "Acme", "URL": "https://example.com", "EMAIL": "alex@example.com",
           "PHONE": "555 0100", "HANDLE": "@alex", "ADDRESS": "12 Main St"}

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
    """Fallback without torch: 0 = reads human, 1 = reads like generic AI output."""
    if not text.strip():
        return 0.0
    words = max(1, len(text.split()))
    tells = sum(1 for rx in AI_RX if rx.search(text))
    sentences = [s for s in re.split(r"[.!?]+\s", text) if s.strip()]
    lens = [len(s.split()) for s in sentences]
    uniform = 0.0
    if len(lens) >= 3:
        m = statistics.mean(lens)
        uniform = max(0.0, 1 - statistics.pstdev(lens) / max(m, 1))
    polished = 1.0 if (text[:1].isupper() and text.rstrip()[-1:] in ".!?" and words > 25) else 0.0
    raw = 1.2 * tells + 0.6 * text.count("—") + 0.3 * text.count(";") + 0.8 * uniform + 0.3 * polished
    return round(1 - math.exp(-raw / 1.5), 3)


def _config() -> dict:
    return load_catalog().get("detector") or {}


def model_names() -> list[str]:
    cfg = _config()
    if cfg.get("kind") == "heuristic" or os.environ.get("VOICE_DETECTOR") == "heuristic":
        return []
    return list(cfg.get("models") or DEFAULT_MODELS)


def _device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@lru_cache(maxsize=4)
def _load(name: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    prev = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"  # offline first: weights are cached at setup
    try:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name)
    except Exception:
        if prev is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name)
    model = model.to(_device()).eval()
    labels = {i: str(l).lower() for i, l in model.config.id2label.items()}
    ai_idx = next((i for i, l in labels.items() if any(k in l for k in ("fake", "ai", "machine", "generated", "gpt", "llm"))), 1)
    return tok, model, ai_idx, torch


def _prepare(text: str) -> str:
    # de-identified text: give placeholders neutral fillers so they don't look odd to the classifier
    return re.sub(r"<([A-Z]+)_\d+>", lambda m: FILLERS.get(m.group(1), "X"), text).strip()


def available() -> bool:
    if not model_names():
        return False
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def scores(texts: list[str], batch_size: int = 16) -> list[float]:
    """Probability each text is AI-written (0..1), averaged over the detector models."""
    texts = [_prepare(t) for t in texts]
    if not available():
        return [heuristic_score(t) for t in texts]
    total = [0.0] * len(texts)
    names = model_names()
    for name in names:
        tok, model, ai_idx, torch = _load(name)
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tok(batch, truncation=True, max_length=512, padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                logits = model(**enc).logits.float()
            probs = torch.sigmoid(logits).squeeze(-1) if logits.shape[-1] == 1 else torch.softmax(logits, -1)[:, ai_idx]
            for j, p in enumerate(probs.cpu().tolist()):
                total[i + j] += p
    return [round(t / len(names), 4) for t in total]


def score(text: str) -> float:
    return scores([text])[0]


def detector_name() -> str:
    if available():
        return "local ensemble: " + " + ".join(n.split("/")[-1] for n in model_names())
    return "heuristic (install the [detector] extra for the local classifiers)"


def prefetch() -> dict[str, str]:
    """Download the detector weights so eval works offline later."""
    out = {}
    for name in model_names():
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(name)
            out[name] = "ready"
        except Exception as e:
            out[name] = f"failed: {e}"
    return out
