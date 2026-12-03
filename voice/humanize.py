"""voice_humanize: rewrite a draft in the user's voice with the fact lock enforced."""
from __future__ import annotations

from typing import Any, Callable

from . import config
from .backends import Backend, get_backend
from .factlock import check, mask, unmask
from . import channels as ch_
from . import config
from .prompts import SPLIT, messages, split_parts

TEMPS = [0.7, 0.8, 0.9, 1.0, 0.6, 1.1]


def route(channel: str | None, models: list[dict]) -> dict | None:
    """The passing model with the best eval score on this channel, if any model was evaluated on it."""
    if not channel:
        return None
    ch = ch_.normalize(channel)
    scored = [m for m in models if (m.get("eval") or {}).get("pass") and ch in ((m.get("eval") or {}).get("by_channel") or {})]
    return max(scored, key=lambda m: m["eval"]["by_channel"][ch]) if scored else None


def resolve_model(model: str | None = None, channel: str | None = None) -> dict | None:
    st = config.load_state()
    models = st.get("models", [])
    if not model:
        routed = route(channel, models)
        if routed:
            return routed
    want = model or st.get("default_model")
    for m in reversed(models):
        if m["id"] == want or m["catalog_id"] == want:
            return m
    return models[-1] if models and not model else None


def backend_for(rec: dict, adapter: bool = True) -> Backend:
    return get_backend(rec["repo"], rec["adapter_path"] if adapter else None, rec.get("quant_4bit", False))


def rewrite(backend: Backend, build: Callable[[str], list[dict]], draft: str, n: int = 1,
            max_tries: int = 4, max_tokens: int = 600) -> dict[str, Any]:
    """Generate until `n` variants pass the fact lock (or tries run out)."""
    masked, mapping = mask(draft)
    # a rewrite is rarely much longer than the draft; capping stops runaway loops on small models
    max_tokens = min(max_tokens, 60 + 2 * len(draft.split()) * 2)
    good, bad = [], []
    tries = 0
    for i in range(max(max_tries, n)):
        tries += 1
        raw = backend.generate(build(masked), temperature=TEMPS[i % len(TEMPS)], max_tokens=max_tokens)
        out = unmask(raw, mapping).strip()
        fc = check(draft, out.replace(SPLIT, "\n"))
        if fc.ok and any(g["text"] == out for g in good):
            continue  # identical variant: sample again instead of returning duplicates
        (good if fc.ok else bad).append({"text": out, "fact_lock": fc.to_dict()})
        if len(good) >= n:
            break
    return {"good": good, "bad": bad, "tries": tries, "first_try_ok": bool(good) and tries == 1}


def format_variant(text: str, channel: str) -> dict:
    """Message channels can come back as several messages; posts and email are one block."""
    v: dict[str, Any] = {"text": text.replace(f"\n{SPLIT}\n", "\n\n").replace(SPLIT, "\n")}
    if ch_.kind(channel) == "message":
        v["messages"] = split_parts(text) or [text]
    return v


def known_channels(rec: dict | None = None) -> dict[str, dict]:
    """Channels the model learned (from its training data), with kind and burst share."""
    if rec and rec.get("channels"):
        return rec["channels"]
    import json
    p = config.dataset_dir() / "stats.json"
    return json.loads(p.read_text()).get("channels", {}) if p.exists() else {}


def humanize(message: str, channel: str = "message", model: str | None = None, n: int = 1,
             context: list[str] | None = None, max_tries: int = 4) -> dict[str, Any]:
    if not message or not message.strip():
        return {"ok": False, "error": "empty message"}
    rec = resolve_model(model, channel)
    if not rec:
        return {"ok": False, "error": "No trained model yet. Run the setup (voice_setup → voice_prepare → voice_train).",
                "original": message}
    ch = ch_.resolve(channel, known_channels(rec))
    backend = backend_for(rec)
    res = rewrite(backend, lambda d: messages(d, ch, context), message, n=n, max_tries=max(max_tries, n))
    if res["good"]:
        variants = [{**format_variant(g["text"], ch), "fact_lock": g["fact_lock"]} for g in res["good"][:n]]
        return {"ok": True, "model": rec["id"], "channel": ch, "kind": ch_.kind(ch), "variants": variants,
                "tries": res["tries"]}
    closest = min(res["bad"], key=lambda b: len(b["fact_lock"]["missing"]) + len(b["fact_lock"]["added"]))
    return {
        "ok": False, "model": rec["id"], "channel": ch, "tries": res["tries"],
        "error": "Fact lock failed on every try; send the original draft or edit the closest variant by hand.",
        "original": message,
        "closest": {**format_variant(closest["text"], ch), "fact_lock": closest["fact_lock"]},
    }
