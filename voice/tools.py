"""The 7 tools (SPEC §5). The MCP server and the CLI both call these."""
from __future__ import annotations

from typing import Any

from . import config


def voice_setup(install: bool = True, register_mcp: bool = True, clients: list[str] | None = None,
                model: str | None = None, scan: bool = True) -> dict[str, Any]:
    from .setup_tool import setup
    return setup(install=install, register_mcp=register_mcp, clients=clients, model=model, scan=scan)


def voice_prepare(user_name: str | None = None, user_emails: list[str] | None = None, company: str | None = None,
                  keep: list[str] | None = None, extra_redact: list[str] | None = None, keep_raw: bool = False,
                  max_messages: int = 2000, pairs_target: int = 600) -> dict[str, Any]:
    from .prepare import prepare
    return prepare(user_name=user_name, user_emails=user_emails, company=company, keep=keep,
                   extra_redact=extra_redact, keep_raw=keep_raw, max_messages=max_messages, pairs_target=pairs_target)


def voice_add_pairs(pairs: list[dict] | dict | None = None, path: str | None = None) -> dict[str, Any]:
    from .prepare import add_pairs
    return add_pairs(pairs=pairs, path=path)


def voice_train(base_model: str | None = None, epochs: int = 3, learning_rate: float = 1e-4, rank: int = 16,
                wait: bool = True) -> dict[str, Any]:
    from .train import train
    return train(base_model=base_model, epochs=epochs, learning_rate=learning_rate, rank=rank, wait=wait)


def voice_eval(model: str | None = None, limit: int = 30, judge_answers: dict | None = None,
               baseline_outputs: dict | None = None) -> dict[str, Any]:
    from .eval import evaluate
    return evaluate(model=model, limit=limit, judge_answers=judge_answers, baseline_outputs=baseline_outputs)


def voice_humanize(message: str, channel: str = "message", model: str | None = None, n: int = 1,
                   context: list[str] | None = None) -> dict[str, Any]:
    from .humanize import humanize
    return humanize(message, channel=channel, model=model, n=n, context=context)


def _learned_channels(st: dict) -> dict:
    """Channels the default model learned; humanize accepts these names (plus message / post / email)."""
    rec = next((m for m in st.get("models", []) if m["id"] == st.get("default_model")), None)
    from .humanize import known_channels
    return known_channels(rec)


def voice_export(model: str | None = None, fmt: str = "gguf", quant: str = "Q4_K_M",
                 ollama_name: str | None = None) -> dict[str, Any]:
    """CLI only: package the trained model for llama.cpp / Ollama / LM Studio."""
    from .export import export
    return export(model=model, fmt=fmt, quant=quant, ollama_name=ollama_name)


def _routes(st: dict) -> dict:
    """Which model humanize uses for each channel when no --model is given."""
    from .humanize import route
    chans = set()
    for m in st.get("models", []):
        chans |= set(((m.get("eval") or {}).get("by_channel") or {}))
    return {ch: (route(ch, st.get("models", [])) or {}).get("id") for ch in sorted(chans)}


def voice_status() -> dict[str, Any]:
    from .train import job_status
    st = config.load_state()
    jobs = {k: {**v, "status": job_status(v)} for k, v in st.get("jobs", {}).items()}
    stats_path = config.dataset_dir() / "stats.json"
    import json
    return {
        "home": str(config.home()),
        "machine": st.get("machine"),
        "setup": st.get("setup"),
        "user": {k: v for k, v in st.get("user", {}).items() if k in ("name", "company")},
        "dataset": json.loads(stats_path.read_text()) if stats_path.exists() else None,
        "models": [{k: m.get(k) for k in ("id", "catalog_id", "minutes", "loss", "epochs", "eval")} for m in st.get("models", [])],
        "default_model": st.get("default_model"),
        "channels": _learned_channels(st),
        "routes": _routes(st),
        "last_eval": st.get("last_eval"),
        "jobs": jobs,
    }
