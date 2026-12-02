"""voice_setup: detect hardware, pick a model, install local deps, register the MCP server."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import config, hardware


def _pip(*pkgs: str) -> tuple[bool, str]:
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable, *pkgs]
    else:
        cmd = [sys.executable, "-m", "pip", "install", *pkgs]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0, (r.stderr or r.stdout)[-600:]


def install_deps(backend: str | None, ner: bool = True, detector: bool = True) -> dict[str, Any]:
    res: dict[str, Any] = {}
    if backend == "mlx":
        if importlib.util.find_spec("mlx_lm"):
            res["mlx-lm"] = "present"
        else:
            ok, log = _pip("mlx-lm>=0.20")
            res["mlx-lm"] = "installed" if ok else f"failed: {log}"
    elif backend == "cuda":
        missing = [p for p in ("unsloth", "trl", "peft", "transformers", "datasets") if not importlib.util.find_spec(p)]
        if missing:
            ok, log = _pip(*missing)
            res["cuda"] = "installed" if ok else f"failed: {log}"
        else:
            res["cuda"] = "present"
    if detector:
        missing = [p for p in ("torch", "transformers") if not importlib.util.find_spec(p)]
        if missing:
            ok, log = _pip("torch>=2.3", "transformers>=4.48")
            res["detector_deps"] = "installed" if ok else f"failed (eval falls back to the heuristic): {log}"
        if importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"):
            from .detector import prefetch
            res["detector_models"] = prefetch()
    if ner:
        if not importlib.util.find_spec("wordfreq"):
            ok, _ = _pip("wordfreq>=3.0")
            res["wordfreq"] = "installed" if ok else "unavailable (name detection falls back to corpus frequency)"
        if not importlib.util.find_spec("spacy"):
            ok, log = _pip("spacy>=3.7")
            res["spacy"] = "installed" if ok else f"failed (de-id falls back to regex + names): {log}"
        if importlib.util.find_spec("spacy"):
            try:
                import spacy
                spacy.load("xx_ent_wiki_sm")
                res["ner_model"] = "present"
            except Exception:
                r = subprocess.run([sys.executable, "-m", "spacy", "download", "xx_ent_wiki_sm"], capture_output=True, text=True)
                if r.returncode != 0:  # uv envs have no pip; install the wheel directly
                    import spacy
                    major_minor = ".".join(spacy.__version__.split(".")[:2])
                    url = (f"https://github.com/explosion/spacy-models/releases/download/"
                           f"xx_ent_wiki_sm-{major_minor}.0/xx_ent_wiki_sm-{major_minor}.0-py3-none-any.whl")
                    ok, _ = _pip(url)
                    res["ner_model"] = "installed" if ok else "unavailable (regex + names only)"
                else:
                    res["ner_model"] = "installed"
    return res


def _server_cmd() -> list[str]:
    exe = shutil.which("voice")
    return [exe, "mcp"] if exe else [sys.executable, "-m", "voice.cli", "mcp"]


def register(clients: list[str] | None = None) -> dict[str, str]:
    """Register the stdio server with the agents found on this machine."""
    cmd = _server_cmd()
    out: dict[str, str] = {}
    want = clients or [c for c in ("claude", "codex", "cursor") if shutil.which(c) or (c == "cursor" and (Path.home() / ".cursor").exists())]
    for c in want:
        try:
            if c == "claude":
                if subprocess.run(["claude", "mcp", "get", "voice"], capture_output=True).returncode == 0:
                    out[c] = "already registered"
                    continue
                r = subprocess.run(["claude", "mcp", "add", "--scope", "user", "voice", "--", *cmd], capture_output=True, text=True)
                out[c] = "registered" if r.returncode == 0 else f"failed: {r.stderr.strip()[:200]}"
            elif c == "codex":
                r = subprocess.run(["codex", "mcp", "add", "voice", "--", *cmd], capture_output=True, text=True)
                out[c] = "registered" if r.returncode == 0 else f"failed: {r.stderr.strip()[:200]}"
            elif c == "cursor":
                p = Path.home() / ".cursor" / "mcp.json"
                data = json.loads(p.read_text()) if p.exists() else {}
                data.setdefault("mcpServers", {})["voice"] = {"command": cmd[0], "args": cmd[1:]}
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(data, indent=2))
                out[c] = "registered"
        except Exception as e:
            out[c] = f"failed: {e}"
    return out


def model_options(tier: str) -> list[dict[str, Any]]:
    """Every catalog model that can train here, in upgrade order, default first."""
    cat = hardware.load_catalog()
    default = hardware.default_model(tier)
    from .bench import measured_minutes
    measured = measured_minutes()
    opts = []
    for mid in cat["order"]:
        ok, note = hardware.check_model(mid, tier)
        if not ok:
            continue
        spec, fit = cat["models"][mid], hardware.model_fit(mid, tier)
        opts.append({"id": mid, "name": spec["name"], "size_b": spec["size_b"], "best_for": spec.get("best_for"),
                     "status": fit["status"], "est_train_minutes": measured.get(mid, fit.get("minutes")),
                     "minutes_measured_here": mid in measured,
                     **({"note": fit["note"]} if fit.get("note") else {}), "default": mid == default})
    return sorted(opts, key=lambda o: not o["default"])


def setup(install: bool = True, register_mcp: bool = True, clients: list[str] | None = None,
          model: str | None = None, scan: bool = True) -> dict[str, Any]:
    """The diagnostic: machine, models that fit, local sources found. Call again with `model` to apply a choice."""
    config.ensure_dirs()
    m = hardware.detect()
    profile = m.to_dict()
    if m.tier is None:
        config.update_state(machine=profile, setup={"supported": False, "reason": m.reason})
        return {"ok": False, "machine": profile, "error": m.reason,
                "next": "Stop and tell the user: local training needs an Apple Silicon Mac or an NVIDIA GPU (v0)."}
    cat = hardware.load_catalog()
    chosen = model or (config.load_state().get("setup") or {}).get("model") or hardware.default_model(m.tier)
    ok, why = hardware.check_model(chosen, m.tier)
    if not ok:
        return {"ok": False, "machine": profile, "error": f"model '{chosen}' can't train here: {why}",
                "models": model_options(m.tier)}
    deps = install_deps(m.backend) if install else {"skipped": True}
    reg = register(clients) if register_mcp else {"skipped": True}
    config.update_state(machine=profile, setup={"supported": True, "model": chosen, "tier": m.tier})
    fit = hardware.model_fit(chosen, m.tier)
    out: dict[str, Any] = {
        "ok": True, "machine": profile, "tier_label": cat["tiers"][m.tier]["label"],
        "model": {"id": chosen, "name": cat["models"][chosen]["name"], "est_train_minutes": fit.get("minutes"),
                  "is_default": chosen == hardware.default_model(m.tier)},
        "models": model_options(m.tier),
        "deps": deps, "mcp": reg, "raw_dir": str(config.raw_dir()),
    }
    if scan:
        from .diagnose import scan_local_sources
        out["local_sources"] = scan_local_sources()
    out["next"] = ("Add the sources your own connectors can reach (count-only probes), show the user the plan "
                   "(model + sources) and ask once: go with it, customize, or add a source. Then wire the chosen "
                   "sources into raw_dir as canonical JSONL and call voice_prepare.")
    return out
