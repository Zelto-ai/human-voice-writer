"""Hardware detection and model selection from models.yaml (SPEC §6a)."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Machine:
    os: str
    arch: str
    backend: str | None  # "mlx" | "cuda" | None
    memory_gb: float  # unified memory (Mac) or VRAM (NVIDIA)
    gpu: str | None
    tier: str | None  # key in models.yaml tiers, None = unsupported
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def catalog_path() -> Path:
    override = os.environ.get("VOICE_MODELS_YAML")
    if override:
        return Path(override)
    here = Path(__file__).resolve().parent
    for p in (here / "models.yaml", here.parent / "models.yaml"):
        if p.exists():
            return p
    raise FileNotFoundError("models.yaml not found")


@lru_cache(maxsize=4)
def _load(path: str) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def load_catalog() -> dict[str, Any]:
    return _load(str(catalog_path()))


def tier_for(backend: str | None, memory_gb: float) -> tuple[str | None, str]:
    if backend == "mlx":
        if memory_gb < 7:
            return None, f"Apple Silicon with {memory_gb:.0f} GB is below the 8 GB minimum."
        if memory_gb < 15:
            return "mac8", ""
        if memory_gb < 31:
            return "mac16", ""
        return "mac32", ""
    if backend == "cuda":
        if memory_gb < 6:
            return None, f"NVIDIA GPU with {memory_gb:.0f} GB VRAM is below the 6 GB minimum."
        if memory_gb < 15:
            return "nvidia8", ""
        return "nvidia16", ""
    return None, (
        "No usable local GPU (needs Apple Silicon or an NVIDIA GPU). v0 trains locally only, "
        "so setup stops here. CPU training may come later."
    )


def _nvidia() -> tuple[str, float] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
    except Exception:
        return None
    if not out:
        return None
    name, mem = [x.strip() for x in out[0].split(",")[:2]]
    return name, float(mem) / 1024


def detect() -> Machine:
    """Detect the machine. VOICE_HARDWARE=<tier> forces a tier (tests, CI, overrides)."""
    forced = os.environ.get("VOICE_HARDWARE")
    if forced:
        cat = load_catalog()
        if forced not in cat["tiers"]:
            return Machine(platform.system(), platform.machine(), None, 0, None, None, f"unknown tier {forced}")
        backend = cat["tiers"][forced]["backend"]
        mem = {"mac8": 8, "mac16": 16, "mac32": 32, "nvidia8": 8, "nvidia16": 16}.get(forced, 0)
        return Machine(platform.system(), platform.machine(), backend, mem, "forced", forced)

    system, arch = platform.system(), platform.machine()
    if system == "Darwin" and arch == "arm64":
        try:
            mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
        except Exception:
            mem = 0
        chip = ""
        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        except Exception:
            pass
        tier, reason = tier_for("mlx", mem)
        return Machine(system, arch, "mlx", round(mem, 1), chip or "Apple Silicon", tier, reason)

    nv = _nvidia()
    if nv:
        name, vram = nv
        tier, reason = tier_for("cuda", vram)
        return Machine(system, arch, "cuda", round(vram, 1), name, tier, reason)

    tier, reason = tier_for(None, 0)
    return Machine(system, arch, None, 0, None, None, reason)


def model_fit(model_id: str, tier: str) -> dict[str, Any]:
    cat = load_catalog()
    if model_id not in cat["models"]:
        raise KeyError(f"unknown model '{model_id}'. Known: {', '.join(cat['models'])}")
    fit = dict(cat["models"][model_id]["fits"].get(tier, {"status": "no", "note": "tier not in catalog"}))
    # YAML 1.1 reads a bare `no` as False; normalize so an unquoted edit can't silently allow a ❌ model
    st = fit.get("status")
    fit["status"] = "no" if st is False or st is None else ("ok" if st is True else str(st))
    return fit


def check_model(model_id: str, tier: str | None) -> tuple[bool, str]:
    """Can this model be trained on this tier? Refuses ❌ models and models without a repo."""
    if tier is None:
        return False, "this machine is not supported for local training"
    cat = load_catalog()
    if model_id not in cat["models"]:
        return False, f"unknown model '{model_id}'"
    m = cat["models"][model_id]
    if not m.get("hf"):
        return False, f"{m['name']} has no verified repo in models.yaml yet"
    if m.get("trainable") is False:
        return False, f"{m['name']} can't be trained yet: {m.get('blocked', 'not supported')}"
    fit = model_fit(model_id, tier)
    if fit["status"] == "no":
        return False, f"{m['name']} is not practical on {cat['tiers'][tier]['label']}: {fit.get('note', '')}".strip()
    return True, fit.get("note", "")


def default_model(tier: str | None) -> str | None:
    if tier is None:
        return None
    return load_catalog()["tiers"][tier]["default"]


def next_model_up(current: str, tier: str, max_minutes: int = 60) -> str | None:
    """Next model in the upgrade order that fits (⚠️ only if its time cost is acceptable)."""
    cat = load_catalog()
    order = cat["order"]
    start = order.index(current) + 1 if current in order else 0
    for mid in order[start:]:
        ok, _ = check_model(mid, tier)
        if not ok:
            continue
        fit = model_fit(mid, tier)
        if fit["status"] == "warn" and fit.get("minutes", 999) >= max_minutes:
            continue
        return mid
    return None


def resolve_repo(model_id: str, tier: str, backend: str) -> tuple[str, bool]:
    """Return (repo, quantize_4bit) for this model on this machine."""
    m = load_catalog()["models"][model_id]
    quant = model_fit(model_id, tier).get("quant") == "4bit"
    if backend == "mlx":
        if quant and m.get("mlx_4bit"):
            return m["mlx_4bit"], False  # already quantized repo
        return m.get("mlx") or m["hf"], quant
    return m["hf"], quant
