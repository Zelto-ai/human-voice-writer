"""voice bench: measure LoRA training speed for the catalog models on this machine.

Trains each model for a few iterations on a synthetic dataset shaped like the catalog's reference workload
(~300 tokens per example), times the steady-state iterations (load and warm-up excluded), and extrapolates to
1,000 messages x 3 epochs at batch size 4 (750 iterations), the workload the models.yaml times describe.
Results go to ~/.voice/bench.json; `voice setup` shows measured times when they exist.
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from . import config, hardware
from .prompts import messages

WORDS = ("thanks for the time today we can move the demo to next week and loop in the team on pricing "
         "the pilot covers three months with onboarding support and a weekly check in for the first month").split()
REF_ITERS = math.ceil(1000 * 3 / 4)


def _text(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n)).capitalize() + "."


def _dataset(folder: Path, n: int = 64) -> None:
    rng = random.Random(7)
    rows = [{"messages": messages(_text(rng, 110), "email", None, _text(rng, 110))} for _ in range(n)]
    for split, data in (("train", rows), ("valid", rows[:8])):
        (folder / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in data) + "\n")


def bench_model(model_id: str, tier: str, iters: int = 30, warmup: int = 10) -> dict[str, Any]:
    repo, _ = hardware.resolve_repo(model_id, tier, "mlx")
    size = hardware.load_catalog()["models"][model_id].get("size_b", 1)
    with tempfile.TemporaryDirectory() as tmp:
        tmpd = Path(tmp)
        _dataset(tmpd)
        cfg = {"model": repo, "train": True, "data": str(tmpd), "adapter_path": str(tmpd / "adapters"),
               "fine_tune_type": "lora", "batch_size": 4, "iters": iters, "learning_rate": 1e-4, "num_layers": 16,
               "mask_prompt": True, "max_seq_length": 1024, "grad_checkpoint": size >= 3, "steps_per_report": 5,
               "steps_per_eval": 10_000, "val_batches": 1, "save_every": 10_000, "seed": 7,
               "lora_parameters": {"rank": 16, "scale": 20.0, "dropout": 0.05}}
        (tmpd / "cfg.yaml").write_text(yaml.safe_dump(cfg))
        marks: dict[int, float] = {}
        proc = subprocess.Popen([sys.executable, "-m", "mlx_lm", "lora", "-c", str(tmpd / "cfg.yaml")],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                env={**__import__("os").environ, "NO_COLOR": "1", "TERM": "dumb"})
        from .train import ANSI, LOSS, TRAIN_ROW
        tail = []
        for line in proc.stdout:
            tail = (tail + [line])[-20:]
            clean = ANSI.sub("", line)
            m = LOSS.search(clean)
            it = int(m.group(1)) if m and m.group(2) == "Train" else None
            if it is None:
                m2 = TRAIN_ROW.match(clean)
                it = int(m2.group(1)) if m2 else None
            if it is not None:
                marks.setdefault(it, time.time())
        proc.wait()
    if proc.returncode != 0 or warmup not in marks or iters not in marks:
        return {"model": model_id, "ok": False, "error": "".join(tail)[-600:]}
    per_iter = (marks[iters] - marks[warmup]) / (iters - warmup)
    return {"model": model_id, "ok": True, "repo": repo, "sec_per_iter": round(per_iter, 3),
            "est_minutes_1000_msgs": round(per_iter * REF_ITERS / 60, 1)}


def bench(models: list[str] | None = None, iters: int = 30) -> dict[str, Any]:
    machine = hardware.detect()
    if machine.backend != "mlx" or not machine.tier:
        return {"ok": False, "error": "voice bench measures MLX training on Apple Silicon."}
    cat = hardware.load_catalog()
    ids = models or [m for m in cat["order"] if hardware.check_model(m, machine.tier)[0]]
    results = [bench_model(m, machine.tier, iters) for m in ids]
    out = {"ok": True, "machine": machine.to_dict(), "tier": machine.tier,
           "measured_at": datetime.now().isoformat(timespec="seconds"),
           "workload": "1,000 messages x 3 epochs, ~300 tokens each, batch 4, LoRA rank 16",
           "results": results}
    path = config.home() / "bench.json"
    config.home().mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    out["saved"] = str(path)
    return out


def measured_minutes() -> dict[str, float]:
    """Measured minutes per model for this machine, if `voice bench` has been run."""
    p = config.home() / "bench.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    if data.get("tier") != hardware.detect().tier:
        return {}
    return {r["model"]: r["est_minutes_1000_msgs"] for r in data.get("results", []) if r.get("ok")}
