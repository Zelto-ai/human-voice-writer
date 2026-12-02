"""voice_train: local LoRA fine-tune. MLX on Apple Silicon, Unsloth/TRL on NVIDIA. Never cloud."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from . import config, hardware
from .backends import backend_name
from .prepare import build_training_files

LOSS = re.compile(r"Iter (\d+): (Train|Val) loss ([\d.]+)")  # mlx_lm < 0.30
ANSI = re.compile(r"\x1b\[[0-9;]*m")
VAL_ROW = re.compile(r"^\s*(\d+)\s+val\s+([\d.]+)")  # mlx_lm >= 0.30 table
TRAIN_ROW = re.compile(r"^\s*(\d+)\s+([\d.]+)\s+\S+\s+\d+")


def parse_loss_line(line: str, losses: dict, recent: list) -> None:
    line = ANSI.sub("", line)
    m = LOSS.search(line)
    if m:
        kind, v = m.group(2).lower(), float(m.group(3))
    elif (m := VAL_ROW.match(line)):
        kind, v = "val", float(m.group(2))
    elif (m := TRAIN_ROW.match(line)):
        kind, v = "train", float(m.group(2))
    else:
        return
    if kind == "train":
        recent.append(v)
        del recent[:-5]
        losses["train"] = round(sum(recent) / len(recent), 4)  # mean of the last 5 reports
    else:
        losses["val"] = v


def _channels() -> dict:
    p = config.dataset_dir() / "stats.json"
    return json.loads(p.read_text()).get("channels", {}) if p.exists() else {}


def _counts() -> dict[str, int]:
    d = config.dataset_dir()
    return {k: len(config.read_jsonl(d / f"{k}.jsonl")) for k in ("train", "valid", "test")}


def _pick_model(base_model: str | None, machine: hardware.Machine) -> tuple[str | None, str]:
    st = config.load_state()
    mid = base_model or st.get("setup", {}).get("model") or hardware.default_model(machine.tier)
    if not mid:
        return None, machine.reason or "unsupported machine"
    ok, note = hardware.check_model(mid, machine.tier)
    if not ok:
        return None, f"refused: {note}"
    return mid, note


def train(base_model: str | None = None, epochs: int = 3, learning_rate: float = 1e-4, rank: int = 16,
          wait: bool = True, max_seq_length: int = 1024) -> dict[str, Any]:
    machine = hardware.detect()
    backend = backend_name()
    if backend == "fake":
        machine.tier = machine.tier or "mac16"
    mid, note = _pick_model(base_model, machine)
    if not mid:
        return {"ok": False, "error": note, "machine": machine.to_dict()}

    files = build_training_files()
    if files["train"] < 1:
        return {"ok": False, "error": "No training pairs yet. Run voice_prepare and voice_add_pairs first."}

    if not wait:
        return _spawn(mid, epochs, learning_rate, rank)

    repo, quant = hardware.resolve_repo(mid, machine.tier, backend if backend != "fake" else "mlx")
    name = f"{mid}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out = config.models_dir() / name
    out.mkdir(parents=True, exist_ok=True)
    batch = max(1, min(4, files["train"]))
    iters = max(10, math.ceil(epochs * files["train"] / batch))
    t0 = time.time()
    log = out / "train.log"

    if backend == "fake":
        (out / "adapters.safetensors").write_text("fake")
        losses = {"train": 1.0, "val": 1.1}
    elif backend == "mlx":
        losses = _train_mlx(repo, out, batch, iters, learning_rate, rank, max_seq_length, mid, log)
    elif backend == "cuda":
        losses = _train_cuda(repo, out, epochs, learning_rate, rank, max_seq_length, quant, log)
    else:
        return {"ok": False, "error": "No local GPU backend available."}
    if "error" in losses:
        return {"ok": False, "error": losses["error"], "log": str(log)}

    minutes = round((time.time() - t0) / 60, 1)
    rec = {"id": name, "catalog_id": mid, "repo": repo, "quant_4bit": quant, "backend": backend,
           "adapter_path": str(out), "epochs": epochs, "learning_rate": learning_rate, "rank": rank,
           "train_examples": files["train"], "loss": losses, "minutes": minutes,
           "channels": _channels(),
           "trained_at": datetime.now().isoformat(timespec="seconds")}
    (out / "meta.json").write_text(json.dumps(rec, indent=2))
    st = config.load_state()
    st.setdefault("models", []).append(rec)
    st["last_trained"] = name  # voice_eval with no model evaluates this one next
    if not st.get("default_model"):
        st["default_model"] = name
    config.save_state(st)
    return {"ok": True, "model": name, "base": mid, "loss": losses, "minutes": minutes, "note": note,
            "next": f"Call voice_eval (model={name})."}


def _train_mlx(repo, out: Path, batch, iters, lr, rank, max_seq, mid, log: Path) -> dict:
    size = hardware.load_catalog()["models"][mid].get("size_b", 1)
    cfg = {
        "model": repo, "train": True, "data": str(config.dataset_dir()), "adapter_path": str(out),
        "fine_tune_type": "lora", "batch_size": batch, "iters": iters, "learning_rate": lr,
        "num_layers": 16, "mask_prompt": True, "max_seq_length": max_seq, "grad_checkpoint": size >= 3,
        "steps_per_report": max(1, min(10, iters // 10)), "steps_per_eval": max(10, iters // 4),
        "val_batches": -1, "save_every": max(iters, 100), "seed": 7,
        "lora_parameters": {"rank": rank, "scale": 20.0, "dropout": 0.05},
    }
    cfg_path = out / "lora.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    losses: dict[str, float] = {}
    recent: list[float] = []
    env = {**os.environ, "NO_COLOR": "1", "TERM": "dumb"}
    with log.open("w") as lf:
        proc = subprocess.Popen([sys.executable, "-m", "mlx_lm", "lora", "-c", str(cfg_path)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            parse_loss_line(line, losses, recent)
        proc.wait()
    if proc.returncode != 0:
        tail = log.read_text()[-1500:]
        return {"error": f"mlx_lm lora failed (exit {proc.returncode}): {tail}"}
    return losses


def _train_cuda(repo, out: Path, epochs, lr, rank, max_seq, quant, log: Path) -> dict:
    cfg = {"repo": repo, "out": str(out), "data": str(config.dataset_dir()), "epochs": epochs,
           "learning_rate": lr, "rank": rank, "max_seq_length": max_seq, "load_in_4bit": quant}
    cfg_path = out / "cuda.json"
    cfg_path.write_text(json.dumps(cfg))
    with log.open("w") as lf:
        rc = subprocess.call([sys.executable, "-m", "voice.train_cuda", str(cfg_path)], stdout=lf, stderr=subprocess.STDOUT)
    if rc != 0:
        return {"error": f"CUDA training failed (exit {rc}): {log.read_text()[-1500:]}"}
    res = out / "losses.json"
    return json.loads(res.read_text()) if res.exists() else {}


def _spawn(mid: str, epochs: int, lr: float, rank: int) -> dict:
    job = f"job-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    log = config.home() / f"{job}.log"
    cmd = [sys.executable, "-m", "voice.cli", "train", "--model", mid, "--epochs", str(epochs),
           "--learning-rate", str(lr), "--rank", str(rank)]
    with log.open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, env=os.environ.copy())
    st = config.load_state()
    st.setdefault("jobs", {})[job] = {"pid": proc.pid, "log": str(log), "base": mid,
                                      "started": datetime.now().isoformat(timespec="seconds")}
    config.save_state(st)
    return {"ok": True, "job": job, "log": str(log), "next": "Poll voice_status until the job is done, then voice_eval."}


def job_status(job: dict) -> str:
    try:
        os.kill(job["pid"], 0)
        return "running"
    except OSError:
        log = Path(job["log"])
        text = log.read_text()[-2000:] if log.exists() else ""
        return "done" if '"ok": true' in text else "failed"
