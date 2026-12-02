"""voice export: merge the LoRA adapter into the base model and package it for other local runtimes.

  hf    merged Hugging Face safetensors folder (MLX-trained models)
  gguf  that folder converted to GGUF and quantized, plus an Ollama Modelfile; runs in llama.cpp, Ollama, LM Studio

GGUF needs llama.cpp installed (`brew install llama.cpp` on macOS). The converter script is taken from the same
llama.cpp commit as the installed binaries, so the file format always matches.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

from . import config
from .humanize import resolve_model
from .prompts import SYSTEM

QUANTS = ("Q4_K_M", "Q5_K_M", "Q8_0", "F16")


def _llama_commit() -> str | None:
    for cmd in (["llama-quantize", "--version"], ["llama", "version"], ["llama-cli", "--version"]):
        if not shutil.which(cmd[0]):
            continue
        out = subprocess.run(cmd, capture_output=True, text=True)
        m = re.search(r"commit ([0-9a-f]{7,40})", out.stdout + out.stderr)
        if m:
            return m.group(1)
    return None


def ensure_converter() -> tuple[Path | None, str]:
    """Return the folder holding convert_hf_to_gguf.py for the installed llama.cpp, downloading it if needed."""
    if not shutil.which("llama-quantize"):
        hint = "brew install llama.cpp" if sys.platform == "darwin" else "install llama.cpp (https://github.com/ggml-org/llama.cpp)"
        return None, f"llama.cpp is not installed; run: {hint}"
    commit = _llama_commit() or "master"
    tools = config.home() / "tools" / f"llama.cpp-{commit}"
    if (tools / "convert_hf_to_gguf.py").exists():
        return tools, commit
    url = f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{commit}"
    data = urllib.request.urlopen(url, timeout=300).read()
    keep = ("convert_hf_to_gguf.py", "gguf-py/", "conversion/")
    tools.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        members = []
        for m in tar.getmembers():
            rel = m.name.split("/", 1)[1] if "/" in m.name else ""
            if rel.startswith(keep) or rel == keep[0]:
                m.name = rel
                members.append(m)
        tar.extractall(tools, members=members, filter="data")
    return tools, commit


def _run(cmd: list[str], log: Path, env: dict | None = None, cwd: Path | None = None) -> bool:
    with log.open("a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd).returncode == 0


def modelfile(gguf_name: str) -> str:
    return (
        f"FROM ./{gguf_name}\n"
        f'SYSTEM """{SYSTEM}"""\n'
        "PARAMETER temperature 0.7\n"
        "PARAMETER top_p 0.95\n"
        "PARAMETER repeat_penalty 1.15\n"
    )


def export(model: str | None = None, fmt: str = "gguf", quant: str = "Q4_K_M", ollama_name: str | None = None) -> dict[str, Any]:
    rec = resolve_model(model)
    if not rec:
        return {"ok": False, "error": "No trained model. Run voice_train first."}
    if rec.get("backend") != "mlx":
        return {"ok": False, "error": "export currently supports MLX-trained models (NVIDIA adapters are already PEFT/HF format)."}
    if fmt not in ("hf", "gguf"):
        return {"ok": False, "error": "format must be hf or gguf"}
    quant = quant.upper()
    if quant not in QUANTS:
        return {"ok": False, "error": f"quant must be one of {', '.join(QUANTS)}"}

    out = config.models_dir() / rec["id"] / "export"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "export.log"
    fused = out / "hf"
    if not (fused / "config.json").exists():
        cmd = [sys.executable, "-m", "mlx_lm", "fuse", "--model", rec["repo"], "--adapter-path", rec["adapter_path"],
               "--save-path", str(fused)]
        if rec.get("quant_4bit") or "4bit" in rec["repo"].lower():
            cmd.append("--dequantize")
        if not _run(cmd, log):
            return {"ok": False, "error": "merging the adapter failed", "log": str(log)}
    result: dict[str, Any] = {"ok": True, "model": rec["id"], "hf": str(fused)}
    if fmt == "hf":
        return result

    tools, commit = ensure_converter()
    if not tools:
        return {"ok": False, "error": commit, "hf": str(fused)}
    f16 = out / f"{rec['id']}-F16.gguf"
    env = {**os.environ, "PYTHONPATH": f"{tools / 'gguf-py'}{os.pathsep}{tools}"}
    if not f16.exists():
        if not _run([sys.executable, str(tools / "convert_hf_to_gguf.py"), str(fused), "--outfile", str(f16), "--outtype", "f16"], log, env):
            return {"ok": False, "error": "GGUF conversion failed (the converter needs torch, transformers, sentencepiece)", "log": str(log)}
    final = f16
    if quant != "F16":
        final = out / f"{rec['id']}-{quant}.gguf"
        if not _run(["llama-quantize", str(f16), str(final), quant], log):
            return {"ok": False, "error": "quantizing failed", "log": str(log)}
        f16.unlink(missing_ok=True)
    (out / "Modelfile").write_text(modelfile(final.name))
    name = ollama_name or f"voice-{rec['catalog_id']}"
    result.update({
        "gguf": str(final), "size_gb": round(final.stat().st_size / 1e9, 2), "llama_cpp_commit": commit,
        "modelfile": str(out / "Modelfile"),
        "ollama": f"cd {out} && ollama create {name} -f Modelfile",
        "llama_cpp": f"llama-cli -m {final} --jinja -sys \"$(voice export --print-system)\" -p 'Channel: message\\nDraft:\\n...'",
        "prompt_format": "Send drafts as: 'Channel: <channel>\\nDraft:\\n<your draft>' (the format the model was trained on).",
    })
    if ollama_name and shutil.which("ollama"):
        result["ollama_created"] = _run(["ollama", "create", name, "-f", "Modelfile"], log, cwd=out)
    return result
