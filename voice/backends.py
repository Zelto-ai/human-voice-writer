"""Local inference backends: MLX (Apple Silicon), Transformers+PEFT (NVIDIA), and a fake one for tests.

VOICE_BACKEND=fake forces the fake backend (no model download, deterministic output).
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Protocol

THINK = re.compile(r"<think>.*?</think>\s*", re.S)


class Backend(Protocol):
    def generate(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 512) -> str: ...


def _clean(text: str) -> str:
    text = THINK.sub("", text)
    text = text.replace("<think>", "").replace("</think>", "")
    return text.strip()


class MLXBackend:
    def __init__(self, repo: str, adapter_path: str | None = None) -> None:
        from mlx_lm import load
        # Offline first: after setup the base weights are cached, so humanize never needs the network.
        prev = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        try:
            self.model, self.tok = load(repo, adapter_path=adapter_path)
        except Exception:
            if prev is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev
            self.model, self.tok = load(repo, adapter_path=adapter_path)  # not cached yet: download once

    def _prompt(self, messages: list[dict]) -> str:
        try:
            return self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def generate(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 512) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler
        out = generate(self.model, self.tok, prompt=self._prompt(messages), max_tokens=max_tokens,
                       sampler=make_sampler(temp=temperature, top_p=0.95),
                       logits_processors=make_logits_processors(repetition_penalty=1.15, repetition_context_size=64),
                       verbose=False)
        return _clean(out)


class CudaBackend:
    """Transformers + PEFT on a local NVIDIA GPU. Written to the documented APIs but not verified
    on real hardware in v0 (see README)."""

    def __init__(self, repo: str, adapter_path: str | None = None, quant_4bit: bool = False) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        kw = {"torch_dtype": torch.bfloat16, "device_map": "cuda"}
        if quant_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        self.tok = AutoTokenizer.from_pretrained(adapter_path or repo)
        model = AutoModelForCausalLM.from_pretrained(repo, **kw)
        if adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
        self.model = model.eval()

    def generate(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 512) -> str:
        import torch
        try:
            prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        ids = self.tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                      temperature=max(temperature, 1e-3), top_p=0.95, repetition_penalty=1.15)
        return _clean(self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))


class FakeBackend:
    """Deterministic stand-in: returns the draft, casually rewritten. For tests and dry runs only."""

    def __init__(self, *_, **__) -> None:
        pass

    def generate(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 512) -> str:
        user = messages[-1]["content"]
        draft = user.split("Draft:\n", 1)[-1]
        draft = re.sub(r"(?i)i hope (this|you).*?(well|great)[.!]\s*", "", draft)
        draft = re.sub(r"(?i)\b(best regards|kind regards|sincerely),?", "cheers", draft)
        return draft.strip()


def backend_name() -> str:
    forced = os.environ.get("VOICE_BACKEND")
    if forced:
        return forced
    from .hardware import detect
    return detect().backend or "none"


@lru_cache(maxsize=3)
def get_backend(repo: str, adapter_path: str | None = None, quant_4bit: bool = False) -> Backend:
    name = backend_name()
    if name == "fake":
        return FakeBackend()
    if name == "mlx":
        return MLXBackend(repo, adapter_path)
    if name == "cuda":
        return CudaBackend(repo, adapter_path, quant_4bit)
    raise RuntimeError("No local backend: needs Apple Silicon (MLX) or an NVIDIA GPU.")
