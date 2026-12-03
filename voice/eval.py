"""voice_eval: fully automatic scorecard on held-out messages (SPEC §4 step 5).

Call 1 (no answers): humanizes every held-out AI-style draft with the fine-tune and with a local
style-prompt baseline, scores style distance, AI-detector and fact lock, and returns
  - `judge`: shuffled (real, humanized) pairs for the agent's "is it me?" test
  - `baseline_tasks`: the same style prompt for the agent (a big model) to answer
Call 2 (judge_answers and/or baseline_outputs): finalizes pass/fail and the suggested fix.
"""
from __future__ import annotations

import json
import random
import re
import statistics
from collections import Counter
from datetime import datetime
from typing import Any

from . import config, hardware
from .detector import detector_name, scores as ai_scores
from .factlock import check
from .humanize import backend_for, resolve_model, rewrite
from .prepare import test_items, train_texts
from .prompts import SPLIT, messages, style_prompt

TARGETS = {"judge_accuracy_max": 0.60, "regen_fail_rate_max": 0.10, "fact_lock_kept": 1.0}
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
GREET = re.compile(r"^\s*(hi|hey|hello|dear|hola|buen[oa]s|che|ey|yo|good (morning|afternoon))\b", re.I)
SIGNOFF = re.compile(r"(best|cheers|thanks|thank you|regards|saludos|abrazo|gracias|talk soon|un abrazo)[,!.]?\s*(\n.{0,40})?\s*$", re.I)
WORD = re.compile(r"[a-záéíóúñü']+", re.I)


# ---- style metrics -----------------------------------------------------------------------
def features(text: str) -> dict[str, float]:
    t = text.replace(SPLIT, "\n").strip()
    words = WORD.findall(t.lower())
    n = max(1, len(t))
    return {
        "words": len(words),
        "parts": max(1, len([p for p in text.split(SPLIT) if p.strip()])),
        "punct_rate": sum(t.count(c) for c in ".,;:") / n,
        "exclaim": float("!" in t),
        "question": float("?" in t),
        "emoji": float(bool(EMOJI.search(t))),
        "lower_start": float(bool(t[:1]) and t[:1].islower()),
        "ends_period": float(t.rstrip()[-1:] == "."),
        "greeting": float(bool(GREET.search(t))),
        "signoff": float(bool(SIGNOFF.search(t))),
    }


def similarity(out: str, real: str, user_vocab: set[str]) -> float:
    """0..1, how close `out` is to the user's real message in style (not content)."""
    a, b = features(out), features(real)
    length = min(a["words"], b["words"]) / max(a["words"], b["words"], 1)
    parts = min(a["parts"], b["parts"]) / max(a["parts"], b["parts"])
    punct = 1 - min(1.0, abs(a["punct_rate"] - b["punct_rate"]) * 20)
    flags = ["exclaim", "emoji", "lower_start", "ends_period", "greeting", "signoff"]
    agree = sum(a[f] == b[f] for f in flags) / len(flags)
    wo = set(WORD.findall(out.lower()))
    wr = set(WORD.findall(real.lower()))
    vo = len(wo & user_vocab) / max(1, len(wo))
    vr = len(wr & user_vocab) / max(1, len(wr))
    vocab = 1 - min(1.0, abs(vo - vr) * 2)
    return round(0.25 * length + 0.1 * parts + 0.15 * punct + 0.3 * agree + 0.2 * vocab, 4)


def user_vocab(texts: list[str], top: int = 400) -> set[str]:
    c = Counter(w for t in texts for w in WORD.findall(t.lower()))
    return {w for w, _ in c.most_common(top)}


def system_scores(outputs: dict[str, str], items: dict[str, dict], vocab: set[str]) -> dict[str, Any]:
    sims, facts_ok = [], []
    for mid, out in outputs.items():
        it = items[mid]
        sims.append(similarity(out, it["real"], vocab))
        facts_ok.append(check(it["ai"], out.replace(SPLIT, "\n")).ok)
    ais = ai_scores([o.replace(SPLIT, "\n") for o in outputs.values()])
    if not sims:
        return {}
    style = statistics.mean(sims)
    ai = statistics.mean(ais)
    return {"n": len(sims), "style_similarity": round(style, 3), "ai_score": round(ai, 3),
            "fact_lock_rate": round(sum(facts_ok) / len(facts_ok), 3),
            "voice_score": round(0.7 * style + 0.3 * (1 - ai), 3)}


def _sample_across_channels(items: list[dict], limit: int) -> list[dict]:
    """Evaluate every channel, not just the first one in the file: round-robin over channels, fixed seed."""
    if len(items) <= limit:
        return items
    by: dict[str, list[dict]] = {}
    for it in items:
        by.setdefault(it["channel"], []).append(it)
    rng = random.Random(7)
    for group in by.values():
        rng.shuffle(group)
    out: list[dict] = []
    while len(out) < limit:
        for group in by.values():
            if group and len(out) < limit:
                out.append(group.pop())
    return out


def channel_scores(outputs: dict[str, str], items: dict[str, dict], vocab: set[str]) -> dict[str, float]:
    """Voice score per channel (same formula as system_scores), so humanize can route each channel to the
    model that writes it best."""
    by: dict[str, dict[str, str]] = {}
    for mid, out in outputs.items():
        if mid in items:
            by.setdefault(items[mid]["channel"], {})[mid] = out
    return {ch: system_scores(outs, items, vocab)["voice_score"] for ch, outs in by.items() if outs}


# ---- run -----------------------------------------------------------------------------------
def _run_path(model_id: str):
    return config.models_dir() / model_id / "eval.json"


def evaluate(model: str | None = None, limit: int = 30, judge_answers: dict | None = None,
             baseline_outputs: dict | None = None, n_judge: int = 10, max_tries: int = 3) -> dict[str, Any]:
    st = config.load_state()
    if not model and st.get("last_trained"):
        last = next((m for m in st.get("models", []) if m["id"] == st["last_trained"]), None)
        if last and not last.get("eval"):
            model = last["id"]  # evaluate the model that was just trained, not the old default
    rec = resolve_model(model)
    if not rec:
        return {"ok": False, "error": "No trained model. Run voice_train first."}
    if judge_answers or baseline_outputs:
        return _finalize(rec, judge_answers or {}, baseline_outputs or {})

    items = _sample_across_channels(test_items(), limit)
    if not items:
        return {"ok": False, "error": "No held-out pairs. Add AI-style versions for test items with voice_add_pairs."}
    by_id = {it["id"]: it for it in items}
    train = train_texts()
    vocab = user_vocab([r["text"] for r in train])
    examples_by_channel: dict[str, list[str]] = {}
    for r in train:
        examples_by_channel.setdefault(r["channel"], []).append(r["text"])

    def examples(ch: str, k: int = 8) -> list[str]:
        pool = examples_by_channel.get(ch) or [r["text"] for r in train]
        return [e[:600] for e in random.Random(ch).sample(pool, min(k, len(pool)))]

    ft_backend = backend_for(rec, adapter=True)
    base_backend = backend_for(rec, adapter=False)
    ft_out, base_out = {}, {}
    first_try, regen_fail = 0, 0
    failures: list[dict] = []
    for it in items:
        ch, ctx = it["channel"], it["context"]
        r = rewrite(ft_backend, lambda d: messages(d, ch, ctx), it["ai"], max_tries=max_tries)
        if r["good"]:
            ft_out[it["id"]] = r["good"][0]["text"]
            first_try += r["first_try_ok"]
        else:
            regen_fail += 1
            ft_out[it["id"]] = it["ai"]  # fact lock fallback: the draft goes out unchanged
            failures.append({"id": it["id"], "attempts": r["bad"]})
        b = rewrite(base_backend, lambda d: style_prompt(examples(ch), d, ch), it["ai"], max_tries=max_tries)
        base_out[it["id"]] = (b["good"] or b["bad"])[0]["text"]

    scores = {
        "draft (AI-style input)": system_scores({k: by_id[k]["ai"] for k in by_id}, by_id, vocab),
        "fine-tune": system_scores(ft_out, by_id, vocab),
        "baseline: base model + style prompt": system_scores(base_out, by_id, vocab),
        "real held-out messages": system_scores({k: by_id[k]["real"] for k in by_id}, by_id, vocab),
    }
    n = len(items)
    # judge pairs: real vs fine-tune, random order
    rng = random.Random(datetime.now().timestamp())
    jitems = rng.sample(items, min(n_judge, n))
    pairs, key = [], {}
    for i, it in enumerate(jitems):
        pid = f"p{i + 1}"
        real_first = rng.random() < 0.5
        a, b = (it["real"], ft_out[it["id"]]) if real_first else (ft_out[it["id"]], it["real"])
        pairs.append({"pair_id": pid, "channel": it["channel"], "a": a.replace(SPLIT, " / "), "b": b.replace(SPLIT, " / ")})
        key[pid] = "a" if real_first else "b"
    btasks = [{"id": it["id"], "channel": it["channel"], "draft": it["ai"]} for it in items[:10]]
    run = {"model": rec["id"], "at": datetime.now().isoformat(timespec="seconds"), "n": n,
           "first_try_fact_lock": round(first_try / n, 3), "regen_fail_rate": round(regen_fail / n, 3),
           "scores": scores, "judge_key": key, "outputs": ft_out, "baseline_local": base_out,
           "baseline_task_ids": [t["id"] for t in btasks], "detector": detector_name(),
           "fact_lock_failures": failures, "by_channel": channel_scores(ft_out, by_id, vocab)}
    _run_path(rec["id"]).write_text(json.dumps(run, indent=2, ensure_ascii=False))
    verdict = _verdict(rec, run, judge_acc=None, agent_base=None)
    _save_eval(rec, run, verdict)
    return {
        "ok": True, "model": rec["id"], "scorecard": _scorecard(run, None, None), **verdict,
        "judge": {
            "instructions": ("Read the real examples. For each pair, one message is real and one was generated. "
                             "Answer which one is real ('a' or 'b'). Judge honestly; do not look for "
                             "placeholder artifacts. Then call voice_eval with judge_answers={pair_id: 'a'|'b'}."),
            "real_examples": [e for e in examples("email", 3) + examples("whatsapp", 2)][:5],
            "pairs": pairs,
        },
        "baseline_tasks": {
            "instructions": ("You are the 'big model + style prompt' baseline. Using only the examples below, "
                             "rewrite each draft in this person's voice, keeping every fact and placeholder. "
                             "Pass the results as baseline_outputs={id: text} in the same voice_eval call as judge_answers."),
            "examples": examples("email", 6),
            "drafts": btasks,
        },
        "next": "Answer the judge pairs and baseline tasks, then call voice_eval(judge_answers=..., baseline_outputs=...).",
    }


def _finalize(rec: dict, answers: dict, baseline_outputs: dict) -> dict[str, Any]:
    p = _run_path(rec["id"])
    if not p.exists():
        return {"ok": False, "error": "No eval run for this model yet. Call voice_eval without answers first."}
    run = json.loads(p.read_text())
    judge_acc = None
    if answers:
        graded = [str(answers[k]).strip().lower()[:1] == v for k, v in run["judge_key"].items() if k in answers]
        judge_acc = round(sum(graded) / len(graded), 3) if graded else None
        run["judge_accuracy"] = judge_acc
    agent_base = None
    if baseline_outputs:
        items = {it["id"]: it for it in test_items()}
        vocab = user_vocab([r["text"] for r in train_texts()])
        outs = {k: v for k, v in baseline_outputs.items() if k in items}
        agent_base = system_scores(outs, items, vocab)
        agent_base["finetune_same_items"] = system_scores({k: run["outputs"][k] for k in outs if k in run["outputs"]}, items, vocab)
        run["agent_baseline"] = agent_base
    p.write_text(json.dumps(run, indent=2, ensure_ascii=False))
    verdict = _verdict(rec, run, judge_acc, agent_base)
    _save_eval(rec, run, verdict)
    return {"ok": True, "model": rec["id"], "scorecard": _scorecard(run, judge_acc, agent_base), **verdict}


def _scorecard(run: dict, judge_acc, agent_base) -> dict:
    s = {"held_out": run["n"], "detector": run["detector"], "systems": run["scores"],
         "fact_lock": {"kept": 1.0, "first_try": run["first_try_fact_lock"], "regen_fail_rate": run["regen_fail_rate"]}}
    if judge_acc is not None:
        s["judge_accuracy"] = judge_acc
    if agent_base:
        s["agent_baseline"] = agent_base
    return s


def _verdict(rec: dict, run: dict, judge_acc, agent_base) -> dict[str, Any]:
    ft = run["scores"]["fine-tune"]
    real = run["scores"]["real held-out messages"]
    local = run["scores"]["baseline: base model + style prompt"]
    checks: dict[str, Any] = {}
    if agent_base and agent_base.get("finetune_same_items"):
        checks["beats_baseline"] = agent_base["finetune_same_items"]["voice_score"] > agent_base["voice_score"]
        baseline_used = "agent (big model + style prompt)"
    else:
        checks["beats_baseline"] = ft["voice_score"] > local["voice_score"]
        baseline_used = "local base model + style prompt"
    checks["fact_lock"] = run["regen_fail_rate"] <= TARGETS["regen_fail_rate_max"]
    checks["ai_detector"] = ft["ai_score"] <= max(0.3, real["ai_score"] + 0.1)
    if judge_acc is not None:
        checks["is_it_me_judge"] = judge_acc <= TARGETS["judge_accuracy_max"]
    passed = all(checks.values())
    pending = judge_acc is None
    return {"pass": passed and not pending, "pending_judge": pending, "checks": checks,
            "baseline_used": baseline_used, "suggested_fix": None if passed else _fix(rec, run, checks)}


def _fix(rec: dict, run: dict, checks: dict) -> dict:
    n_train = rec.get("train_examples", 0)
    machine = hardware.detect()
    if n_train < 150:
        return {"action": "more_data", "why": f"only {n_train} training pairs",
                "do": "Collect more sources into ~/.voice/raw, re-run voice_prepare, add pairs, retrain."}
    if not checks.get("fact_lock", True) and rec["epochs"] < 5:
        return {"action": "more_epochs", "why": "model often breaks facts",
                "tool": "voice_train", "args": {"base_model": rec["catalog_id"], "epochs": rec["epochs"] + 2}}
    if rec["epochs"] < 5:
        return {"action": "more_epochs", "why": "style not close enough yet",
                "tool": "voice_train", "args": {"base_model": rec["catalog_id"], "epochs": rec["epochs"] + 2}}
    nxt = hardware.next_model_up(rec["catalog_id"], machine.tier) if machine.tier else None
    if nxt:
        return {"action": "bigger_model", "why": "more epochs did not get there",
                "tool": "voice_train", "args": {"base_model": nxt, "epochs": 3}}
    return {"action": "more_data", "why": "largest model that fits this machine already tried",
            "do": "Collect more (recent, outbound) messages, then retrain. Report honestly if the baseline still wins."}


def _save_eval(rec: dict, run: dict, verdict: dict) -> None:
    st = config.load_state()
    summary = {"at": run["at"], "pass": verdict["pass"], "checks": verdict["checks"],
               "voice_score": run["scores"]["fine-tune"]["voice_score"],
               "judge_accuracy": run.get("judge_accuracy"), "by_channel": run.get("by_channel", {})}
    for m in st.get("models", []):
        if m["id"] != rec["id"]:
            continue
        prior = m.get("eval") or {}
        # The "is it me?" verdict belongs to the model, not the run: an automatic-only re-run keeps it.
        if summary["judge_accuracy"] is None and prior.get("judge_accuracy") is not None:
            summary["judge_accuracy"] = prior["judge_accuracy"]
            summary["checks"] = {**summary["checks"], "is_it_me_judge": prior["judge_accuracy"] <= TARGETS["judge_accuracy_max"]}
            summary["pass"] = all(summary["checks"].values())
        m["eval"] = summary
    # default = best passing model, then models with a judge verdict, then best voice_score
    scored = [m for m in st.get("models", []) if m.get("eval")]
    if scored:
        best = max(scored, key=lambda m: (m["eval"]["pass"], m["eval"].get("judge_accuracy") is not None,
                                          m["eval"]["voice_score"]))
        st["default_model"] = best["id"]
    st["last_eval"] = {"model": rec["id"], **summary}
    config.save_state(st)
