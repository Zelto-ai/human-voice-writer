"""voice_prepare + voice_add_pairs: import → parse → bursts → de-identify → dedupe → split → pairs."""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from . import config
from .channels import kind as channel_kind
from .channels import profiles as channel_profiles
from .deid import PLACEHOLDER, Deidentifier, leak_candidates, sensitive_category
from .factlock import facts
from .ingest import import_all
from .ingest import Turn, group_turns
from .prompts import join_parts, messages

MIN_WORDS = 2
MAX_CHARS = 3000
BATCH = 40
DEFAULT_TRAIN_PAIRS = 600


def _paths() -> dict[str, Path]:
    d = config.dataset_dir()
    return {
        "messages": d / "messages.jsonl",
        "pairs": d / "pairs.jsonl",
        "todo": d / "pairs_todo.jsonl",
        "deid": d / "deid_state.json",
        "stats": d / "stats.json",
        "train": d / "train.jsonl",
        "valid": d / "valid.jsonl",
        "test": d / "test.jsonl",
    }


def _id(t: Turn) -> str:
    return hashlib.sha1(f"{t.source}|{t.thread}|{t.ts}|{t.parts[0][:200]}".encode()).hexdigest()[:12]


def _norm_key(text: str) -> str:
    return re.sub(r"\W+", " ", PLACEHOLDER.sub("<>", text.lower())).strip()


def _is_test(mid: str, holdout: float) -> bool:
    return int(hashlib.sha1(("split:" + mid).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < holdout


def _identity(user_name, user_emails, company, keep) -> dict:
    st = config.load_state()
    u = st.get("user", {})
    if user_name:
        u["name"] = user_name
    if user_emails:
        u["emails"] = sorted(set(u.get("emails", []) + list(user_emails)))
    if company:
        u["company"] = company
    if keep:
        u["keep"] = sorted(set(u.get("keep", []) + list(keep)))
    st["user"] = u
    config.save_state(st)
    return u


def prepare(
    user_name: str | None = None,
    user_emails: list[str] | None = None,
    company: str | None = None,
    keep: list[str] | None = None,
    extra_redact: list[str] | None = None,
    keep_raw: bool = False,
    max_messages: int = 2000,
    holdout: float = 0.12,
    drop_categories: list[str] | None = None,
    use_ner: bool = True,
    pairs_target: int = DEFAULT_TRAIN_PAIRS,
) -> dict[str, Any]:
    config.ensure_dirs()
    P = _paths()
    user = _identity(user_name, user_emails, company, keep)
    # extra_redact terms persist, so later runs (and newly added raw files) keep applying them
    st = config.load_state()
    all_extra = sorted(set(st.get("user", {}).get("extra_redact", [])) | set(extra_redact or []))
    if extra_redact:
        st.setdefault("user", {})["extra_redact"] = all_extra
        config.save_state(st)
    user_ids = [x for x in [user.get("name"), *user.get("emails", []), *user.get("keep", [])] if x]
    keep_terms = [x for x in [user.get("name"), user.get("company"), *user.get("keep", [])] if x]
    keep_domains = sorted({e.split("@", 1)[1] for e in user.get("emails", []) if "@" in e
                           and e.split("@", 1)[1] not in ("gmail.com", "outlook.com", "hotmail.com", "yahoo.com", "icloud.com")})

    msgs, file_report, parsed = import_all(config.raw_dir(), user_ids)

    # Third-party names from metadata (senders, recipients, chat partners) are redacted by dictionary.
    user_tokens = {t.lower() for k in keep_terms for t in k.split()}
    known = set()
    for m in msgs:
        for n in m.names + ([] if m.is_user else [m.sender]):
            if n and "@" not in n and n.lower() not in user_tokens and not re.fullmatch(r"[UW][A-Z0-9]{6,}.*", n):
                known.add(re.sub(r"^[UW][A-Z0-9]{6,}\s+", "", n))

    # Words the corpus uses in lowercase are ordinary words, even if someone is named after one.
    lower_counts: Counter = Counter(w for m in msgs for w in re.findall(r"(?<![\w@])[a-záéíóúñü]{2,}\b", m.text))
    common_words = everyday_words({w for w, c in lower_counts.items() if c >= 3})
    deid = Deidentifier(common_words=common_words, keep=keep_terms, known_names=sorted(known), extra_redact=all_extra,
                        keep_domains=keep_domains, use_ner=use_ner, state=_load_deid(P["deid"]))

    existing = config.read_jsonl(P["messages"])
    pairs = {p["id"]: p for p in config.read_jsonl(P["pairs"])}
    counts: Counter = Counter()

    # Re-run with extra_redact: apply new terms to the already de-identified dataset (raw is gone).
    if extra_redact and existing:
        for row in existing:
            row["parts"] = [deid.redact_extra(p) for p in row["parts"]]
            row["context"] = [deid.redact_extra(c) for c in row.get("context", [])]
            row["text"] = "\n".join(row["parts"])
            if row["id"] in pairs:
                pairs[row["id"]]["ai"] = deid.redact_extra(pairs[row["id"]]["ai"])

    # 1) cheap filters on raw text, 2) cap to the most recent/outbound, 3) de-identify only what's kept.
    seen = {_norm_key(r["text"]) for r in existing}
    raw_seen: set[str] = set()
    existing_ids = {r["id"] for r in existing}
    candidates = []
    for t in group_turns(msgs):
        parts = [p.strip() for p in t.parts if p.strip()]
        text = "\n".join(parts)
        if len(re.findall(r"\w+", text)) < MIN_WORDS:
            counts["dropped_short"] += 1
            continue
        if len(text) > MAX_CHARS:
            counts["dropped_long"] += 1
            continue
        cat = sensitive_category(text + "\n" + "\n".join(t.context), drop_categories)
        if cat:
            counts[f"dropped_sensitive_{cat}"] += 1
            continue
        key = _norm_key(text)
        if _id(t) in existing_ids:
            continue  # already in the dataset (an earlier run, or a near-duplicate copy of the same message)
        existing_ids.add(_id(t))
        if key in raw_seen:
            counts["dropped_duplicate"] += 1
            continue
        raw_seen.add(key)
        candidates.append({"id": _id(t), "source": t.source, "channel": t.channel, "ts": t.ts,
                           "parts": parts, "context": t.context, "_new": True})
    # Existing rows stay; new candidates (recent/outbound first) fill up to the cap. De-identify one
    # at a time so duplicates found after redaction don't leave the dataset short.
    rows = existing[:max_messages]
    ranked = _rank(candidates)
    taken = 0
    for r in ranked:
        if len(rows) >= max_messages:
            break
        r.pop("_new", None)
        red_parts = [deid.redact(p) for p in r["parts"]]
        red_text = "\n".join(red_parts)
        key = _norm_key(red_text)
        taken += 1
        if key in seen:
            counts["dropped_duplicate"] += 1
            continue
        seen.add(key)
        rows.append({**r, "parts": red_parts, "text": red_text,
                     "context": [deid.redact(c)[:500] for c in r["context"]][-3:],
                     "split": "test" if _is_test(r["id"], holdout) else "train"})
    counts["dropped_over_cap"] += len(candidates) - taken
    _ensure_test(rows)
    config.write_jsonl(P["messages"], rows)
    P["deid"].write_text(json.dumps(deid.state()))
    pairs = {k: v for k, v in pairs.items() if k in {r["id"] for r in rows}}
    config.write_jsonl(P["pairs"], list(pairs.values()))

    deleted = []
    if not keep_raw:
        for p in parsed:
            try:
                p.unlink()
                deleted.append(str(p.relative_to(config.raw_dir())))
            except OSError:
                pass

    st = config.load_state()
    st["pairs_target"] = pairs_target
    config.save_state(st)
    todo = _todo(rows, pairs, pairs_target)
    config.write_jsonl(P["todo"], todo)
    stats = _stats(rows, pairs, counts, deid)
    P["stats"].write_text(json.dumps(stats, indent=2))
    rng = random.Random(len(rows))
    sample = rng.sample(rows, min(20, len(rows)))
    return {
        "stats": stats,
        "files": file_report,
        "raw_deleted": deleted,
        "deid": {"ner": deid.ner.names if deid.ner and deid.ner.available else "not installed (regex + metadata names only)",
                 "known_third_party_names": len(known), "placeholders": dict(deid.stats)},
        "sample_to_check": [{"id": r["id"], "channel": r["channel"], "text": r["text"][:600]} for r in sample],
        "leak_candidates": leak_candidates([r["text"] for r in rows], keep_terms),
        "pairs_needed": {"count": len(todo), "todo_path": str(P["todo"]), "batch": todo[:BATCH]},
        "next": _next_hint(rows, pairs, todo),
    }


def everyday_words(corpus_lower: set[str], threshold: float = 5.5) -> set[str]:
    """Words that are common in the language (EN/ES word frequency) and in this corpus. Names the user happens to
    type in lowercase a lot ("tony", "juan") stay names; "para", "lo", "love" stay words. Without the optional
    `wordfreq` package, falls back to corpus frequency alone."""
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return corpus_lower
    return {w for w in corpus_lower if max(zipf_frequency(w, "en"), zipf_frequency(w, "es")) >= threshold}


def _load_deid(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _rank(rows: list[dict]) -> list[dict]:
    """Most recent first; notes/posts (less outbound) take at most 1 in 4 slots until outbound runs out."""
    out, deferred, soft_n = [], [], 0
    for r in sorted(rows, key=lambda r: -(r.get("ts") or 0)):
        soft = channel_kind(r["channel"]) == "post"
        if soft and (soft_n + 1) * 4 > len(out) + 1:
            deferred.append(r)
            continue
        out.append(r)
        soft_n += soft
    return out + deferred


def _ensure_test(rows: list[dict]) -> None:
    if len(rows) >= 5 and not any(r["split"] == "test" for r in rows):
        for r in rows[:: max(1, len(rows) // max(1, len(rows) // 8))][: max(1, len(rows) // 8)]:
            r["split"] = "test"


def _todo(rows: list[dict], pairs: dict, train_target: int = DEFAULT_TRAIN_PAIRS) -> list[dict]:
    test = [r for r in rows if r["split"] == "test" and r["id"] not in pairs]
    train_done = sum(1 for r in rows if r["split"] == "train" and r["id"] in pairs)
    train = [r for r in rows if r["split"] == "train" and r["id"] not in pairs]
    train.sort(key=lambda r: -(r.get("ts") or 0))
    train = train[: max(0, train_target - train_done)]
    return [{"id": r["id"], "channel": r["channel"], "text": r["text"]} for r in test + train]


def _stats(rows, pairs, counts, deid) -> dict:
    return {
        "messages": len(rows),
        "train": sum(r["split"] == "train" for r in rows),
        "test": sum(r["split"] == "test" for r in rows),
        "paired": sum(r["id"] in pairs for r in rows),
        "by_channel": dict(Counter(r["channel"] for r in rows)),
        "channels": channel_profiles(rows),
        "by_source": dict(Counter(r["source"] for r in rows)),
        "bursts": sum(len(r["parts"]) > 1 for r in rows),
        "dropped": dict(counts),
    }


def _next_hint(rows, pairs, todo) -> str:
    if not rows:
        return "No messages found. Write canonical records (JSONL with at least `text` and `is_me`) into ~/.voice/raw/ and run voice_prepare again."
    if todo:
        return ("Check sample_to_check and leak_candidates for leftover PII; if any, re-run voice_prepare with "
                "extra_redact. Then write AI-style versions for pairs_needed and call voice_add_pairs.")
    return "Dataset ready. Call voice_train."


# ---------------------------------------------------------------------------------------------
def _hard_facts(text: str) -> set[str]:
    f = facts(text)
    return f["placeholders"] | {u.lower() for u in f["urls"]} | {e.lower() for e in f["emails"]} | f["numbers"]


def add_pairs(pairs: list[dict] | dict | None = None, path: str | None = None, train_target: int | None = None) -> dict[str, Any]:
    """Save AI-style versions. `pairs` is [{"id", "ai"}] or {id: ai}; `path` is a JSONL/JSON file of the same."""
    P = _paths()
    rows = {r["id"]: r for r in config.read_jsonl(P["messages"])}
    if not rows:
        return {"error": "No dataset. Run voice_prepare first."}
    incoming: list[dict] = []
    if path:
        text = Path(path).expanduser().read_text()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = [json.loads(l) for l in text.split("\n") if l.strip()]
        pairs = data
    if isinstance(pairs, dict) and "id" in pairs and ("ai" in pairs or "ai_version" in pairs):
        pairs = [pairs]  # a single {"id", "ai"} object
    if isinstance(pairs, dict):
        incoming = [{"id": k, "ai": v} for k, v in pairs.items()]
    else:
        incoming = list(pairs or [])

    train_target = train_target or config.load_state().get("pairs_target", DEFAULT_TRAIN_PAIRS)
    saved = {p["id"]: p for p in config.read_jsonl(P["pairs"])}
    rejected = []
    accepted = 0
    for p in incoming:
        mid, ai = str(p.get("id", "")), str(p.get("ai") or p.get("ai_version") or "").strip()
        if mid not in rows:
            rejected.append({"id": mid, "reason": "unknown id"})
            continue
        if not ai:
            rejected.append({"id": mid, "reason": "empty ai version"})
            continue
        real = rows[mid]["text"]
        need, have = _hard_facts(real), _hard_facts(ai)
        if need - have or have - need:
            rejected.append({"id": mid, "reason": "facts differ (placeholders/numbers/links must match the real message exactly)",
                             "missing": sorted(need - have), "extra": sorted(have - need)})
            continue
        saved[mid] = {"id": mid, "ai": ai}
        accepted += 1
    config.write_jsonl(P["pairs"], list(saved.values()))
    files = build_training_files()
    todo = _todo(list(rows.values()), saved, train_target)
    config.write_jsonl(P["todo"], todo)
    n_train = sum(1 for r in rows.values() if r["split"] == "train")
    n_test = sum(1 for r in rows.values() if r["split"] == "test")
    ready = files["train"] >= min(150, n_train) and files["test"] >= min(20, n_test) and files["train"] > 0
    return {
        "accepted": accepted,
        "rejected": rejected,
        "paired_train": files["train"] + files["valid"],
        "paired_test": files["test"],
        "remaining": len(todo),
        "ready": ready,
        "next_batch": todo[:BATCH],
        "next": "Call voice_train." if ready else "Write AI-style versions for next_batch and call voice_add_pairs again.",
    }


def build_training_files() -> dict[str, int]:
    """Write train/valid/test.jsonl in chat format (mlx_lm + TRL both read {"messages": [...]})."""
    P = _paths()
    rows = config.read_jsonl(P["messages"])
    pairs = {p["id"]: p["ai"] for p in config.read_jsonl(P["pairs"])}
    train, test = [], []
    for r in rows:
        if r["id"] not in pairs:
            continue
        if _hard_facts(r["text"]) != _hard_facts(pairs[r["id"]]):
            continue  # stale pair (the row was re-redacted since): never train on mismatched facts
        ex = {"id": r["id"], "messages": messages(pairs[r["id"]], r["channel"], r.get("context"), join_parts(r["parts"]))}
        (test if r["split"] == "test" else train).append(ex)
    random.Random(7).shuffle(train)
    n_valid = max(1, len(train) // 10) if len(train) >= 10 else (1 if train else 0)
    valid, train = train[:n_valid], train[n_valid:] or train[:n_valid]
    for name, data in (("train", train), ("valid", valid), ("test", test)):
        config.write_jsonl(P[name], [{"messages": e["messages"]} for e in data])
    return {"train": len(train), "valid": len(valid), "test": len(test)}


def test_items() -> list[dict]:
    """Held-out items with pairs: [{id, channel, ai, real_parts, context}]."""
    P = _paths()
    pairs = {p["id"]: p["ai"] for p in config.read_jsonl(P["pairs"])}
    return [{"id": r["id"], "channel": r["channel"], "ai": pairs[r["id"]], "parts": r["parts"],
             "real": r["text"], "context": r.get("context", [])}
            for r in config.read_jsonl(P["messages"]) if r["split"] == "test" and r["id"] in pairs]


def train_texts(limit: int | None = None) -> list[dict]:
    rows = [r for r in config.read_jsonl(_paths()["messages"]) if r["split"] == "train"]
    return rows[:limit] if limit else rows
