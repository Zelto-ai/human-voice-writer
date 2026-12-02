"""End-to-end with the fake backend: prepare -> add_pairs -> train -> eval -> humanize."""
import json

from voice import tools
from voice.config import read_jsonl


def ai_style(text: str) -> str:
    """What the agent does: same facts, generic AI tone."""
    return "I hope this message finds you well. " + text.replace("\n", " ") + " Best regards."


def test_full_pipeline(voice_home):
    res = tools.voice_prepare(user_name="Sam Rivera", user_emails=["sam@northwind.example"], company="Northwind Labs")
    st = res["stats"]
    assert st["messages"] >= 15
    assert {"email", "whatsapp", "linkedin", "slack", "x", "notes"} <= set(st["by_channel"])
    assert st["bursts"] >= 2  # WhatsApp bursts merged
    assert st["test"] >= 1
    # raw files are deleted after processing
    assert res["raw_deleted"]
    left = [p.name for p in (voice_home / "raw").rglob("*") if p.is_file()]
    assert left == ["README.txt"]  # non-canonical files are reported as skipped, never deleted
    assert res["files"]["README.txt"]["status"] == "skipped"

    rows = read_jsonl(voice_home / "dataset" / "messages.jsonl")
    blob = json.dumps(rows, ensure_ascii=False)
    for leaked in ("Priya", "Lucía", "Tom Baker", "priya@acme.example", "+1 415 555 0199", "5555-1234", "+54 9", "Dana"):
        assert leaked not in blob, leaked
    assert "Sam" in blob and "Northwind" in blob  # the user's own name/company are kept
    assert "pricing sheet" in blob
    # nobody else's messages are training targets
    texts = [r["text"] for r in rows]
    assert "Sure Sam, how about Tuesday?" not in texts
    assert "Yes please send it over." not in texts  # inbox reply from someone else

    # re-run with extra_redact on the already de-identified dataset (raw is gone)
    res2 = tools.voice_prepare(extra_redact=["pricing sheet=PRODUCT"])
    assert "pricing sheet" not in json.dumps(read_jsonl(voice_home / "dataset" / "messages.jsonl"))
    assert res2["stats"]["messages"] == st["messages"]

    todo = read_jsonl(voice_home / "dataset" / "pairs_todo.jsonl")
    assert len(todo) == st["messages"]
    bad = {"id": todo[-1]["id"], "ai": "Totally different text with 99 numbers"}  # a train item; keep test items paired
    pairs = [{"id": t["id"], "ai": ai_style(t["text"])} for t in todo[:-1]]
    out = tools.voice_add_pairs(pairs=[bad] + pairs)
    assert out["rejected"] and out["rejected"][0]["id"] == bad["id"]
    assert out["accepted"] == len(pairs)
    for f in ("train", "valid", "test"):
        assert (voice_home / "dataset" / f"{f}.jsonl").exists()
    ex = read_jsonl(voice_home / "dataset" / "train.jsonl")[0]["messages"]
    assert [m["role"] for m in ex] == ["system", "user", "assistant"]

    tr = tools.voice_train()
    assert tr["ok"] and tr["base"] == "small"  # 16 GB Mac default
    refused = tools.voice_train(base_model="nope")
    assert not refused["ok"]

    ev = tools.voice_eval()
    assert ev["ok"] and ev["pending_judge"]
    sc = ev["scorecard"]["systems"]
    assert sc["fine-tune"]["ai_score"] < sc["draft (AI-style input)"]["ai_score"]
    key_pairs = ev["judge"]["pairs"]
    answers = {p["pair_id"]: "a" for p in key_pairs}
    baseline = {t["id"]: t["draft"] for t in ev["baseline_tasks"]["drafts"]}
    fin = tools.voice_eval(judge_answers=answers, baseline_outputs=baseline)
    assert "is_it_me_judge" in fin["checks"] and not fin["pending_judge"]
    assert fin["pass"] or fin["suggested_fix"]

    status = tools.voice_status()
    assert status["default_model"] and status["last_eval"]

    h = tools.voice_humanize("I hope this email finds you well. Can we move the demo to 4pm? https://northwind.example/x",
                             channel="whatsapp")
    assert h["ok"]
    v = h["variants"][0]
    assert isinstance(v["messages"], list) and v["fact_lock"]["ok"]
    assert "4pm" in v["text"] and "https://northwind.example/x" in v["text"]


def test_humanize_without_model(voice_home):
    assert not tools.voice_humanize("hello there")["ok"]


def test_setup_detects_and_picks_model(voice_home):
    res = tools.voice_setup(install=False, register_mcp=False)
    assert res["ok"] and res["model"]["id"] == "small"
    assert next(m for m in res["models"] if m["id"] == "large")["status"] == "warn"


def test_setup_unsupported_machine(voice_home, monkeypatch):
    monkeypatch.delenv("VOICE_HARDWARE")
    from voice import hardware
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Machine("Linux", "x86_64", None, 0, None, None, "no GPU"))
    from voice import setup_tool
    monkeypatch.setattr(setup_tool.hardware, "detect", hardware.detect)
    res = tools.voice_setup(install=False, register_mcp=False)
    assert not res["ok"] and "no GPU" in res["error"]


def test_rerun_with_raw_kept_is_stable_and_extra_terms_persist(voice_home):
    a = tools.voice_prepare(user_name="Sam Rivera", keep_raw=True, extra_redact=["pricing sheet"])
    b = tools.voice_prepare(keep_raw=True)
    assert b["stats"]["messages"] == a["stats"]["messages"]
    assert "pricing sheet" not in json.dumps(read_jsonl(voice_home / "dataset" / "messages.jsonl"))


def test_rerun_eval_keeps_the_judge_verdict(voice_home):
    tools.voice_prepare(user_name="Sam Rivera")
    todo = read_jsonl(voice_home / "dataset" / "pairs_todo.jsonl")
    tools.voice_add_pairs(pairs=[{"id": t["id"], "ai": ai_style(t["text"])} for t in todo])
    tools.voice_train()
    ev = tools.voice_eval()
    wrong = {p["pair_id"]: "a" for p in ev["judge"]["pairs"]}
    tools.voice_eval(judge_answers=wrong)
    judged = tools.voice_status()["last_eval"]["judge_accuracy"]
    assert judged is not None
    tools.voice_eval()  # automatic-only re-run
    assert tools.voice_status()["last_eval"]["judge_accuracy"] == judged


def test_eval_sample_covers_every_channel():
    from voice.eval import _sample_across_channels
    items = [{"id": str(i), "channel": "linkedin"} for i in range(100)] + [{"id": f"w{i}", "channel": "whatsapp"} for i in range(5)]
    got = _sample_across_channels(items, 20)
    assert len(got) == 20 and sum(it["channel"] == "whatsapp" for it in got) == 5
