from voice import channels as ch
from voice import tools
from voice.ingest import Message, group_turns


def test_normalize_and_kinds():
    assert ch.normalize("Gmail") == "email" and ch.normalize(None) == "message"
    assert ch.normalize("iMessage") == "imessage" and ch.normalize("LinkedIn DM") == "linkedin"
    assert [ch.kind(c) for c in ("whatsapp", "linkedin", "imessage", "slack", "message", "my_custom_chat")] == ["message"] * 6
    assert [ch.kind(c) for c in ("post", "linkedin_post", "x", "notes", "company_post")] == ["post"] * 5
    assert ch.kind("email") == "email" and ch.kind("work_email") == "email"


def test_resolve_prefers_learned_channels_of_the_same_kind():
    known = {"whatsapp": {"kind": "message", "messages": 50}, "linkedin": {"kind": "message", "messages": 80},
             "linkedin_post": {"kind": "post", "messages": 5}}
    assert ch.resolve("whatsapp", known) == "whatsapp"
    assert ch.resolve("imessage", known) == "linkedin"  # unseen message channel -> most-used message channel
    assert ch.resolve("post", known) == "linkedin_post"
    assert ch.resolve("email", known) == "email"  # nothing of that kind learned: keep the generic name
    assert ch.resolve("telegram", {}) == "telegram"


def test_any_message_channel_gets_bursts():
    for name in ("linkedin", "imessage", "my_chat"):
        ms = [Message("s", name, "t", "me", "one", 100, True), Message("s", name, "t", "me", "two", 130, True)]
        assert [t.parts for t in group_turns(ms)] == [["one", "two"]], name
    posts = [Message("s", "post", "t", "me", "one", 100, True), Message("s", "post", "t", "me", "two", 130, True)]
    assert len(group_turns(posts)) == 2


def test_profiles_from_data():
    rows = [{"channel": "whatsapp", "parts": ["a", "b"]}, {"channel": "whatsapp", "parts": ["a"]},
            {"channel": "post", "parts": ["long one"]}]
    p = ch.profiles(rows)
    assert p["whatsapp"] == {"kind": "message", "messages": 2, "burst_share": 0.5}
    assert p["post"]["kind"] == "post"


def _trained(voice_home):
    tools.voice_prepare(user_name="Sam Rivera")
    from voice.config import read_jsonl
    todo = read_jsonl(voice_home / "dataset" / "pairs_todo.jsonl")
    tools.voice_add_pairs(pairs=[{"id": t["id"], "ai": t["text"]} for t in todo])
    assert tools.voice_train()["ok"]


def test_humanize_multi_message_on_any_message_channel(voice_home):
    _trained(voice_home)
    st = tools.voice_status()
    assert {"whatsapp", "linkedin", "email", "notes"} <= set(st["channels"])
    for channel in ("whatsapp", "linkedin", "imessage", "message"):
        r = tools.voice_humanize("hey, can we move the call to 4pm?", channel=channel)
        assert r["ok"] and r["kind"] == "message" and isinstance(r["variants"][0]["messages"], list), channel
    assert tools.voice_humanize("hey, can we move the call to 4pm?", channel="imessage")["channel"] == "whatsapp"
    post = tools.voice_humanize("Write like you talk. That's the whole tip.", channel="post")
    assert post["ok"] and post["kind"] == "post" and "messages" not in post["variants"][0]


def test_route_picks_best_passing_model_per_channel():
    from voice.humanize import route
    models = [
        {"id": "a", "eval": {"pass": True, "by_channel": {"linkedin": 0.82, "email": 0.89}}},
        {"id": "b", "eval": {"pass": True, "by_channel": {"linkedin": 0.80, "email": 0.91}}},
        {"id": "c", "eval": {"pass": False, "by_channel": {"linkedin": 0.99}}},
    ]
    assert route("linkedin", models)["id"] == "a"
    assert route("Gmail", models)["id"] == "b"  # alias -> email
    assert route("telegram", models) is None and route(None, models) is None
