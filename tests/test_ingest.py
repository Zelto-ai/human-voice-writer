"""Source-agnostic ingestion: canonical records in, turns out."""
import json
from pathlib import Path

from voice.ingest import Message, group_turns, import_all, parse_ts, record_to_message


def test_imports_every_canonical_file_and_skips_the_rest(raw_fixtures):
    msgs, report, parsed = import_all(raw_fixtures, user_ids=["Sam Rivera"])
    assert report["README.txt"]["status"] == "skipped"
    assert {p.name for p in parsed} == {"email.jsonl", "linkedin.jsonl", "whatsapp.jsonl", "slack.jsonl", "x_and_notes.json"}
    assert {m.channel for m in msgs} == {"email", "linkedin", "linkedin_post", "whatsapp", "slack", "x", "notes"}


def test_email_cleanup_is_part_of_the_process(raw_fixtures):
    msgs, _, _ = import_all(raw_fixtures, [])
    first = next(m for m in msgs if m.thread == "t0" and m.is_user)
    assert "$4,500" in first.text and first.text.rstrip().endswith("Sam")
    assert "wrote:" not in first.text and "iPhone" not in first.text
    html = next(m for m in msgs if m.thread == "t2")
    assert "<p>" not in html.text and "4pm" in html.text
    assert "Dana Lee" in html.names


def test_is_me_missing_falls_back_to_name_then_most_frequent(raw_fixtures):
    msgs, report, _ = import_all(raw_fixtures, ["Sam Rivera"])
    slack = [m for m in msgs if m.channel == "slack"]
    assert [m.is_user for m in slack] == [True, True, False, True]
    assert report["slack.jsonl"]["without_is_me"] == 4
    msgs, _, _ = import_all(raw_fixtures, [])  # no identity given: most frequent sender
    assert sum(m.is_user for m in msgs if m.channel == "slack") == 3


def test_chat_bursts_merge_within_two_minutes():
    ms = [
        Message("wa", "whatsapp", "c", "them", "hey", 0, False),
        Message("wa", "whatsapp", "c", "me", "one", 10, True),
        Message("wa", "whatsapp", "c", "me", "two", 100, True),
        Message("wa", "whatsapp", "c", "me", "three", 215, True),  # 115 s after "two": same burst
        Message("wa", "whatsapp", "c", "me", "later", 500, True),  # 285 s gap: new turn
    ]
    turns = group_turns(ms)
    assert [t.parts for t in turns] == [["one", "two", "three"], ["later"]]
    assert turns[0].context == ["hey"]


def test_emails_never_burst():
    ms = [Message("g", "email", "t", "me", "a b", 0, True), Message("g", "email", "t", "me", "c d", 5, True)]
    assert len(group_turns(ms)) == 2


def test_fixture_bursts(raw_fixtures):
    msgs, _, _ = import_all(raw_fixtures, ["Sam Rivera"])
    turns = [t for t in group_turns(msgs) if t.channel == "whatsapp"]
    assert ["holaa", "sí, la vi anoche", "te llamo a las 5?"] in [t.parts for t in turns]
    assert ["yep!", "3pm works"] in [t.parts for t in turns]


def test_timestamps_and_aliases():
    assert parse_ts("2024-01-15T10:00:00Z") == 1705312800
    assert parse_ts(1705312800000) == 1705312800  # milliseconds
    assert parse_ts("Mon, 15 Jan 2024 10:00:00 +0000") == 1705312800
    assert parse_ts(None) == 0
    m = record_to_message({"text": "hi there", "channel": "Gmail", "is_me": "true"}, "f")
    assert m.channel == "email" and m.is_user is True and m.thread == "f"
    assert record_to_message({"text": "   "}, "f") is None
    assert record_to_message({"body": "no text key"}, "f") is None


def test_bad_file_does_not_stop_import(tmp_path):
    (tmp_path / "broken.jsonl").write_text("{not json")
    (tmp_path / "ok.json").write_text(json.dumps([{"text": "I write short emails and I mean it.", "is_me": True}]))
    msgs, report, _ = import_all(tmp_path, [])
    assert report["broken.jsonl"]["status"] == "error" and len(msgs) == 1


def test_jsonl_with_raw_line_separators(tmp_path):
    rec = {"text": "first second third", "is_me": True}
    (tmp_path / "x.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n" + json.dumps(rec, ensure_ascii=False) + "\n")
    msgs, report, _ = import_all(tmp_path, [])
    assert report["x.jsonl"]["status"] == "ok" and len(msgs) == 2
