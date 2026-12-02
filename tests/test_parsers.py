from pathlib import Path

from conftest import make_chatstorage
from voice.importers import import_all, sniff
from voice.importers import gmail, linkedin, slack, whatsapp, x, folder
from voice.importers.common import Message, group_turns, resolve_users


def test_whatsapp_ios_dmy_multiline_and_system_lines(raw_fixtures):
    msgs = whatsapp.parse_txt(raw_fixtures / "whatsapp" / "WhatsApp Chat - Lucía Gómez.txt")
    texts = [m.text for m in msgs]
    assert "image omitted" not in " ".join(texts)
    assert not any("deleted" in t for t in texts)
    assert "genial, te escribo\ny te mando el deck de Northwind" in texts
    assert "de nada Lucía, hablamos el lunes" in texts  # "<This message was edited>" stripped
    first = msgs[0]
    assert first.sender == "Lucía Gómez" and first.text.startswith("Hola Sam")
    # 15/01/2024 parsed day-first
    from datetime import datetime, timezone
    assert datetime.fromtimestamp(first.ts, timezone.utc).month == 1


def test_whatsapp_android_us_ampm():
    p = Path(__file__).parent / "fixtures/raw/whatsapp/WhatsApp Chat with Tom Baker.txt"
    msgs = whatsapp.parse_txt(p)
    assert [m.sender for m in msgs].count("Sam Rivera") == 4
    assert not any("Media omitted" in m.text or "Missed voice call" in m.text for m in msgs)
    pm = next(m for m in msgs if m.text.startswith("cool"))
    from datetime import datetime, timezone
    assert datetime.fromtimestamp(pm.ts, timezone.utc).hour == 13  # 1:31 PM


def test_whatsapp_other_locales():
    import tempfile
    lines = (
        "15.01.24, 21:05 - Jonas: Hallo!\n"
        "15.01.24, 21:06 - Ich: Na, alles gut?\n"
        "2024-01-15 9:07 p. m. - Ich: hola\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(lines)
    msgs = whatsapp.parse_txt(Path(f.name))
    assert [m.sender for m in msgs] == ["Jonas", "Ich", "Ich"]


def test_whatsapp_sqlite_from_me(tmp_path):
    db = make_chatstorage(tmp_path / "ChatStorage.sqlite")
    msgs = whatsapp.parse(db)
    assert all(m.channel == "whatsapp" for m in msgs)
    assert "status update" not in [m.text for m in msgs]  # status broadcast skipped
    mine = [m.text for m in msgs if m.is_user]
    assert mine == ["todo bien", "vos?", "te paso el deck mañana"]
    turns = [t for t in group_turns(msgs) if t.parts]
    # "todo bien" + "vos?" are 30 s apart -> one burst; the last one is 2.5 h later -> its own turn
    assert turns[0].parts == ["todo bien", "vos?"]
    assert turns[0].context == ["Hola! cómo va?"]
    assert turns[1].parts == ["te paso el deck mañana"]


def test_burst_grouping_two_minute_window():
    ms = [
        Message("whatsapp", "whatsapp", "c", "them", "hey", 0, False),
        Message("whatsapp", "whatsapp", "c", "me", "one", 10, True),
        Message("whatsapp", "whatsapp", "c", "me", "two", 100, True),
        Message("whatsapp", "whatsapp", "c", "me", "three", 215, True),  # 115 s after "two" -> same burst
        Message("whatsapp", "whatsapp", "c", "me", "later", 500, True),  # 285 s gap -> new turn
    ]
    turns = group_turns(ms)
    assert [t.parts for t in turns] == [["one", "two", "three"], ["later"]]


def test_emails_never_burst():
    ms = [Message("gmail", "email", "t", "me", "a b", 0, True), Message("gmail", "email", "t", "me", "c d", 5, True)]
    assert len(group_turns(ms)) == 2


def test_user_detection_most_frequent_across_chats(raw_fixtures):
    msgs, report, _ = import_all(raw_fixtures, user_ids=[])
    wa = [m for m in msgs if m.source == "whatsapp"]
    assert {m.sender for m in wa if m.is_user} == {"Sam Rivera"}


def test_user_detection_by_name(raw_fixtures):
    msgs, _, _ = import_all(raw_fixtures, user_ids=["Sam Rivera", "sam@northwind.example"])
    li = [m for m in msgs if m.source == "linkedin" and m.channel == "linkedin"]
    assert [m.is_user for m in li] == [True, False, True]
    sl = [m for m in msgs if m.source == "slack"]
    assert sum(m.is_user for m in sl) == 3


def test_gmail_mbox_strips_quotes_and_signature(raw_fixtures):
    msgs = gmail.parse(raw_fixtures / "gmail" / "sent.mbox")
    sent = [m for m in msgs if m.is_user]
    assert len(sent) == 1
    body = sent[0].text
    assert "$4,500" in body and body.rstrip().endswith("Sam")
    assert "wrote:" not in body and "iPhone" not in body and "Thanks for the call" not in body
    assert "Priya Shah" in sent[0].names


def test_gmail_json_dump(raw_fixtures):
    msgs = gmail.parse(raw_fixtures / "gmail" / "connector_dump.json")
    assert len(msgs) == 2 and all(m.is_user for m in msgs)
    assert msgs[1].thread == "t2"


def test_linkedin_csvs(raw_fixtures):
    dms = linkedin.parse(raw_fixtures / "linkedin" / "messages.csv")
    assert len(dms) == 3 and dms[0].sender == "Sam Rivera"
    posts = linkedin.parse(raw_fixtures / "linkedin" / "Shares.csv")
    assert posts[0].channel == "linkedin_post" and posts[0].is_user


def test_slack_markup_and_subtypes(raw_fixtures):
    msgs = slack.parse(raw_fixtures / "slack" / "general" / "2024-01-15.json")
    texts = [m.text for m in msgs]
    assert len(msgs) == 4  # channel_join skipped
    assert "ping Tom Baker for copy review" in texts
    assert "thanks! link is here (https://example.com/pricing)" in texts


def test_x_archive(raw_fixtures):
    msgs = x.parse(raw_fixtures / "x" / "tweets.js")
    assert [m.text for m in msgs] == ["shipping > planning. every single time", "cold email tip: one ask per email. that's it"]


def test_folder_notes(raw_fixtures):
    msgs = folder.parse(raw_fixtures / "notes" / "how-i-sell.md")
    text = "\n".join(m.text for m in msgs)
    assert "tags:" not in text and "print(" not in text and "See discovery." in text and "#" not in text


def test_sniff_top_level(tmp_path, raw_fixtures):
    import shutil
    for src in ["gmail/sent.mbox", "linkedin/messages.csv", "x/tweets.js", "slack/general/2024-01-15.json",
                "whatsapp/WhatsApp Chat with Tom Baker.txt", "gmail/connector_dump.json"]:
        shutil.copy(raw_fixtures / src, tmp_path / Path(src).name)
    got = {p.name: sniff(p) for p in tmp_path.iterdir()}
    assert got == {"sent.mbox": "gmail", "messages.csv": "linkedin", "tweets.js": "x", "2024-01-15.json": "slack",
                   "WhatsApp Chat with Tom Baker.txt": "whatsapp", "connector_dump.json": "gmail"}


def test_bad_file_does_not_stop_import(tmp_path):
    (tmp_path / "slack").mkdir()
    (tmp_path / "slack" / "broken.json").write_text("{not json")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "n.md").write_text("I write short emails and I mean it.")
    msgs, report, parsed = import_all(tmp_path, [])
    assert report["slack/broken.json"]["status"] == "error"
    assert len(msgs) == 1
