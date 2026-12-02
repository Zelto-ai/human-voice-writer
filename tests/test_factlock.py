from voice.factlock import check, facts, mask, unmask


DRAFT = ("Hi Priya, following up on our call with Acme. The pilot is $4,500 for 3 months. "
         "Here is the deck: https://northwind.example/deck. Can we talk Tuesday at 4pm?")


def test_extracts_names_numbers_links_and_ask():
    f = facts(DRAFT)
    assert {"Priya", "Acme", "Tuesday"} <= f["names"]
    assert {"4500", "3", "4"} <= f["numbers"]
    assert f["urls"] == {"https://northwind.example/deck"}


def test_faithful_casual_rewrite_passes():
    out = ("hey priya! quick one after the Acme call - pilot's $4,500 for 3 months. "
           "deck: https://northwind.example/deck. tuesday 4pm work?")
    assert check(DRAFT, out).ok


def test_changed_number_fails():
    out = DRAFT.replace("$4,500", "$5,000")
    fc = check(DRAFT, out)
    assert not fc.ok and "4500" in fc.missing and "5000" in fc.added


def test_dropped_name_link_or_ask_fails():
    assert not check(DRAFT, DRAFT.replace("Priya", "there")).ok
    assert not check(DRAFT, DRAFT.replace("https://northwind.example/deck", "the deck")).ok
    no_ask = DRAFT.replace("Can we talk Tuesday at 4pm?", "Tuesday at 4pm.")
    fc = check(DRAFT, no_ask)
    assert not fc.ask_ok and not fc.ok


def test_added_link_fails():
    assert "https://evil.example" in check(DRAFT, DRAFT + " https://evil.example").added


def test_placeholders_must_survive():
    d = "Hola <PERSON_1>, te paso el deck mañana"
    assert check(d, "holaa <PERSON_1>! mañana te paso el deck").ok
    assert not check(d, "holaa! mañana te paso el deck").ok


def test_thousands_separators_are_equivalent():
    assert check("Budget is 10.000 USD", "budget's 10000 USD").ok


def test_mask_round_trip():
    masked, mapping = mask("email me at sam@x.example or see https://x.example/a.")
    assert "sam@x.example" not in masked and "https://x.example/a" not in masked
    assert masked.endswith(".")  # trailing punctuation stays outside the placeholder
    assert unmask(masked, mapping) == "email me at sam@x.example or see https://x.example/a."


def test_boilerplate_is_not_an_ask():
    d = "Hello! I hope this finds you well. I'm on it. Please let me know if you have any questions. Best regards."
    assert check(d, "on it").ok


def test_mlx_loss_parsing_old_and_new_formats():
    from voice.train import parse_loss_line
    losses, recent = {}, []
    parse_loss_line("Iter 10: Train loss 2.500, Learning Rate 1e-4", losses, recent)
    parse_loss_line("Iter 10: Val loss 2.100, Val took 1s", losses, recent)
    assert losses == {"train": 2.5, "val": 2.1}
    losses, recent = {}, []
    parse_loss_line("  \x1b[38;5;244m  10\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m0.318\x1b[0m    0.15s", losses, recent)
    parse_loss_line("     12    0.066 ▁     377    0.6k", losses, recent)
    assert losses == {"val": 0.318, "train": 0.066}


def test_accents_aliases_and_real_asks():
    assert check("¿Siguen en San Francisco?", "seguis en sf?").ok
    assert check("Dentro de AVÍO, ¿hay trazabilidad?", "dentro de avio hay trazabilidad?").ok
    assert check("I am currently on the call.", "estoy en la llamada").ok  # a statement, not an ask
    assert not check("Can we book a call Tuesday?", "tuesday works").ok  # question dropped
    assert check("It's <COMPANY_8> Bank's team", "it’s <COMPANY_8> Bank’s team").ok  # curly quotes


def test_single_pair_object(voice_home):
    from voice import tools
    tools.voice_prepare(user_name="Sam Rivera")
    from voice.config import read_jsonl
    row = read_jsonl(voice_home / "dataset" / "messages.jsonl")[0]
    p = voice_home / "one.json"
    import json
    p.write_text(json.dumps({"id": row["id"], "ai": row["text"]}))
    assert tools.voice_add_pairs(path=str(p))["accepted"] == 1


def test_mask_names_round_trip():
    d = "Hello Sarah, your team at Acme Health launched an agent. At Zelto, we help. Free Tuesday?"
    masked, mapping = mask(d)
    assert "Sarah" not in masked and "Acme Health" not in masked and "Zelto" not in masked
    assert "Tuesday" in masked  # dates are checked, not masked
    assert any(k.startswith("<PERSON_") and v == "Sarah" for k, v in mapping.items())
    assert unmask(masked, mapping) == d
