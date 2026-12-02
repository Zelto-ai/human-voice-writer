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
