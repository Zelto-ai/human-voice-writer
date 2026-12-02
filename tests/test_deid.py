from voice.deid import Deidentifier, leak_candidates, parse_extra, sensitive_category


def D(**kw):
    kw.setdefault("use_ner", False)  # tests must not depend on a spaCy model being installed
    return Deidentifier(**kw)


def test_regex_entities_get_typed_placeholders():
    d = D()
    out = d.redact("Mail ana@acme.example or call +1 415 555 0199, see https://acme.example/x. "
                   "Card 4111 1111 1111 1111, IBAN DE89 3704 0044 0532 0130 00, ssn 123-45-6789, ping @tombaker")
    for ph in ("<EMAIL_1>", "<PHONE_1>", "<URL_1>", "<CARD_1>", "<IBAN_1>", "<ID_1>", "<HANDLE_1>"):
        assert ph in out, (ph, out)
    assert "ana@" not in out and "415" not in out and "4111" not in out


def test_money_dates_and_times_are_not_phones():
    d = D()
    text = "Pilot is $4,500 or 10.000.000 pesos, starts 2024-01-15 at 10:30, ramp cut 40%"
    assert d.redact(text) == text


def test_placeholders_are_consistent_across_messages():
    d = D(known_names=["Lucía Gómez", "Tom Baker"])
    a = d.redact("Hablé con Lucía Gómez ayer")
    b = d.redact("lucía dijo que sí, y Tom también")
    c = d.redact("Tom Baker <tom@globex.example> y Lucía")
    assert "<PERSON_1>" in a and "<PERSON_1>" in b and "<PERSON_1>" in c  # Lucía, full and first name
    assert "<PERSON_2>" in b and "<PERSON_2>" in c  # Tom
    assert "<EMAIL_1>" in c


def test_keeps_users_own_name_company_and_domain():
    d = D(keep=["Sam Rivera", "Northwind Labs"], known_names=["Sam Rivera", "Priya Shah"],
          keep_domains=["northwind.example"])
    out = d.redact("Hi Priya, Sam from Northwind Labs here. Reply to sam@northwind.example or https://northwind.example/demo")
    assert "Sam" in out and "Northwind Labs" in out
    assert "sam@northwind.example" in out and "https://northwind.example/demo" in out
    assert "Priya" not in out and "<PERSON_1>" in out


def test_greeting_heuristic_catches_unknown_names():
    d = D()
    assert d.redact("Hola Martina, cómo va?") == "Hola <PERSON_1>, cómo va?"
    assert d.redact("Thanks Kofi!") == "Thanks <PERSON_2>!"


def test_extra_redact_terms_and_types():
    assert parse_extra(["Juancho", "Acme Corp=COMPANY"]) == [("Juancho", "PERSON"), ("Acme Corp", "COMPANY")]
    d = D(extra_redact=["Juancho", "Acme Corp=COMPANY"])
    out = d.redact("juancho said Acme Corp signed")
    assert out == "<PERSON_1> said <COMPANY_1> signed"
    assert d.redact_extra("ya le dije a Juancho") == "ya le dije a <PERSON_1>"


def test_common_words_are_not_redacted_as_names():
    d = D(known_names=["Will Smith", "Grace Hopper"])
    out = d.redact("I will send it, by the grace of god. Will Smith agreed.")
    assert out.startswith("I will send it, by the grace of god.")
    assert "Smith" not in out


def test_state_round_trip_keeps_numbering():
    d1 = D(known_names=["Priya Shah"])
    d1.redact("Priya Shah")
    d2 = D(state=d1.state(), known_names=["Dana Lee", "Priya Shah"])
    assert d2.redact("Dana Lee and Priya Shah") == "<PERSON_2> and <PERSON_1>"


def test_sensitive_messages_detected():
    assert sensitive_category("my password is hunter2") == "credentials"
    assert sensitive_category("tengo turno con el médico") == "health"
    assert sensitive_category("pasame tu CBU y te transfiero") == "personal_finance"
    assert sensitive_category("te amo") == "intimate"
    assert sensitive_category("pricing is $4,500 per quarter") is None
    assert sensitive_category("my password is x", categories=["health"]) is None


def test_leak_candidates_surface_capitalized_leftovers():
    leaks = leak_candidates(["I talked to <PERSON_1> and then Bartholomew joined", "ok"], keep=["Sam"])
    assert any(l["term"] == "Bartholomew" for l in leaks)


def test_names_that_are_everyday_words():
    d = D(known_names=["Love Jensen", "Juan Pérez", "Lo", "Mar", "Tatiana Teles- Networking para tímidos"],
          common_words={"love", "lo", "mar", "para"})
    out = d.redact("I'd love to chat, Love Jensen said yes, and juan too. lo hacemos para el mar")
    assert out.startswith("I'd love to chat, <PERSON_")
    assert "juan" not in out and "Jensen" not in out
    assert out.endswith("lo hacemos para el mar")  # 'Lo', 'Mar' contacts and the title's 'para' never match words


def test_ner_false_positive_filter():
    d = D(common_words={"loved", "voice"})
    assert d._ner_false_positive("AI") and d._ner_false_positive("Loved") and d._ner_false_positive("Monday")
    assert d._ner_false_positive("AI QA") and not d._ner_false_positive("Martina Rossi")


def test_everyday_words_need_language_frequency():
    from voice.prepare import everyday_words
    got = everyday_words({"para", "lo", "love", "tony", "shawn", "juan"})
    assert {"para", "lo", "love"} <= got and not ({"tony", "shawn", "juan"} & got)


def test_only_first_names_and_rare_words_match_alone():
    d = D(known_names=["Kenson Origami Agents", "FM Media Works", "Julian Fainzaig", "San", "Francisco Pollio"])
    out = d.redact("our agents works great in San Francisco and Uruguay. Julian said hi, cc Fainzaig and Kenson")
    assert "agents works great in San Francisco and Uruguay" in out  # words and places untouched
    assert "Julian" not in out and "Fainzaig" not in out and "Kenson" not in out


def test_own_name_kept_with_or_without_accent():
    d = D(keep=["Agustin Suarez"], known_names=["Agustín Suárez", "Pedro Díaz"])
    out = d.redact("soy Agustín, hablé con Pedro")
    assert "Agustín" in out and "Pedro" not in out
