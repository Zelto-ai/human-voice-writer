"""De-identification: regex + known names from message metadata + optional local NER (spaCy).

Third-party names, phones, emails, addresses, URLs, companies, card/bank numbers and IDs become
consistent placeholders (<PERSON_1>, <COMPANY_1>, ...). The user's own name and company are kept.
Nothing here calls the network.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

PLACEHOLDER = re.compile(r"<([A-Z]+)_(\d+)>")

EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"\b(?:https?://|www\.)[^\s<>()\"']+", re.I)
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
# National IDs only next to a keyword: "10.000.000" alone is usually money.
DNI = re.compile(r"(?i)\b(?:dni|documento|c[eé]dula|passport|pasaporte|rut|cuit|cuil|nif|nie)\b[\s:#nº°.]*([A-Z]?\d[\d.-]{5,12}\d[A-Z]?)")
PHONE = re.compile(
    r"(?<![\w$€])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{1,4}\)[\s.-]?)?\d{1,5}(?:[\s.-]\d{1,5}){1,5}(?![\w])"
    r"|(?<![\w$€])\+\d{8,14}\b|(?<![\w$€.,])\d{9,11}\b(?![.,]\d)"
)
LONG_ID = re.compile(r"(?<![\w$€.,])\d{12,}\b")
HANDLE = re.compile(r"(?<![\w.@])@[A-Za-z0-9_]{2,30}\b")
ADDRESS = re.compile(
    r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Way|Court|Ct)\b\.?"
    r"|\b(?:Calle|Avenida|Av\.|Avda\.|Pasaje|Paseo|Rua|Rúa)\s+(?:[A-ZÁÉÍÓÚÑ][\wáéíóúñ.]*\s?){1,4}\d{1,5}\b"
)
GREETING = re.compile(
    r"\b(?:Hi|Hey|Hello|Dear|Thanks|Thank you|Cheers|Hola|Gracias|Querid[oa]|Estimad[oa]|Buen[oa]s?(?: d[ií]as?| tardes| noches)?|Che|Ciao|Bonjour)"
    r"[ ,]+((?:[A-ZÁÉÍÓÚÑ][a-záéíóúñü]+)(?: [A-ZÁÉÍÓÚÑ][a-záéíóúñü]+)?)\b"
)
DATE_LIKE = re.compile(r"^\d{4}[-./]\d{1,2}[-./]\d{1,2}$|^\d{1,2}[-./]\d{1,2}[-./]\d{2,4}$")

# Common words that also happen to be names; only match these case-sensitively.
COMMON = set("""
a i the and or but if so to of in on at by for with from up out as is it be are was were will can may
mark will bill bob grace hope joy faith rose may june april august summer frank sky dawn art max
ok okay yes no hi hey hello thanks thank team all you me we us our your my he she they them this that
monday tuesday wednesday thursday friday saturday sunday january february march july september
october november december today tomorrow
sol luz paz mar flor rosa pilar angeles dolores cruz luna dale caro che bo pa van cal san angel ideas instinct
lunes martes miercoles miércoles jueves viernes sabado sábado domingo hoy mañana hola gracias
""".split())

SENSITIVE = {
    "credentials": r"\b(password|passcode|contraseña|clave|pin code|c[oó]digo de verificaci[oó]n|verification code|2fa|otp|login code|api key|secret key)\b",
    "health": r"\b(diagnos\w*|doctor|m[eé]dic[oa]|hospital|cl[ií]nica|therap\w*|terapia|psic[oó]log\w*|psychiatr\w*|medication|medicaci[oó]n|prescription|receta m[eé]dica|surgery|cirug[ií]a|cancer|c[aá]ncer|pregnan\w*|embaraz\w*|symptom\w*|s[ií]ntoma\w*|biopsy|biopsia)\b",
    "personal_finance": r"\b(bank account|cuenta bancaria|cbu|cvu|alias cbu|iban|routing number|credit card|tarjeta de cr[eé]dito|loan|pr[eé]stamo|mortgage|hipoteca|debt|deuda|tax return|declaraci[oó]n de impuestos|salary|sueldo|transferime|wire me|venmo me|send me money)\b",
    "intimate": r"\b(i love you|love you babe|te amo|te quiero mucho|mi amor|my love|sexy|nudes?)\b",
}
SENSITIVE_RE = {k: re.compile(v, re.I) for k, v in SENSITIVE.items()}


def sensitive_category(text: str, categories: list[str] | None = None) -> str | None:
    for cat, rx in SENSITIVE_RE.items():
        if categories is not None and cat not in categories:
            continue
        if rx.search(text):
            return cat
    return None


def _luhn(digits: str) -> bool:
    d = [int(c) for c in digits][::-1]
    s = sum(d[0::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])
    return s % 10 == 0


def _phone_ok(v: str) -> bool:
    v = v.strip()
    if len(re.sub(r"\D", "", v)) < 8 or DATE_LIKE.match(v):
        return False
    # thousands-grouped amounts like 10.000.000 or 1,500,000 are money, not phones
    return not re.fullmatch(r"\d{1,3}(?:([.,])\d{3})(?:\1\d{3})*", v)


def _norm(s: str) -> str:
    import unicodedata
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip().lower()


# Places people mention all the time; never turned into names (contacts called "San" or "Francisco" exist).
PLACES = re.compile(
    r"\b(San Francisco|Silicon Valley|Bay Area|New York|Nueva York|Los Angeles|Las Vegas|Buenos Aires|Montevideo|"
    r"Punta del Este|Uruguay|Argentina|Chile|Brasil|Brazil|M[eé]xico|Colombia|Per[uú]|Espa[nñ]a|Spain|Miami|London|"
    r"Londres|Madrid|Barcelona|Lisboa|Lisbon|Paris|Berl[ií]n|Austin|Seattle|Boston|Toronto|LATAM|Latam|SF|NYC)\b"
)


def parse_extra(terms: list[str] | None) -> list[tuple[str, str]]:
    """'Juancho' -> PERSON; 'Acme Corp=COMPANY' -> COMPANY."""
    out = []
    for t in terms or []:
        t = str(t).strip()
        if not t:
            continue
        if "=" in t:
            term, typ = t.rsplit("=", 1)
            out.append((term.strip(), re.sub(r"[^A-Z]", "", typ.upper()) or "PERSON"))
        else:
            out.append((t, "PERSON"))
    return out


def _rare(word: str) -> bool:
    """True for words that are rare in English and Spanish (surnames, not vocabulary)."""
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return True  # without word frequencies, keep matching surnames as before
    w = word.lower()
    return max(zipf_frequency(w, "en"), zipf_frequency(w, "es")) < 3.0


class NER:
    """Optional spaCy NER. Silently disabled if spaCy or a model is not installed."""

    MODELS = ("xx_ent_wiki_sm", "en_core_web_sm", "es_core_news_sm")
    LABELS = {"PERSON": "PERSON", "PER": "PERSON", "ORG": "COMPANY"}

    def __init__(self) -> None:
        self.nlps = []
        try:
            import spacy  # noqa: F401
        except Exception:
            return
        import spacy
        for name in self.MODELS:
            try:
                self.nlps.append(spacy.load(name, disable=["parser", "lemmatizer", "tagger"]))
            except Exception:
                continue

    @property
    def available(self) -> bool:
        return bool(self.nlps)

    @property
    def names(self) -> list[str]:
        return [n.meta.get("lang", "") + "_" + n.meta.get("name", "") for n in self.nlps]

    def entities(self, text: str) -> list[tuple[str, str]]:
        out = []
        for nlp in self.nlps:
            for ent in nlp(text).ents:
                lab = self.LABELS.get(ent.label_)
                if lab and "<" not in ent.text and "_" not in ent.text and len(ent.text) > 1:
                    out.append((ent.text.strip(" .,:;!?\"'"), lab))
        return out


class Deidentifier:
    def __init__(
        self,
        keep: list[str] | None = None,
        known_names: list[str] | None = None,
        extra_redact: list[str] | None = None,
        keep_domains: list[str] | None = None,
        use_ner: bool = True,
        state: dict | None = None,
        common_words: set[str] | None = None,
    ) -> None:
        self.keep_phrases = [k for k in (keep or []) if k and k.strip()]
        self.keep_tokens = {_norm(t) for k in self.keep_phrases for t in re.split(r"[\s@._-]+", k) if len(t) > 1}
        self.keep_tokens |= {_norm(k) for k in self.keep_phrases}
        self.keep_domains = [d.lower() for d in (keep_domains or []) if d]
        self.map: dict[str, str] = dict((state or {}).get("map", {}))
        self.counters: Counter = Counter((state or {}).get("counters", {}))
        self.stats: Counter = Counter()
        self.ner = NER() if use_ner else None
        self.extra = parse_extra(extra_redact)
        # words seen lowercase in the corpus ("love", "rose"): names equal to them match only capitalized
        self.common = COMMON | {w.lower() for w in (common_words or set())}
        self.names: list[str] = []
        self._names_rx: list[re.Pattern] = []
        self.set_known_names(known_names or [])

    # ---- state -------------------------------------------------------------
    def state(self) -> dict:
        return {"map": self.map, "counters": dict(self.counters)}

    def _key(self, typ: str, value: str) -> str:
        return hashlib.sha256(f"{typ}|{_norm(value)}".encode()).hexdigest()[:24]

    def placeholder(self, typ: str, value: str) -> str:
        k = self._key(typ, value)
        if k not in self.map:
            self.counters[typ] += 1
            self.map[k] = f"<{typ}_{self.counters[typ]}>"
        self.stats[typ] += 1
        return self.map[k]

    def _person(self, full: str) -> str:
        """Full names and their single tokens share one placeholder."""
        toks = [t for t in full.split() if len(t) > 2 and _norm(t) not in COMMON]
        if self._key("PERSON", full) not in self.map and len(full.split()) > 1:
            for tok in toks:  # "Tom" seen before "Tom Baker": reuse Tom's placeholder
                k = self._key("PERSON", tok)
                if k in self.map:
                    self.map[self._key("PERSON", full)] = self.map[k]
                    break
        ph = self.placeholder("PERSON", full)
        for tok in full.split():
            if len(tok) > 2 and _norm(tok) not in COMMON:
                k = self._key("PERSON", tok)
                self.map.setdefault(k, ph)
        return ph

    def is_kept(self, value: str) -> bool:
        n = _norm(value)
        if n in self.keep_tokens:
            return True
        toks = [t for t in re.split(r"[\s.]+", n) if t]
        return bool(toks) and all(t in self.keep_tokens for t in toks)

    def set_known_names(self, names: list[str]) -> None:
        clean = set()
        for n in names:
            n = re.sub(r"<[^>]*>|\(.*?\)|[\"']", "", str(n)).strip()
            if "@" in n or not n or len(n) < 3 or self.is_kept(n):
                continue
            if not re.search(r"[A-Za-zÀ-ÿ]", n) or re.search(r"\d{3,}", n):
                continue
            clean.add(n)
        # longest first so "Ana Pérez" wins over "Ana"
        self.names = sorted(clean, key=len, reverse=True)
        # One compiled alternation per case mode: thousands of names cost one pass, not one regex each.
        ci, cs = set(), set()
        for name in self.names:
            toks = name.split()
            if len(toks) == 1 and _norm(name) in self.common:
                continue  # a contact saved as an everyday word ("Lo", "Mar") would match that word everywhere
            (cs if any(_norm(t) in self.common for t in toks) else ci).add(name)
            for i, tok in enumerate(toks):
                # On its own, only a first name, or a rare word (a surname like "Fainzaig"), matches. Later words of
                # business and group names ("Origami Agents", "Media Works", "Aje Uruguay") only match in the full
                # name, and everyday words ("para", "Will") never match alone.
                if len(tok) <= 2 or _norm(tok) in COMMON or _norm(tok) in self.common or self.is_kept(tok):
                    continue
                if i == 0 or _rare(tok):
                    ci.add(tok)

        def build(terms: set[str], flags: int) -> re.Pattern | None:
            if not terms:
                return None
            alt = "|".join(re.escape(x) for x in sorted(terms, key=len, reverse=True))
            return re.compile(r"(?<![\w<])(?:" + alt + r")(?![\w>])", flags)

        # exact full names first, so "Love Jensen" wins over its part "Jensen"
        self._names_rx = [rx for rx in (build(cs, 0), build(ci, re.I)) if rx]

    def _name_repl(self, m: re.Match) -> str:
        v = m.group(0)
        return v if self.is_kept(v) else self._person(v)

    # ---- redaction ---------------------------------------------------------
    def _sub(self, rx: re.Pattern, typ: str, text: str, check=None) -> str:
        def repl(m: re.Match) -> str:
            v = m.group(0)
            if check and not check(v):
                return v
            return self.placeholder(typ, v)
        return rx.sub(repl, text)

    def _redact_name(self, text: str, name: str, typ: str) -> str:
        if self.is_kept(name):
            return text
        flags = 0 if _norm(name) in COMMON else re.I
        rx = re.compile(r"(?<![\w<])" + re.escape(name) + r"(?![\w>])", flags)
        if not rx.search(text):
            return text
        ph = self._person(name) if typ == "PERSON" else self.placeholder(typ, name)
        return rx.sub(ph, text)

    def _ner_false_positive(self, ent: str) -> bool:
        """Small NER models tag acronyms ("AI", "SF") and capitalized ordinary words ("Loved", "Monday")."""
        toks = [_norm(t) for t in re.findall(r"[\wÀ-ÿ'-]+", ent)]
        if not toks:
            return True
        if len(ent) <= 4 and ent.isupper():
            return True
        # "AI QA", "Voice AI": ordinary words plus short acronyms are not a name
        return all(t in self.common or len(t) <= 3 for t in toks)

    def redact_extra(self, text: str) -> str:
        """Apply only extra_redact terms (used on an already de-identified dataset)."""
        for term, typ in self.extra:
            text = self._redact_name(text, term, typ)
        return text

    def redact(self, text: str) -> str:
        if not text:
            return text
        t = text

        def url_ok(v: str) -> bool:
            return not any(d in v.lower() for d in self.keep_domains)

        def email_ok(v: str) -> bool:
            return not any(v.lower().endswith("@" + d) or v.lower().endswith("." + d) for d in self.keep_domains)

        t = self._sub(EMAIL, "EMAIL", t, email_ok)
        t = self._sub(URL, "URL", t, url_ok)
        t = self._sub(IBAN, "IBAN", t)
        t = self._sub(CARD, "CARD", t, lambda v: _luhn(re.sub(r"\D", "", v)))
        t = self._sub(SSN, "ID", t)
        t = DNI.sub(lambda m: m.group(0)[: m.start(1) - m.start(0)] + self.placeholder("ID", m.group(1)), t)
        t = self._sub(LONG_ID, "ID", t)
        t = self._sub(PHONE, "PHONE", t, _phone_ok)
        t = self._sub(ADDRESS, "ADDRESS", t)
        t = self._sub(HANDLE, "HANDLE", t, lambda v: not self.is_kept(v[1:]))

        for term, typ in self.extra:
            t = self._redact_name(t, term, typ)
        places: list[str] = []

        def hide(m: re.Match) -> str:
            places.append(m.group(0))
            return f"\x00{len(places) - 1}\x00"

        t = PLACES.sub(hide, t)
        for rx in self._names_rx:
            t = rx.sub(self._name_repl, t)

        for m in list(GREETING.finditer(t)):
            name = m.group(1)
            first = name.split()[0]
            if not self.is_kept(name) and _norm(first) not in COMMON and not self.is_kept(first):
                t = self._redact_name(t, name, "PERSON")

        if self.ner and self.ner.available:
            for ent, typ in self.ner.entities(t):
                if ent and not self.is_kept(ent) and not self._ner_false_positive(ent):
                    t = self._redact_name(t, ent, typ)
        return re.sub(r"\x00(\d+)\x00", lambda m: places[int(m.group(1))], t)


CAP_WORD = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-ZÁÉÍÓÚÑ][a-záéíóúñü]{2,}\b", re.M)


def leak_candidates(texts: list[str], keep: list[str], top: int = 40) -> list[dict]:
    """Capitalized words mid-sentence and long digit runs still present after redaction.
    The agent reviews these and passes real leaks back as extra_redact."""
    keep_n = {_norm(t) for k in keep for t in k.split()}
    c: Counter = Counter()
    for tx in texts:
        stripped = PLACEHOLDER.sub(" ", tx)
        for m in CAP_WORD.finditer(stripped):
            w = m.group(0)
            if _norm(w) in COMMON or _norm(w) in keep_n:
                continue
            c[w] += 1
        for m in re.finditer(r"\d{6,}", stripped):
            c[m.group(0)] += 1
    return [{"term": w, "count": n} for w, n in c.most_common(top)]


def load_state(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}
