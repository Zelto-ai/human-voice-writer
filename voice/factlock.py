"""Fact lock: names, numbers, links and the ask in the draft must survive the rewrite unchanged,
and the rewrite must not introduce new numbers, links or emails."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .deid import COMMON, EMAIL, PLACEHOLDER, URL

HANDLE = re.compile(r"(?<![\w.@])@[A-Za-z0-9_]{2,30}\b")
NUMBER = re.compile(
    r"(?<![\w<_])[$€£]?\d(?:[\d.,:/]*\d)?(?:%|[kKmMxX]\b|\s?(?:am|pm|a\.m\.|p\.m\.|hs|h)\b)?(?![\w>])", re.I
)
PROPER = re.compile(r"\b[A-ZÁÉÍÓÚÑ][\wáéíóúñü&'-]*(?:\s+[A-ZÁÉÍÓÚÑ][\wáéíóúñü&'-]*)*")
# Request phrases (not topic words: "I'm on the call" is not an ask, "can we call" is).
CTA = re.compile(
    r"\b(let'?s|can we|could we|shall we|would you|could you|can you|are you (open|free|available|up)|"
    r"open to|worth a|book|schedule|grab|send (me|over)|let me know|lmk|thoughts|interested in|"
    r"agendemos|agendamos|agendar|te parece|podemos|podr[ií]amos|pod[eé]s|avis[aá]me|te interesa|"
    r"coordinamos|hablamos|charlamos|me pas[aá]s|mand[aá]me)\b",
    re.I,
)
DATE_WORDS = set("""monday tuesday wednesday thursday friday saturday sunday january february march april may
june july august september october november december lunes martes miercoles miércoles jueves viernes sabado
sábado domingo""".split())
FACT_STOP = COMMON - DATE_WORDS
EXTRA_STOP = {"dear", "best", "regards", "thanks", "cheers", "hi", "hey", "hello", "hola", "saludos",
              "gracias", "abrazo", "un", "una", "el", "la", "los", "las", "de", "por", "para", "si", "no",
              "pd", "ps", "p.s", "re", "fwd", "would", "could", "should", "just", "quick", "also", "happy",
              "great", "looking", "let", "please", "sorry", "sure", "here", "there", "what", "when", "how",
              "why", "who", "where", "do", "does", "did", "have", "has", "had", "can", "are", "is", "it's",
              "im", "i'm", "we're", "you're", "that's"}


@dataclass
class FactCheck:
    ok: bool
    missing: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    ask_ok: bool = True

    def to_dict(self) -> dict:
        return {"ok": self.ok, "missing": self.missing, "added": self.added, "ask_ok": self.ask_ok}


def norm_number(s: str) -> str:
    s = s.strip().rstrip(".,:/").lower()
    s = re.sub(r"\s?(am|pm|a\.m\.|p\.m\.|hs|h)$", "", s)  # 4pm == 4 pm == 4
    s = re.sub(r"[$€£%]", "", s)
    # 1,000 / 1.000 / 1 000 as thousands -> 1000 ; keep decimals like 2.5
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):
        s = re.sub(r"[.,]", "", s)
    return s.replace(",", ".")


def numbers(text: str) -> set[str]:
    text = URL.sub(" ", EMAIL.sub(" ", PLACEHOLDER.sub(" ", text)))
    return {norm_number(m.group(0)) for m in NUMBER.finditer(text) if re.search(r"\d", m.group(0))}


def proper_nouns(text: str) -> set[str]:
    """Capitalized words that are not just sentence starts or common words."""
    clean = URL.sub(" ", EMAIL.sub(" ", PLACEHOLDER.sub(" ", text)))
    out = set()
    for m in PROPER.finditer(clean):
        start = m.start()
        prefix = clean[:start].rstrip()
        sentence_start = not prefix or prefix[-1] in ".!?\n:¡¿" or clean[max(0, start - 1)] == "\n"
        for w in m.group(0).split():
            wl = w.lower().strip("'")
            if wl in FACT_STOP or wl in EXTRA_STOP or len(w) < 2:
                continue
            if sentence_start and w == m.group(0).split()[0] and len(m.group(0).split()) == 1:
                # a lone capitalized word starting a sentence is usually not a name; keep it only if
                # it appears capitalized mid-sentence elsewhere
                if not re.search(r"[^.!?\n]\s" + re.escape(w) + r"\b", clean):
                    continue
            out.add(w.strip("'"))
    return out


def facts(draft: str) -> dict[str, set[str]]:
    return {
        "placeholders": {m.group(0) for m in PLACEHOLDER.finditer(draft)},
        "urls": {u.rstrip(".,;:!?)") for u in URL.findall(draft)},
        "emails": set(EMAIL.findall(draft)),
        "handles": set(HANDLE.findall(draft)),
        "numbers": numbers(draft),
        "names": proper_nouns(draft),
    }


def has_ask(text: str) -> bool:
    return "?" in text or bool(CTA.search(text))


BOILERPLATE = re.compile(
    r"(please )?(let me know|feel free to reach out|don'?t hesitate to (reach out|contact me))( if you have any questions| if you need anything( else)?)?[.!]?"
    r"|(i )?look(ing)? forward to hearing from you[.!]?|no dudes en (escribirme|contactarme)[.!]?|quedo atent[oa][^.]*[.!]?",
    re.I,
)


def ask_kept(draft: str, output: str) -> bool:
    """The ask survives: a question stays a question, and a CTA keeps one of its CTA words.
    Generic AI boilerplate ("let me know if you have any questions") is not an ask."""
    draft = BOILERPLATE.sub("", draft)
    if "?" in draft:
        return "?" in output
    asks = {m.group(0).lower() for m in CTA.finditer(draft)}
    return not asks or any(a in output.lower() for a in asks)


import unicodedata

# Shorthand people really use for names in drafts ("San Francisco" -> "sf").
ALIASES = {"san francisco": ["sf"], "new york": ["ny", "nyc"], "los angeles": ["la"], "buenos aires": ["bsas", "bs as", "baires"],
           "united states": ["us", "usa", "eeuu"], "mexico city": ["cdmx"], "ciudad de mexico": ["cdmx"],
           "montevideo": ["mvd"], "sao paulo": ["sp"], "silicon valley": ["sv"]}


def fold(s: str) -> str:
    """Lowercase and strip accents: users often skip accents in chat ("AVÍO" -> "avio")."""
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "´": "'"})


def check(draft: str, output: str) -> FactCheck:
    draft, output = draft.translate(QUOTES), output.translate(QUOTES)
    f = facts(draft)
    out_l = output.lower()
    missing = []
    for kind in ("placeholders", "urls", "emails", "handles"):
        for v in sorted(f[kind]):
            if v.lower() not in out_l:
                missing.append(v)
    out_nums = numbers(output)
    missing += sorted(n for n in f["numbers"] if n not in out_nums)
    out_f, draft_f = fold(output), fold(draft)
    satisfied: set[str] = set()
    for long, shorts in ALIASES.items():
        if long in draft_f and any(re.search(r"(?<!\w)" + re.escape(x) + r"(?!\w)", out_f) for x in shorts):
            satisfied |= set(long.split())
    for name in sorted(f["names"]):
        n = fold(name)
        if n in satisfied:
            continue
        if not re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", out_f):
            missing.append(name)
    added = sorted(n for n in out_nums if n not in f["numbers"])
    added += sorted(u.rstrip(".,;:!?)") for u in URL.findall(output) if u.rstrip(".,;:!?)").lower() not in draft.lower())
    added += sorted(e for e in EMAIL.findall(output) if e.lower() not in draft.lower())
    added += sorted(p for p in {m.group(0) for m in PLACEHOLDER.finditer(output)} if p not in draft)
    ask_ok = ask_kept(draft, output)
    return FactCheck(ok=not missing and not added and ask_ok, missing=missing, added=added, ask_ok=ask_ok)


# ---- masking for humanize: formats the model saw as placeholders in training ----------------
MASKS = [("EMAIL", EMAIL), ("URL", URL), ("HANDLE", HANDLE)]


def mask(draft: str, names: bool = True) -> tuple[str, dict[str, str]]:
    """Replace emails/URLs/handles (and names) with placeholders so the model can't drop or mangle them."""
    mapping: dict[str, str] = {}
    counters: dict[str, int] = {}
    text = draft
    used = {m.group(0) for m in PLACEHOLDER.finditer(draft)}
    for typ, rx in MASKS:
        def repl(m: re.Match, typ=typ) -> str:
            v = m.group(0)
            trail = ""
            while v and v[-1] in ".,;:!?)":
                trail = v[-1] + trail
                v = v[:-1]
            for ph, val in mapping.items():
                if val == v:
                    return ph + trail
            n = counters.get(typ, 50)  # high numbers avoid clashing with dataset placeholders
            while f"<{typ}_{n + 1}>" in used:
                n += 1
            counters[typ] = n + 1
            ph = f"<{typ}_{n + 1}>"
            mapping[ph] = v
            return ph + trail
        text = rx.sub(repl, text)
    if names:
        text = _mask_names(text, mapping, used)
    return text, mapping


GREET_BEFORE = re.compile(r"(?i)\b(hi|hey|hello|dear|hola|thanks|thank you|gracias|querid[oa]|estimad[oa])[\s,]+$")


def _mask_names(text: str, mapping: dict[str, str], used: set[str]) -> str:
    """Names become <PERSON_n>/<COMPANY_n>: training enforced that placeholders always survive, so the
    model copies them reliably, while it often drops or restyles raw names ("At Zelto, we" -> "We")."""
    # acronyms (AI, SF, CEO) stay as text: they read like ordinary words and the fact lock still checks them
    words = {w for w in proper_nouns(text)
             if fold(w) not in DATE_WORDS and not w.isdigit() and not (len(w) <= 4 and w.isupper())}
    if not words:
        return text
    alt = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    run = re.compile(r"(?<![\w<])(?:" + alt + r")(?:[ ](?:" + alt + r"))*(?![\w>])")
    counters = {"PERSON": 60, "COMPANY": 60}

    def repl(m: re.Match) -> str:
        v = m.group(0)
        for ph, val in mapping.items():
            if val == v:
                return ph
        typ = "PERSON" if GREET_BEFORE.search(text[: m.start()]) else "COMPANY"
        n = counters[typ]
        while f"<{typ}_{n + 1}>" in used:
            n += 1
        counters[typ] = n + 1
        ph = f"<{typ}_{n + 1}>"
        mapping[ph] = v
        return ph

    return run.sub(repl, text)


def unmask(text: str, mapping: dict[str, str]) -> str:
    for ph, v in mapping.items():
        text = text.replace(ph, v)
    return text
