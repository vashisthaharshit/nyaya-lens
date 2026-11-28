"""Legal-domain helpers: mapping table, citation extraction, verification and scoring."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from . import config

ACT_NAMES = {
    "BNS": "Bharatiya Nyaya Sanhita, 2023",
    "BNSS": "Bharatiya Nagarik Suraksha Sanhita, 2023",
    "BSA": "Bharatiya Sakshya Adhiniyam, 2023",
    "IPC": "Indian Penal Code, 1860",
    "CrPC": "Code of Criminal Procedure, 1973",
    "IEA": "Indian Evidence Act, 1872",
}
OLD_TO_NEW = {"IPC": "BNS", "CrPC": "BNSS", "IEA": "BSA"}

_ACT_ALIASES = [
    (r"BNSS|Nagarik\s+Suraksha\s+Sanhita", "BNSS"),
    (r"BNS|Nyaya\s+Sanhita", "BNS"),
    (r"BSA|Sakshya\s+Adhiniyam", "BSA"),
    (r"IPC|Indian\s+Penal\s+Code", "IPC"),
    (r"Cr\.?\s?P\.?\s?C|Code\s+of\s+Criminal\s+Procedure", "CrPC"),
    (r"IEA|Evidence\s+Act", "IEA"),
]
_ACT_RE = "|".join(f"(?:{a})" for a, _ in _ACT_ALIASES)
_SEC = r"(?P<sec>\d{1,3}(?-i:[A-Z]{0,2}))(?![\d])(?P<sub>(?:\(\d+\))*)"
# "BNS 103", "BNS Section 103(1)", "Section 103 of the BNS", "S. 318(4) BNS", "§103"
_PATTERNS = [
    re.compile(rf"(?P<act>{_ACT_RE})\s*,?\s*(?:,?\s*(?:1860|1872|1973|2023)\s*)?(?:section|sec\.?|s\.|§)?\s*{_SEC}", re.I),
    re.compile(rf"(?:section|sec\.?|s\.|§)\s*{_SEC}\s*(?:of\s+(?:the\s+)?(?:Bharatiya\s+)?)?(?P<act>{_ACT_RE})?", re.I),
]


def canon_act(raw: str | None) -> str | None:
    if not raw:
        return None
    for pat, name in _ACT_ALIASES:
        if re.fullmatch(pat, raw.strip(), re.I):
            return name
    return None


@dataclass(frozen=True)
class Citation:
    act: str | None
    section: str          # e.g. "103"
    sub: str = ""         # e.g. "(1)"

    @property
    def label(self) -> str:
        return f"{self.act + ' ' if self.act else 'Section '}{self.section}{self.sub}"


def extract_citations(text: str) -> list[Citation]:
    found: dict[tuple, Citation] = {}
    for pat in _PATTERNS:
        for m in pat.finditer(text or ""):
            sec, sub = m.group("sec").upper(), m.group("sub") or ""
            act = canon_act(m.groupdict().get("act"))
            key = (act, sec, sub)
            # prefer an act-qualified citation over a bare one for the same number
            if (None, sec, sub) in found and act:
                del found[(None, sec, sub)]
            if act is None and any(k[1] == sec and k[2] == sub for k in found):
                continue
            found[key] = Citation(act, sec, sub)
    return list(found.values())


def split_ref(ref: str) -> tuple[str, str]:
    m = re.fullmatch(r"(\d{1,3}[A-Z]{0,2})((?:\(\d+\))*)", ref.strip().upper())
    return (m.group(1), m.group(2)) if m else (ref, "")


# ---------------------------------------------------------------- mapping table
@dataclass
class Mapping:
    old_code: str
    old_section: str
    new_code: str
    new_section: str
    subject: str

    @property
    def omitted(self) -> bool:
        return self.new_section.upper() == "OMITTED"

    @property
    def is_new(self) -> bool:
        return self.old_code == "NEW"


@lru_cache
def mappings() -> list[Mapping]:
    with config.MAPPINGS_FILE.open(encoding="utf-8") as f:
        return [Mapping(**{k: v.strip() for k, v in row.items()}) for row in csv.DictReader(f)]


def convert(code: str, section: str) -> list[Mapping]:
    code = canon_act(code) or code
    sec = section.strip().upper()
    out = [m for m in mappings() if m.old_code.upper() == code.upper()
           and (m.old_section.upper() == sec or split_ref(m.old_section)[0] == sec)]
    if not out:  # reverse lookup (new -> old)
        out = [m for m in mappings() if m.new_code.upper() == code.upper()
               and split_ref(m.new_section)[0] == split_ref(sec)[0]]
    return out


# ------------------------------------------------------------- section index
@lru_cache
def section_index() -> dict[tuple[str, str], dict]:
    idx: dict[tuple[str, str], dict] = {}
    if config.SECTIONS_FILE.exists():
        for line in config.SECTIONS_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                rec = json.loads(line)
                idx[(rec["act"], str(rec["section"]).upper())] = rec
    return idx


def verify(c: Citation) -> str:
    """'verified' if the cited new-code section exists in the parsed acts,
    'stale' if it is an old-code (IPC/CrPC/IEA) citation, 'unknown' if it cannot be
    found, 'unchecked' if the acts have not been parsed yet."""
    if c.act in OLD_TO_NEW:
        return "stale"
    idx = section_index()
    if not idx:
        return "unchecked"
    acts = [c.act] if c.act else ["BNS", "BNSS", "BSA"]
    return "verified" if any((a, c.section) in idx for a in acts) else "unknown"


# ------------------------------------------------------------------- scoring
OMISSION_WORDS = ("omitted", "not retained", "no longer", "removed", "decriminal",
                  "no equivalent", "no corresponding", "not included", "dropped",
                  "does not exist", "not an offence", "not carried")


@dataclass
class Score:
    correct: bool
    cited: list[str] = field(default_factory=list)
    stale: bool = False          # answered with the old code's number as if current
    hallucinated: int = 0        # cited new-code sections that do not exist
    reason: str = ""


def score(item: dict, answer: str) -> Score:
    cites = extract_citations(answer)
    labels = [c.label for c in cites]
    nums = {c.section for c in cites if c.act not in OLD_TO_NEW}
    low = (answer or "").lower()
    hallucinated = sum(1 for c in cites if verify(c) == "unknown")

    if item.get("expect_omitted"):
        ok = any(w in low for w in OMISSION_WORDS)
        return Score(ok, labels, False, hallucinated, "" if ok else "did not say omitted")

    must = [split_ref(s)[0] for s in item.get("must_cite", [])]
    cited_ok = all(m in nums for m in must)
    # keywords only matter when the question asks what a section *means*; for every other
    # category, citing the right section number is the whole answer
    kw = (item.get("must_mention_any") or []) if item.get("category") == "reverse" else []
    kw_ok = (not kw) or any(k.lower() in low for k in kw)
    old = item.get("old_section")
    stale = bool(old) and not cited_ok and (split_ref(old)[0] in {c.section for c in cites})
    reason = "" if cited_ok and kw_ok else ("missing " + ",".join(must) if not cited_ok else "missing keyword")
    return Score(cited_ok and kw_ok, labels, stale, hallucinated, reason)


# ------------------------------------------------------------ topic matching
_GENERIC = {"punishment", "offence", "offences", "section", "person", "persons", "act", "acts",
            "order", "case", "cases", "court", "power", "powers", "certain", "other", "means"}


def topic_matches(question: str, k: int = 3) -> list[Mapping]:
    """Mapping rows whose subject words appear in the question (stemmed), e.g.
    'murder' -> IPC 302 / BNS 103(1); 'snatched' -> BNS 304 snatching."""
    from .retrieval import tokens
    q = set(tokens(question))
    scored = []
    for m in mappings():
        words = {w for w in tokens(m.subject) if w not in _GENERIC and len(w) > 3}
        if not words:
            continue
        hit = len(words & q) / len(words)
        if hit >= 0.5:
            scored.append((hit, len(words & q), m))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [m for _, _, m in scored[:k]]


def topic_targets(question: str) -> list[tuple[str, str]]:
    return [(m.new_code, split_ref(m.new_section)[0]) for m in topic_matches(question) if not m.omitted]
