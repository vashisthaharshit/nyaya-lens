"""Turn the official bare acts (PDF or TXT in data/raw/) into:
  data/sections.jsonl  - one record per section {act, section, heading, text}  (RAG + citation check)
  data/corpus/*.txt    - plain-text alignment documents (Nugen needs plain text, >=500 words each)

File names decide the act: anything containing 'bnss'/'nagarik' -> BNSS,
'bsa'/'sakshya' -> BSA, 'bns'/'nyaya' -> BNS.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nyaya import config, legal  # noqa: E402

TARGET_WORDS = 1800
MIN_WORDS = 520


def act_of(name: str) -> str | None:
    n = name.lower()
    if "bnss" in n or "nagarik" in n:
        return "BNSS"
    if "bsa" in n or "sakshya" in n:
        return "BSA"
    if "bns" in n or "nyaya" in n:
        return "BNS"
    return None


def read_text(p: Path) -> str:
    if p.suffix.lower() == ".pdf":
        import pdfplumber
        from collections import Counter
        with pdfplumber.open(p) as pdf:
            # Body text is the most common font size. Gazette PDFs print marginal headings,
            # running headers and rules in smaller type; drop anything clearly smaller.
            sizes = Counter(round(c["size"]) for pg in pdf.pages[2:12] for c in pg.chars)
            body = sizes.most_common(1)[0][0] if sizes else 10
            pages = []
            for pg in pdf.pages:
                pg = pg.filter(lambda o, b=body: o.get("object_type") != "char" or o.get("size", b) >= b - 1.2)
                pages.append(pg.extract_text() or "")
            return "\n".join(pages)
    return p.read_text(encoding="utf-8", errors="ignore")


def clean(t: str) -> str:
    t = t.replace("–", "-").replace("—", "-").replace(" ", " ")
    t = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", t)                      # page numbers
    t = re.sub(r"(?mi)^\s*THE GAZETTE OF INDIA.*$", "", t)           # gazette headers
    t = re.sub(r"(?mi)^\s*\[?PART II.*$", "", t)
    t = re.sub(r"(?m)^.*_{8,}.*$", "", t)                                # gazette rule lines
    t = re.sub(r"(?m)^.*(?:_\s*){12,}.*$", "", t)
    t = re.sub(r"-\n(?=[a-z])", "", t)                                 # hyphenated breaks
    t = re.sub(r"[ \t]+", " ", t)
    return t


# A section starts a line; in Gazette PDFs a fragment of the marginal heading
# (1-3 short words, no digits) can precede the number on the same line.
SEC_START = re.compile(r"(?m)^\s*(?:[A-Za-z][A-Za-z,.\-']{0,20}\s+){0,3}?(\d{1,3})\.\s*(?=[A-Z(\"'\u201c])")


def _chain(cands, k):
    """Greedy increasing chain starting at candidate k (a '1.')."""
    starts, last = [cands[k]], 1
    for pos, n in cands[k + 1:]:
        if 1 <= n - last <= 5:
            starts.append((pos, n))
            last = n
    return starts


def split_sections(text: str, act: str) -> list[dict]:
    """Section starts are lines like '103. (1) Whoever...' or '103. Punishment for murder.-(1)...'.
    Official PDFs open with an 'Arrangement of Sections' list that also numbers 1..N,
    so try a chain from every '1.' and keep the one whose sections carry the most text."""
    cands = [(m.start(), int(m.group(1))) for m in SEC_START.finditer(text)]
    chains = [_chain(cands, k) for k, (_, n) in enumerate(cands) if n == 1]
    if not chains:
        return []
    longest = max(len(c) for c in chains)

    def avg_gap(c):  # body sections are long; table-of-contents entries are short
        ends = [p for p, _ in c[1:]] + [len(text)]
        gaps = sorted(e - p for (p, _), e in zip(c, ends))
        return gaps[len(gaps) // 2]  # median, so one huge tail gap can't dominate

    starts = max((c for c in chains if len(c) >= 0.8 * longest), key=avg_gap)
    out = []
    for i, (pos, n) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        body = re.sub(r"\s+", " ", text[pos:end]).strip()
        body = re.sub(rf"^(?:[A-Za-z][A-Za-z,.\-']{{0,20}}\s+){{0,3}}?{n}\.\s*", "", body)
        heading = ""
        m = re.match(r"([A-Z][^.]{3,140}?)\.\s*-\s*", body)   # 'Punishment for murder.-'
        if m:
            heading, body = m.group(1).strip(), body[m.end():]
        out.append({"act": act, "section": str(n), "heading": heading, "text": body})
    return out


def write_corpus(sections: list[dict]) -> list[Path]:
    paths, buf, words, part = [], [], 0, {}

    def flush(act):
        nonlocal buf, words
        if not buf:
            return
        part[act] = part.get(act, 0) + 1
        p = config.CORPUS / f"{act.lower()}_part{part[act]:02d}.txt"
        header = f"{legal.ACT_NAMES[act]} ({act}) - in force from 1 July 2024.\n\n"
        p.write_text(header + "\n\n".join(buf) + "\n", encoding="utf-8")
        paths.append(p)
        buf, words = [], 0

    cur_act = None
    for s in sections:
        if s["act"] != cur_act:
            flush(cur_act)
            cur_act = s["act"]
        title = f"{s['act']} Section {s['section']}" + (f" - {s['heading']}" if s["heading"] else "")
        block = f"{title}.\n{legal.ACT_NAMES[s['act']]}, Section {s['section']}: {s['text']}"
        buf.append(block)
        words += len(block.split())
        if words >= TARGET_WORDS:
            flush(cur_act)
    flush(cur_act)

    # merge a too-short tail into the previous file of the same act
    for p in list(paths):
        if len(p.read_text(encoding="utf-8", errors="replace").split()) < MIN_WORDS:
            prev = [q for q in paths if q is not p and q.name.split("_")[0] == p.name.split("_")[0]]
            if prev:
                prev[-1].write_text(prev[-1].read_text(encoding="utf-8", errors="replace") + "\n" + p.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
                p.unlink()
                paths.remove(p)
    return paths


def write_mapping_doc() -> Path:
    lines = ["Correspondence between the old and new criminal laws of India.",
             "On 1 July 2024 the Indian Penal Code, 1860 (IPC) was replaced by the Bharatiya Nyaya Sanhita, 2023 (BNS); "
             "the Code of Criminal Procedure, 1973 (CrPC) by the Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS); "
             "and the Indian Evidence Act, 1872 by the Bharatiya Sakshya Adhiniyam, 2023 (BSA). "
             "Section numbers changed, so an old section number must never be cited as if it were a new one. "
             "For example, murder is BNS 103, not BNS 302.", ""]
    for m in legal.mappings():
        new_full = legal.ACT_NAMES[m.new_code]
        if m.is_new:
            lines.append(f"{m.new_code} Section {m.new_section} ({new_full}) deals with {m.subject}. "
                         f"This is a new offence with no direct equivalent in the old code.")
        elif m.omitted:
            lines.append(f"{m.old_code} Section {m.old_section} ({legal.ACT_NAMES[m.old_code]}) - {m.subject}. "
                         f"It has been omitted and has no equivalent section in the {new_full}.")
        else:
            lines.append(f"{m.old_code} Section {m.old_section} ({m.subject}) of the {legal.ACT_NAMES[m.old_code]} "
                         f"corresponds to {m.new_code} Section {m.new_section} of the {new_full}. "
                         f"Question: what is the {m.new_code} equivalent of {m.old_code} {m.old_section}? "
                         f"Answer: {m.new_code} {m.new_section} ({m.subject}).")
    p = config.CORPUS / "old_to_new_mapping.txt"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def main():
    config.CORPUS.mkdir(parents=True, exist_ok=True)
    for old in config.CORPUS.glob("*.txt"):
        old.unlink()
    raws = sorted(p for p in config.RAW.iterdir() if p.suffix.lower() in (".pdf", ".txt"))
    if not raws:
        print("No files in data/raw/. Run scripts/00_download_acts.py or add the PDFs yourself.")
    all_secs: list[dict] = []
    for p in raws:
        act = act_of(p.name)
        if not act:
            print(f"  skip {p.name} (cannot tell which act from the file name)")
            continue
        secs = split_sections(clean(read_text(p)), act)
        print(f"  {p.name}: {act}, {len(secs)} sections (last = {secs[-1]['section'] if secs else '-'})")
        all_secs.extend(secs)
    config.SECTIONS_FILE.write_text("".join(json.dumps(s) + "\n" for s in all_secs), encoding="utf-8")
    paths = write_corpus(all_secs) + [write_mapping_doc()]
    for p in paths:
        print(f"  corpus/{p.name}: {len(p.read_text(encoding="utf-8", errors="replace").split())} words")
    print(f"sections: {len(all_secs)} -> {config.SECTIONS_FILE.relative_to(config.ROOT)}; corpus files: {len(paths)}")
    expected = {"BNS": 358, "BNSS": 531, "BSA": 170}
    for act, n in expected.items():
        got = sum(1 for s in all_secs if s["act"] == act)
        if got and got < n * 0.9:
            print(f"  WARNING: {act} has {got}/{n} sections parsed - check the PDF text extraction.")


if __name__ == "__main__":
    main()
