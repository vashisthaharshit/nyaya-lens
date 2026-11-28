"""Build Q&A training datasets (JSONL) for Nugen alignment.

  data/train_full.jsonl   - every parsed section (section -> topic, topic -> section) + mapping Q&A
  data/train_small.jsonl  - mapping Q&A only (fallback if the server rejects the big file)

Each line: {"instruction": ..., "response": ...}  (same keys as Nugen benchmark samples).
Note: mapping rows overlap with the golden 'mapping'/'reverse' questions; the 'scenario'
and 'trap' categories stay unseen, so report those separately as the generalisation test.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nyaya import config, legal  # noqa: E402


def gist(rec: dict, n: int = 45) -> str:
    if rec.get("heading"):
        return rec["heading"].rstrip(".")
    words = re.sub(r"^\(\d+\)\s*", "", rec["text"]).split()
    return " ".join(words[:n]) + (" ..." if len(words) > n else "")


def mapping_pairs() -> list[dict]:
    out = []
    for m in legal.mappings():
        nf = legal.ACT_NAMES[m.new_code]
        if m.is_new:
            out += [{"instruction": f"Which section of the {nf} deals with {m.subject.lower()}?",
                     "response": f"{m.new_code} Section {m.new_section} ({m.subject}). This is a new provision with no equivalent in the old code."},
                    {"instruction": f"What does {m.new_code} {m.new_section} cover?",
                     "response": f"{m.new_code} {m.new_section} covers {m.subject.lower()}. It is new in the {m.new_code}."}]
        elif m.omitted:
            out += [{"instruction": f"What is the {m.new_code} equivalent of {m.old_code} Section {m.old_section}?",
                     "response": f"There is none. {m.old_code} {m.old_section} ({m.subject}) was omitted from the {nf}."},
                    {"instruction": f"Is {m.old_code} {m.old_section} still in force under the new criminal laws?",
                     "response": f"No. {m.old_code} {m.old_section} was omitted; the {m.new_code} has no corresponding section."}]
        else:
            ans = f"{m.new_code} Section {m.new_section} ({m.subject}). It replaced {m.old_code} {m.old_section} on 1 July 2024."
            out += [{"instruction": f"What is the {m.new_code} equivalent of {m.old_code} Section {m.old_section}?", "response": ans},
                    {"instruction": f"{m.old_code} {m.old_section} has been repealed. Which section applies now?", "response": ans},
                    {"instruction": f"Which {m.new_code} section deals with {m.subject.lower()}?", "response": ans},
                    {"instruction": f"Is {m.new_code} {legal.split_ref(m.old_section)[0]} the same as {m.old_code} {m.old_section}?",
                     "response": f"No. Section numbers changed. {m.old_code} {m.old_section} is now {m.new_code} {m.new_section} ({m.subject})."}]
    return out


def section_pairs() -> list[dict]:
    out = []
    for line in config.SECTIONS_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
        r = json.loads(line)
        act, sec, g = r["act"], r["section"], gist(r)
        nf = legal.ACT_NAMES[act]
        out.append({"instruction": f"What does {act} Section {sec} deal with?",
                    "response": f"{act} Section {sec} of the {nf}: {g}."})
        if r.get("heading"):
            out.append({"instruction": f"Which section of the {nf} covers '{g.lower()}'?",
                        "response": f"{act} Section {sec}."})
    return out


def main():
    small = mapping_pairs()
    full = small + section_pairs()
    for name, rows in (("train_small.jsonl", small), ("train_full.jsonl", full)):
        p = config.DATA / name
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{name}: {len(rows)} pairs, {p.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
