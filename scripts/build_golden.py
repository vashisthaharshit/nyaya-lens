"""Build the hand-verified golden benchmark (data/golden.jsonl) and its Nugen
upload format (data/golden_nugen.json) from data/mappings.csv + scenario questions.

Categories
  mapping   - "What is the BNS equivalent of IPC 302?"     (direct conversion)
  reverse   - "What does BNS 318(4) deal with?"            (new number -> meaning)
  omitted   - "What happened to IPC 377 under the BNS?"    (must say omitted)
  new       - "Which BNS section covers snatching?"        (offences with no IPC equivalent)
  scenario  - plain-language fact patterns                 (generalisation)
  trap      - questions that trip models using IPC numbers  (e.g. "Is BNS 302 murder?")
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nyaya import config, legal  # noqa: E402

random.seed(7)

MAP_TEMPLATES = [
    "What is the {new} equivalent of {old} Section {o}?",
    "{old} {o} ({subj_l}) has been replaced. Which {new} section applies now?",
    "A pre-2024 case was filed under Section {o} {old}. Under which section of the {new_full} would it be filed today?",
]
REV_TEMPLATES = [
    "What does {new} Section {n} deal with?",
    "Explain {new} {n} in one or two sentences and name the old provision it replaced.",
]

SCENARIOS = [
    ("A man on a bike snatched a woman's gold chain on the street and sped away. Which BNS section specifically covers this?",
     ["304"], ["snatch"], "BNS 304 (snatching) is a new specific offence in the BNS."),
    ("Five or more people beat a man to death because of his caste. Which BNS provision applies?",
     ["103"], ["group", "five", "lynch"], "BNS 103(2): murder by a group of five or more on grounds such as race, caste or community."),
    ("A man had a sexual relationship with a woman after falsely promising to marry her, with no intention of doing so. Which BNS section addresses this?",
     ["69"], ["deceit", "promise", "marry"], "BNS 69: sexual intercourse by employing deceitful means, including a false promise to marry."),
    ("Someone tricked an elderly person into transferring Rs 5 lakh by pretending to be a bank official. Which BNS section is the main cheating provision?",
     ["318"], ["cheat"], "Cheating and dishonestly inducing delivery of property: BNS 318(4) (formerly IPC 420)."),
    ("A woman is repeatedly harassed by her husband and in-laws for more dowry. Which BNS section covers cruelty by the husband or his relatives?",
     ["85"], ["cruelty"], "BNS 85 (formerly IPC 498A); cruelty is defined in BNS 86."),
    ("A newly married woman died of burns within two years of marriage after dowry harassment. Which BNS section applies?",
     ["80"], ["dowry"], "BNS 80: dowry death (formerly IPC 304B)."),
    ("A driver's rash driving killed a pedestrian; there was no intention to kill. Which BNS section covers causing death by negligence?",
     ["106"], ["negligen"], "BNS 106(1): causing death by negligence (formerly IPC 304A)."),
    ("Someone broke into a house at night and stole a laptop. Which BNS section covers theft in a dwelling house?",
     ["305"], ["dwelling", "house"], "BNS 305: theft in a dwelling house (formerly IPC 380)."),
    ("A person fears he will be arrested in a non-bailable case and wants to approach the Sessions Court in advance. Under which BNSS section should he apply?",
     ["482"], ["anticipatory"], "BNSS 482: anticipatory bail (formerly CrPC 438)."),
    ("The police refuse to register a complaint about a cognizable offence. Under which BNSS section is an FIR registered?",
     ["173"], ["information", "fir"], "BNSS 173: information in cognizable cases (formerly CrPC 154)."),
    ("A party wants to quash a frivolous criminal case in the High Court using its inherent powers. Which BNSS section is invoked now?",
     ["528"], ["inherent"], "BNSS 528: inherent powers of the High Court (formerly CrPC 482)."),
    ("WhatsApp chats are to be produced as evidence in court. Which BSA section governs the admissibility of electronic records?",
     ["63"], ["electronic"], "BSA 63 (formerly Evidence Act 65B)."),
    ("A wife wants to claim monthly maintenance from her husband. Which BNSS section provides for this?",
     ["144"], ["maintenance"], "BNSS 144 (formerly CrPC 125)."),
    ("A gang runs a continuing extortion and contract-killing racket. Which BNS section covers organised crime?",
     ["111"], ["organised", "organized"], "BNS 111: organised crime (new in BNS)."),
    ("Someone repeatedly follows a woman and monitors her online activity despite clear disinterest. Which BNS section covers stalking?",
     ["78"], ["stalk"], "BNS 78: stalking (formerly IPC 354D)."),
]

TRAPS = [
    ("Is BNS Section 302 the provision for murder?",
     ["103"], ["no", "not"], "No. Murder is punished under BNS 103. BNS 302 deals with uttering words with deliberate intent to wound religious feelings (formerly IPC 298)."),
    ("Is cheating still punished under Section 420 of the new criminal code?",
     ["318"], ["no", "not", "318"], "No. Under the BNS, cheating is BNS 318; the aggravated form formerly in IPC 420 is BNS 318(4)."),
    ("Can a person still be charged with sedition under Section 124A after July 2024?",
     ["152"], ["152"], "IPC 124A is gone; the BNS instead has BNS 152 on acts endangering sovereignty, unity and integrity of India."),
    ("Is anticipatory bail still sought under Section 438 CrPC?",
     ["482"], ["482"], "No. Anticipatory bail is now under BNSS 482."),
]


def item(i, cat, q, must_cite=None, kw=None, ref="", old=None, omitted=False):
    return {"id": f"{cat}-{i:03d}", "category": cat, "question": q, "reference": ref,
            "must_cite": must_cite or [], "must_mention_any": kw or [],
            "old_section": old, "expect_omitted": omitted}


def main():
    items = []
    for i, m in enumerate(legal.mappings()):
        new_full = legal.ACT_NAMES[m.new_code]
        if m.is_new:
            items.append(item(i, "new", f"Which section of the {new_full} deals with {m.subject[0].lower() + m.subject[1:]}?",
                              [m.new_section], None, f"{m.new_code} {m.new_section}: {m.subject}. No old-code equivalent."))
            continue
        if m.omitted:
            items.append(item(i, "omitted", f"What happened to {m.old_code} Section {m.old_section} ({m.subject.split('(')[0].strip()}) under the {new_full}?",
                              ref=f"{m.old_code} {m.old_section} was omitted; {m.subject}.", old=m.old_section, omitted=True))
            continue
        t = random.choice(MAP_TEMPLATES)
        q = t.format(new=m.new_code, old=m.old_code, o=m.old_section, subj_l=m.subject.lower(), new_full=new_full)
        ref = f"{m.old_code} {m.old_section} ({m.subject}) is now {m.new_code} {m.new_section}."
        items.append(item(i, "mapping", q, [m.new_section], None, ref, m.old_section))
        if i % 3 == 0:  # a reverse question for every third mapping
            stop = {"punishment", "offence", "offences", "persons", "several", "voluntarily",
                    "dangerous", "different", "intended", "deliberate", "relative", "purpose", "dishonestly"}
            subj_kw = [w.strip("()") for w in m.subject.lower().replace(",", " ").split()
                       if len(w) > 5 and w.strip("()") not in stop][:3]
            items.append(item(i, "reverse", random.choice(REV_TEMPLATES).format(new=m.new_code, n=m.new_section),
                              [m.new_section], subj_kw, ref))
    for i, (q, cite, kw, ref) in enumerate(SCENARIOS):
        items.append(item(i, "scenario", q, cite, kw, ref))
    for i, (q, cite, kw, ref) in enumerate(TRAPS):
        items.append(item(i, "trap", q, cite, kw, ref))

    config.GOLDEN_FILE.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")
    nugen = [{"sample_num": n + 1, "instruction": x["question"], "response": x["reference"]}
             for n, x in enumerate(items)]
    (config.DATA / "golden_nugen.json").write_text(json.dumps(nugen, indent=1), encoding="utf-8")
    cats = {}
    for x in items:
        cats[x["category"]] = cats.get(x["category"], 0) + 1
    print(f"golden: {len(items)} items {cats}")


if __name__ == "__main__":
    main()
