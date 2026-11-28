"""Answering: plain model call, or grounded mode (hybrid retrieval + deterministic
old->new section converter), with every citation in the answer verified."""
from __future__ import annotations

import time

from . import config, legal
from .client import Nugen, answer_text
from .retrieval import SectionIndex

_index: SectionIndex | None = None


def index() -> SectionIndex:
    global _index
    if _index is None:
        _index = SectionIndex()
    return _index


def converter_facts(question: str) -> list[str]:
    facts = []
    for c in legal.extract_citations(question):
        if c.act in legal.OLD_TO_NEW or c.act is None:
            for m in legal.convert(c.act or "IPC", c.section):
                if m.omitted:
                    facts.append(f"{m.old_code} {m.old_section} ({m.subject}) has NO equivalent in the {m.new_code}; it was omitted.")
                elif not m.is_new:
                    facts.append(f"{m.old_code} {m.old_section} ({m.subject}) is now {m.new_code} {m.new_section}.")
    # bare numbers next to a topic ("murder ... is it still 302?") and plain-language topics
    for m in legal.topic_matches(question):
        if m.omitted:
            facts.append(f"{m.old_code} {m.old_section} ({m.subject}) has NO equivalent in the {m.new_code}; it was omitted.")
        elif m.is_new:
            facts.append(f"{m.new_code} {m.new_section} covers {m.subject.lower()} (a new provision).")
        else:
            facts.append(f"{m.subject}: now {m.new_code} {m.new_section} (formerly {m.old_code} {m.old_section}).")
    return list(dict.fromkeys(facts))


def ask(api: Nugen, model: str, question: str, grounded: bool = False, k: int = 4,
        rerank: bool = False, max_tokens: int = 350) -> dict:
    t0 = time.time()
    context_labels, user = [], question
    if grounded:
        facts = converter_facts(question)
        hits = index().search(question, k=k, api=api, model=model, rerank=rerank)
        context_labels = [h.label for h in hits]
        ctx = "\n\n".join(h.snippet() for h in hits)
        user = (("Verified section mapping:\n- " + "\n- ".join(facts) + "\n\n") if facts else "") + \
               (f"Relevant provisions:\n{ctx}\n\n" if ctx else "") + \
               f"Question: {question}\nAnswer using the provisions above and cite exact section numbers."
    messages = [{"role": "system", "content": config.SYSTEM_PROMPT}, {"role": "user", "content": user}]
    resp = api.chat(model, messages, max_tokens=max_tokens, temperature=0.1)
    text = answer_text(resp)
    cites = []
    found = legal.extract_citations(text)
    new_cited = {(c.act, c.section) for c in found if c.act not in legal.OLD_TO_NEW}
    for c in found:
        rec = legal.section_index().get((c.act or "", c.section))
        status = legal.verify(c)
        if status == "stale":  # old number mentioned alongside its correct new equivalent = fine
            eq = {(m.new_code, legal.split_ref(m.new_section)[0]) for m in legal.convert(c.act, c.section)}
            if eq & new_cited or any(m.omitted for m in legal.convert(c.act, c.section)):
                status = "context"
        cites.append({"label": c.label, "status": status, "heading": (rec or {}).get("heading", "")})
    return {"answer": text, "citations": cites, "confidence": resp.get("confidence_score"),
            "context": context_labels, "latency_s": round(time.time() - t0, 2),
            "usage": resp.get("usage") or {}, "model": model, "grounded": grounded}
