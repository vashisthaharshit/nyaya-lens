"""Offline stand-in for the Nugen inference API (NUGEN_MOCK=1).
Lets you run the app and the eval harness end-to-end with no key and no credits.
The 'aligned' mock knows the mapping table; the 'base' mock answers with stale IPC numbers."""
from __future__ import annotations

import hashlib
import random
import re

from . import legal


class MockNugen:
    def chat(self, model, messages, max_tokens=400, temperature=0.1, **kw):
        q = messages[-1]["content"]
        q_only = q.split("Question:")[-1]
        aligned = "aligned" in model or "Verified section mapping" in q
        rnd = random.Random(int(hashlib.md5((model + q_only).encode()).hexdigest(), 16))
        ans, conf = self._answer(q_only, aligned, rnd)
        return {"choices": [{"message": {"role": "assistant", "content": ans}}],
                "usage": {"total_tokens": len(q.split()) + len(ans.split())},
                "confidence_score": conf if "aligned" in model else None}

    def _answer(self, q, aligned, rnd):
        cites = legal.extract_citations(q)
        hits = []
        for c in cites:
            hits += legal.convert(c.act or "IPC", c.section)
        if not hits:
            words = set(re.findall(r"[a-z]+", q.lower()))
            scored = sorted(legal.mappings(), key=lambda m: -len(words & set(re.findall(r"[a-z]+", m.subject.lower()))))
            hits = scored[:1]
        m = hits[0]
        if aligned and rnd.random() < 0.88:
            if m.omitted:
                return f"{m.old_code} {m.old_section} has been omitted from the {m.new_code}; there is no equivalent.", rnd.randint(70, 95)
            old = "" if m.is_new else f" It replaces {m.old_code} {m.old_section}."
            return f"This falls under {m.new_code} Section {m.new_section} ({m.subject}).{old}", rnd.randint(72, 97)
        if m.is_new or m.omitted or rnd.random() < 0.6:
            return f"This is covered by Section {m.old_section if m.old_section != '-' else '420'} of the IPC.", rnd.randint(25, 60)
        return f"Under the BNS this is Section {m.old_section}.", rnd.randint(25, 60)

    def embed(self, model, inputs):
        out = []
        for t in inputs:
            v = [0.0] * 64
            for w in re.findall(r"[a-z]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
            out.append(v)
        return out

    def rerank(self, model, query, documents, top_n=5):
        return [{"index": i, "relevance_score": 1 / (i + 1)} for i in range(min(top_n, len(documents)))]
