"""Hybrid retrieval over the parsed sections: BM25 (local, no API cost) +
optional dense embeddings and reranking served by the *same* aligned Nugen model."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import config, legal

_TOK = re.compile(r"[a-z0-9]+")
STOP = set("the a an of to in and or for is be by with any as on at which who whoever shall such "
           "that this under from it its not are was has have may other being".split())


def stem(t: str) -> str:
    """Tiny suffix stripper so 'snatched' ~ 'snatching' ~ 'snatch', 'murders' ~ 'murder'."""
    for suf in ("ations", "ation", "ings", "ing", "ied", "ies", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            t = t[: -len(suf)]
            break
    if len(t) > 4 and t[-1] == t[-2] and t[-1] not in "aeiou":  # 'robb' -> 'rob'
        t = t[:-1]
    return t


def tokens(text: str) -> list[str]:
    return [stem(t) for t in _TOK.findall(text.lower()) if t not in STOP]


@dataclass
class Hit:
    act: str
    section: str
    heading: str
    text: str
    score: float

    @property
    def label(self) -> str:
        return f"{self.act} {self.section}"

    def snippet(self, n: int = 900) -> str:
        head = f"[{self.label}{' - ' + self.heading if self.heading else ''}] "
        return head + (self.text if len(self.text) <= n else self.text[:n] + " ...")


class SectionIndex:
    def __init__(self, k1: float = 1.4, b: float = 0.75):
        self.docs: list[dict] = []
        if config.SECTIONS_FILE.exists():
            self.docs = [json.loads(l) for l in config.SECTIONS_FILE.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        self.toks = [tokens(f"{d['heading']} {d['heading']} {d['text']}") for d in self.docs]
        self.df = Counter(t for ts in self.toks for t in set(ts))
        self.avg = sum(map(len, self.toks)) / max(len(self.toks), 1)
        self.k1, self.b = k1, b
        self.emb: np.ndarray | None = None
        self.emb_model: str | None = None
        if config.INDEX_FILE.exists():
            z = np.load(config.INDEX_FILE, allow_pickle=True)
            if len(z["emb"]) == len(self.docs):
                self.emb, self.emb_model = z["emb"], str(z["model"])

    def __len__(self):
        return len(self.docs)

    # ------------------------------------------------------------- lexical
    def bm25(self, query: str) -> np.ndarray:
        q = tokens(query)
        n = len(self.docs)
        scores = np.zeros(n)
        for i, ts in enumerate(self.toks):
            tf = Counter(ts)
            dl = len(ts)
            for t in q:
                if t in tf:
                    idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    scores[i] += idf * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avg))
        return scores

    # --------------------------------------------------------------- dense
    def build_embeddings(self, api, model: str, batch: int = 32) -> None:
        vecs = []
        for i in range(0, len(self.docs), batch):
            chunk = [f"{d['act']} Section {d['section']} {d['heading']}: {d['text'][:1500]}"
                     for d in self.docs[i:i + batch]]
            vecs.extend(api.embed(model, chunk))
            print(f"  embedded {min(i + batch, len(self.docs))}/{len(self.docs)}", end="\r")
        emb = np.asarray(vecs, dtype=np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
        np.savez(config.INDEX_FILE, emb=emb, model=model)
        self.emb, self.emb_model = emb, model
        print()

    # -------------------------------------------------------------- search
    def search(self, query: str, k: int = 5, api=None, model: str | None = None,
               rerank: bool = False) -> list[Hit]:
        if not self.docs:
            return []
        lex = self.bm25(query)
        # exact section references in the query get a strong boost
        for c in legal.extract_citations(query):
            targets = []
            if c.act in legal.OLD_TO_NEW:
                targets = [(m.new_code, legal.split_ref(m.new_section)[0])
                           for m in legal.convert(c.act, c.section) if not m.omitted]
            elif c.act:
                targets = [(c.act, c.section)]
            for i, d in enumerate(self.docs):
                if (d["act"], d["section"]) in targets:
                    lex[i] += 50
        # sections the verified mapping table links to this question's topic
        for act, sec in legal.topic_targets(query):
            for i, d in enumerate(self.docs):
                if (d["act"], d["section"]) == (act, sec):
                    lex[i] += 30
        fused = self._norm(lex)
        if self.emb is not None and api is not None and model:
            try:
                qv = np.asarray(api.embed(self.emb_model or model, [query])[0], dtype=np.float32)
                dense = self.emb @ (qv / (np.linalg.norm(qv) + 1e-9))
                fused = 0.55 * fused + 0.45 * self._norm(dense)
            except Exception:  # noqa: BLE001 - dense is best-effort
                pass
        order = np.argsort(-fused)[: max(k * 4, 20) if rerank else k]
        hits = [Hit(self.docs[i]["act"], self.docs[i]["section"], self.docs[i]["heading"],
                    self.docs[i]["text"], float(fused[i])) for i in order]
        if rerank and api is not None and model:
            try:
                res = api.rerank(model, query, [h.snippet(1200) for h in hits], top_n=k)
                hits = [hits[r["index"]] for r in res][:k] or hits[:k]
            except Exception:  # noqa: BLE001
                hits = hits[:k]
        return hits[:k]

    @staticmethod
    def _norm(x: np.ndarray) -> np.ndarray:
        lo, hi = float(x.min()), float(x.max())
        return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
