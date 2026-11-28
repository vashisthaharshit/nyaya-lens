# Nyaya Lens

**A domain-aligned assistant for India's new criminal laws, and a benchmark showing why it needs to exist.**

On 1 July 2024 India replaced its three core criminal laws:

| Old | New | Sections |
|---|---|---|
| Indian Penal Code, 1860 (IPC) | Bharatiya Nyaya Sanhita, 2023 (BNS) | 358 |
| Code of Criminal Procedure, 1973 (CrPC) | Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS) | 531 |
| Indian Evidence Act, 1872 | Bharatiya Sakshya Adhiniyam, 2023 (BSA) | 170 |

Every section number changed. Murder is no longer **302**, it's **BNS 103**. Cheating is no longer **420**, it's **BNS 318(4)**. General-purpose LLMs learned the old numbers from 160 years of text, and they keep citing them. In a legal setting, a wrong section number is a wrong answer.

Nyaya Lens uses the **Nugen API** to align an open model on the official bare acts. One aligned model id serves chat, embeddings and reranking. The project then measures, deterministically, whether alignment actually fixes the citations.

| Murder | Snatching | Omitted offence |
|---|---|---|
| ![murder](docs/murder.png) | ![snatching](docs/snatching.png) | ![377](docs/ipc377.png) |


## What's inside

```
nyaya/            core library
  client.py       Nugen v3 API client (knowledge, benchmarks, alignment, deploy, evals, inference)
  legal.py        citation extraction, old→new mapping, citation verification, scoring
  retrieval.py    hybrid retrieval: BM25 + Nugen embeddings + Nugen reranker
  assistant.py    answering (plain or grounded) + per-citation verification
  mock.py         offline mock API, so the app and evals run with no key
scripts/
  00_download_acts.py   official PDFs from India Code
  01_prepare_data.py    PDF → 1,057 sections (sections.jsonl) + plain-text alignment corpus
  build_golden.py       hand-verified benchmark (112 questions, 6 categories)
  build_train.py        1,666-pair Q&A alignment dataset from the parsed acts
  nugen.py              upload → benchmark → align → deploy → Nugen eval (resumable)
  evaluate.py           4-way head-to-head on the golden set
  report.py             results/report.html + results/summary.md
app/              web app: base vs aligned side by side, live citation checking
data/mappings.csv curated IPC/CrPC/IEA → BNS/BNSS/BSA correspondence table
```

## Design decisions

- **Deterministic scoring, not LLM-as-judge.** An answer is correct only if it cites the right new section number. Citations are parsed with regexes and checked against the parsed acts. That makes the results reproducible and auditable.
- **Three failure modes are measured separately.** Wrong answers, *stale* answers (the old IPC number cited as if it were current), and *hallucinated* sections (numbers that don't exist in the act).
- **Four configs isolate what alignment adds.** Base / base + RAG / aligned / aligned + RAG. This separates "the model knows the domain" from "the model was handed the right page".
- **Confidence is evaluated, not just shown.** Nugen returns a `confidence_score` on aligned models. The report measures whether it separates right from wrong answers (AUROC) and what accuracy looks like if the assistant only answers its most confident questions. This is the reliability story.
- **Question categories target known weaknesses:** old→new mapping, reverse lookup, omitted offences (IPC 377, 497, 309), new offences with no IPC equivalent (snatching, organised crime, mob lynching), plain-language fact scenarios, and "IPC-number traps" ("Is BNS 302 murder?" — no, it's about wounding religious feelings).

## Results

112 hand-verified questions, base model `meta-llama/Llama-3.2-3B-Instruct`, aligned model trained by Nugen on a 1,666-pair Q&A dataset built from the three acts.

| Setup | Accuracy | Cites repealed IPC/CrPC numbers | Cites sections that don't exist |
|---|---|---|---|
| Base Llama 3.2 3B | **1.8%** | 32% | 22% |
| Nugen aligned | **3.6%** | 44% | 26% |
| Base + Nyaya Lens retrieval | **97.3%** | 0% | 0% |
| Aligned + Nyaya Lens retrieval | **97.3%** | 0% | 1% |

**Confidence (aligned + retrieval only; the base model returns no confidence score):**

| Answer only the most confident... | 100% | 80% | 60% | 40% |
|---|---|---|---|---|
| Accuracy | 97% | 99% | 98% | 98% |

Full report with per-category charts: `results/report.html`.

### What I found

1. **Base models don't know the new laws.** Asked about the BNS, Llama 3.2 3B described the "British National Sentencing Guidelines". On the benchmark it cites repealed IPC numbers in a third of answers and invents section numbers in a fifth.
2. **Alignment changes the style, not the facts.** Even when trained on the exact question/answer pairs, the aligned model alone stayed at 3.6%. Nugen's own `eval-compare` on the same benchmark agrees: binary correctness 0.0 for both base and aligned. Alignment runs finished in 1–4 minutes, consistent with a light adapter rather than knowledge injection.
3. **Retrieval and verification fix the facts.** Hybrid section search, a curated old→new mapping table and per-citation checks against the parsed acts take accuracy from 2% to 97%, with no stale citations.
4. **Alignment's real contribution is a usable confidence score.** Only aligned models return `confidence_score`. With retrieval, it separates right from wrong answers better than chance (AUROC 0.68; 0.71 on an earlier run), which supports "answer when confident, escalate otherwise".

### Honest caveats
- The topic matcher and converter use `data/mappings.csv`, which covers the same ~70 provisions as most benchmark questions. The 97% therefore measures the full system using a verified table correctly. It does not measure generalisation to provisions outside the table; "Section meaning" questions (86%) are the best proxy for that.
- 112 questions is small. Differences of 1–2 points between setups are noise.
- One bug I found in my own scorer mid-project (it required keywords for scenario questions) was fixed and every result was re-scored from cached answers.

### Nugen API notes (things I hit)
- `POST /benchmarks/create` and `POST /alignment-projects/create` returned **500** for any request with more than one `document_id`, and for a single ~200k-word document. Single-document requests succeeded, so alignment uses one Q&A JSONL dataset. The pipeline tries the larger setups first and falls back automatically.
- Several base models (Qwen 2.5 3B/7B, Phi) are `alignment_ready` but not `inference_ready`, so a before/after comparison needs Llama 3.2 3B or Qwen 2.5 0.5B/1.5B. A Qwen 2.5 7B alignment finished training but its deployment stayed `UNDEPLOYED` for over an hour.
- Chat completions can come back as a server-sent-event stream even with `stream: false`; the client handles both.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # add NUGEN_API_KEY

# 0. Try everything offline first (no key, no credits)
python scripts/build_golden.py
NUGEN_MOCK=1 python scripts/evaluate.py && python scripts/report.py
NUGEN_MOCK=1 uvicorn app.server:app --port 8000        # http://localhost:8000

# 1. Data
python scripts/00_download_acts.py
python scripts/01_prepare_data.py        # check it reports ~358 / 531 / 170 sections

# 2. Nugen pipeline (each step is resumable; ids live in state.json)
python scripts/nugen.py smoke --model meta-llama/Llama-3.2-3B-Instruct   # verify key, list alignable base models, test inference
python scripts/nugen.py upload
python scripts/nugen.py benchmark
python scripts/build_train.py
python scripts/nugen.py align --label llama-3b-qa --base-model meta-llama/Llama-3.2-3B-Instruct --train
python scripts/nugen.py evaluate --label llama-3b-qa
python scripts/nugen.py status

# 3. Head-to-head + report + app
rm -f results/raw_*.jsonl results/summary.json    # clear the mock-mode results first
python scripts/evaluate.py
python scripts/report.py
uvicorn app.server:app --port 8000
```

Optional: build dense embeddings with the aligned model so retrieval is fully hybrid:

```bash
python -c "from nyaya.retrieval import SectionIndex; from nyaya.client import Nugen; from nyaya import config; \
s=config.load_state(); SectionIndex().build_embeddings(Nugen(), s['alignments'][s['active']]['model_id'])"
```

## Ablation (recommended)

Align a second, larger base model from the `smoke` list on the same documents and benchmark, then compare:

```bash
python scripts/nugen.py align --label <bigger> --base-model <hf-id>
python scripts/evaluate.py --label <bigger> --configs aligned,aligned_rag
```

## Limitations

- `data/mappings.csv` covers the ~70 most-used provisions, not all 1,059. Verify any row against the official BPRD correspondence tables before relying on it.
- The mapping document is part of the alignment corpus, so the `mapping` category measures knowledge injection. The `scenario` and `trap` categories measure generalisation.
- Educational tool, not legal advice.
