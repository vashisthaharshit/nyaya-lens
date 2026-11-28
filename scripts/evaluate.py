"""Head-to-head evaluation on the golden set.

Configs (pick with --configs):
  base          base model, no context
  base_rag      base model + hybrid retrieval + section converter
  aligned       Nugen domain-aligned model, no context
  aligned_rag   aligned model + the same retrieval

Metrics: accuracy (deterministic, citation-based), stale-citation rate (answered with
the old IPC/CrPC number), hallucinated-section rate (cited sections that do not exist),
per-category accuracy, latency, tokens, and - for aligned models - how well Nugen's
confidence_score separates right from wrong answers.

Results are cached per item in results/raw_<config>.jsonl, so re-running resumes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nyaya import assistant, config, legal  # noqa: E402
from nyaya.client import Nugen  # noqa: E402


def model_ids(state: dict, label: str | None) -> dict:
    label = label or state.get("active")
    run = state.get("alignments", {}).get(label or "", {})
    if os.getenv("NUGEN_MOCK"):
        return {"base": "mock-base", "aligned": "mock-aligned"}
    return {"base": os.getenv("NUGEN_BASE_INFERENCE_MODEL") or state.get("base_inference_model") or config.BASE_MODEL,
            "aligned": os.getenv("NUGEN_ALIGNED_MODEL") or run.get("model_id")}


def run_config(api, name, model, items, workers):
    path = config.RESULTS / f"raw_{name}.jsonl"
    done = {}
    if path.exists():
        for l in path.read_text(encoding="utf-8", errors="replace").splitlines():
            r = json.loads(l)
            if r.get("model") == model and "error" not in r:
                done[r["id"]] = r
    by_id = {it["id"]: it for it in items}
    for rid, r in done.items():  # re-score cached answers so scoring fixes apply without new API calls
        if rid in by_id:
            s = legal.score(by_id[rid], r["answer"])
            r.update(correct=s.correct, stale=s.stale, hallucinated=s.hallucinated, cited=s.cited, reason=s.reason)
    todo = [it for it in items if it["id"] not in done]
    print(f"[{name}] {model}: {len(done)} cached, {len(todo)} to run")
    grounded = name.endswith("_rag")

    def one(it):
        try:
            out = assistant.ask(api, model, it["question"], grounded=grounded)
        except Exception as e:  # noqa: BLE001
            return {"id": it["id"], "model": model, "error": str(e)[:300]}
        s = legal.score(it, out["answer"])
        return {"id": it["id"], "category": it["category"], "model": model, "question": it["question"],
                "answer": out["answer"], "correct": s.correct, "stale": s.stale,
                "hallucinated": s.hallucinated, "cited": s.cited, "reason": s.reason,
                "confidence": out["confidence"], "latency_s": out["latency_s"],
                "tokens": (out["usage"] or {}).get("total_tokens"), "context": out["context"]}

    with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, it) for it in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            f.write(json.dumps(r) + "\n"); f.flush()
            if "error" not in r:
                done[r["id"]] = r
            mark = "E" if "error" in r else ("." if r["correct"] else "x")
            print(mark, end="" if n % 60 else "\n", flush=True)
    print()
    return [done[it["id"]] for it in items if it["id"] in done]


def summarize(rows: list[dict]) -> dict:
    n = len(rows) or 1
    cats = {}
    for r in rows:
        c = cats.setdefault(r["category"], [0, 0])
        c[0] += r["correct"]; c[1] += 1
    conf = [(r["confidence"], r["correct"]) for r in rows if r.get("confidence") is not None]
    calib = None
    if len(conf) >= 10:
        conf.sort(key=lambda x: -x[0])
        right = [c for c, ok in conf if ok]; wrong = [c for c, ok in conf if not ok]
        # selective accuracy: answer only the most confident X% of questions
        sel = {}
        for frac in (1.0, 0.8, 0.6, 0.4):
            top = conf[: max(1, int(len(conf) * frac))]
            sel[f"{int(frac * 100)}%"] = round(sum(ok for _, ok in top) / len(top), 3)
        # AUROC: P(conf of a right answer > conf of a wrong answer)
        auroc = None
        if right and wrong:
            wins = sum((a > b) + 0.5 * (a == b) for a in right for b in wrong)
            auroc = round(wins / (len(right) * len(wrong)), 3)
        calib = {"mean_conf_correct": round(sum(right) / len(right), 1) if right else None,
                 "mean_conf_wrong": round(sum(wrong) / len(wrong), 1) if wrong else None,
                 "auroc": auroc, "selective_accuracy": sel}
    lat = sorted(r["latency_s"] for r in rows)
    return {"n": len(rows), "accuracy": round(sum(r["correct"] for r in rows) / n, 3),
            "stale_rate": round(sum(r["stale"] for r in rows) / n, 3),
            "hallucination_rate": round(sum(1 for r in rows if r["hallucinated"]) / n, 3),
            "by_category": {k: round(v[0] / v[1], 3) for k, v in sorted(cats.items())},
            "latency_p50": lat[len(lat) // 2] if lat else None,
            "avg_tokens": round(sum(r["tokens"] or 0 for r in rows) / n),
            "confidence": calib}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="base,base_rag,aligned,aligned_rag")
    ap.add_argument("--label", help="alignment label from state.json (default: active)")
    ap.add_argument("--limit", type=int, default=0, help="only first N questions (quick test)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    items = [json.loads(l) for l in config.GOLDEN_FILE.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    if args.limit:
        items = items[: args.limit]
    ids = model_ids(config.load_state(), args.label)
    if os.getenv("NUGEN_MOCK"):
        from nyaya.mock import MockNugen
        api = MockNugen()
    else:
        api = Nugen()
    summary = {}
    for name in args.configs.split(","):
        model = ids["aligned" if name.startswith("aligned") else "base"]
        if not model:
            print(f"[{name}] skipped: no aligned model yet (run scripts/nugen.py align/deploy)")
            continue
        rows = run_config(api, name, model, items, args.workers)
        summary[name] = {"model": model, **summarize(rows)}
        s = summary[name]
        print(f"  accuracy {s['accuracy']:.1%} | stale {s['stale_rate']:.1%} | "
              f"hallucinated {s['hallucination_rate']:.1%} | p50 {s['latency_p50']}s")
    out = config.RESULTS / "summary.json"
    prev = json.loads(out.read_text(encoding="utf-8", errors="replace")) if out.exists() else {}
    prev.update(summary)
    out.write_text(json.dumps(prev, indent=1), encoding="utf-8")
    print(f"Saved {out.relative_to(config.ROOT)}. Next: python scripts/report.py")


if __name__ == "__main__":
    main()
