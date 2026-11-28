"""Nugen pipeline CLI. Every step is resumable: ids are stored in state.json.

  python scripts/nugen.py smoke                        # check key, list base models, test inference
  python scripts/nugen.py upload                       # upload data/corpus/*.txt, wait for READY
  python scripts/nugen.py benchmark                    # auto-generated benchmark + upload golden set
  python scripts/nugen.py align --label qwen-0.5b --base-model Qwen/Qwen2.5-0.5B-Instruct
  python scripts/nugen.py deploy --label qwen-0.5b     # deploy aligned model, wait until live
  python scripts/nugen.py evaluate --label qwen-0.5b   # Nugen eval-compare: aligned vs base
  python scripts/nugen.py status                       # show everything in state.json + live status
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nyaya import config  # noqa: E402
from nyaya.client import Nugen, NugenError, answer_text  # noqa: E402


def _items(obj, *keys):
    if isinstance(obj, list):
        return obj
    for k in keys:
        if isinstance(obj, dict) and isinstance(obj.get(k), list):
            return obj[k]
    return []


# ------------------------------------------------------------------- steps
def smoke(api: Nugen, args):
    base = api.base_models()
    models = _items(base, "base_models", "models", "data")
    print(f"Base models available to align ({len(models)}):")
    for m in models[:40]:
        if isinstance(m, dict):
            print(f"  - {m.get('model_id') or m.get('id'):40} {m.get('parameters') or '':>8}  "
                  f"align={'yes' if m.get('alignment_ready') else 'no ':3}  "
                  f"inference={'yes' if m.get('inference_ready') else 'no'}")
        else:
            print("  -", m)
    test_id = args.model or config.BASE_INFERENCE_MODEL or config.BASE_MODEL
    print(f"\nTest inference on {test_id} ...")
    try:
        r = api.chat(test_id, [{"role": "user", "content": "Which BNS section punishes murder?"}], max_tokens=80)
        print("  ->", answer_text(r)[:300].replace("\n", " "))
        print("  confidence_score:", r.get("confidence_score"))
        config.save_state(base_inference_model=test_id)
    except NugenError as e:
        print(f"  inference failed ({e.status}). Pick a model id from the list above and rerun:\n"
              f"  python scripts/nugen.py smoke --model <id>")


def upload(api: Nugen, args):
    state = config.load_state()
    docs: dict = state.get("documents", {})
    todo = [p for p in sorted(config.CORPUS.glob("*.txt")) if p.name not in docs]
    if not todo:
        print("All corpus files already uploaded.")
    for i in range(0, len(todo), 8):
        batch = todo[i:i + 8]
        print(f"Uploading {[p.name for p in batch]}")
        res = api.upload_documents(batch, categories=["indian-criminal-law"])
        for p, did in zip(batch, res.get("document_ids", [])):
            docs[p.name] = did
        config.save_state(documents=docs)
    for name, did in docs.items():
        api.wait(lambda d=did: api.document_status(d), f"doc {name}", every=10)
    print(f"{len(docs)} documents READY.")


def benchmark(api: Nugen, args):
    state = config.load_state()
    docs = state.get("documents") or sys.exit("Run upload first.")
    names = sorted(docs)
    mapping = [docs[n] for n in names if n.startswith("old_to_new")]
    spread = [docs[n] for n in names[:: max(1, len(names) // 12)] if not n.startswith("old_to_new")][:12]
    attempts = [(list(docs.values()), args.n_samples, "all documents"),
                (mapping + spread, min(args.n_samples, 50), "mapping doc + 12 spread-out parts"),
                (mapping + spread[:4], 30, "mapping doc + 4 parts"),
                (mapping, 20, "mapping doc only")]
    if not state.get("auto_benchmark_id"):
        for ids, n, label in attempts:
            try:
                res = api.create_benchmark(ids, "nyaya-auto", n_samples=n)
                config.save_state(auto_benchmark_id=res["benchmark_id"])
                print(f"auto benchmark ({label}, n={n}): {res['benchmark_id']}")
                break
            except NugenError as e:
                print(f"  auto benchmark with {label} failed ({e.status}); trying a smaller set...")
        else:
            print("  Nugen could not auto-generate a benchmark right now. Skipping it - "
                  "your hand-checked benchmark is used instead.")
    state = config.load_state()
    if state.get("auto_benchmark_id"):
        try:
            api.wait(lambda: api.benchmark(state["auto_benchmark_id"]), "auto benchmark", every=15)
            data = api.benchmark_data(state["auto_benchmark_id"])
            out = config.RESULTS / "auto_benchmark.json"
            out.write_text(json.dumps(data, indent=1), encoding="utf-8")
            print(f"Saved generated benchmark ({len(data.get('samples', []))} samples) to {out.relative_to(config.ROOT)}")
        except (RuntimeError, NugenError) as e:
            print(f"  auto benchmark did not finish ({e}); ignoring it.")
            config.save_state(auto_benchmark_id=None)
    if not state.get("golden_benchmark_id"):
        anchor = docs.get("old_to_new_mapping.txt") or next(iter(docs.values()))
        res = api.upload_benchmark(config.DATA / "golden_nugen.json", anchor, "nyaya-golden",
                                   "Hand-verified IPC/CrPC/IEA -> BNS/BNSS/BSA questions")
        config.save_state(golden_benchmark_id=res["benchmark_id"])
        print("golden benchmark:", res["benchmark_id"], f"({res.get('n_samples')} samples)")
    print("Benchmarks ready.")


def _merged_docs(api: Nugen) -> list[str]:
    """Nugen's create endpoints return 500 for many document ids, so fall back to one
    merged document per act (+ the mapping doc). Uploaded once, cached in state.json."""
    state = config.load_state()
    if state.get("merged_documents"):
        return list(state["merged_documents"].values())
    out_dir = config.DATA / "merged"
    out_dir.mkdir(exist_ok=True)
    paths = []
    for act in ("bns", "bnss", "bsa"):
        parts = sorted(config.CORPUS.glob(f"{act}_part*.txt"))
        p = out_dir / f"{act}_full.txt"
        p.write_text("\n\n".join(x.read_text(encoding="utf-8", errors="replace") for x in parts))
        paths.append(p)
    paths.append(config.CORPUS / "old_to_new_mapping.txt")
    print(f"Uploading {len(paths)} merged documents...")
    res = api.upload_documents(paths, categories=["indian-criminal-law"])
    merged = {p.name: d for p, d in zip(paths, res.get("document_ids", []))}
    for name, did in merged.items():
        api.wait(lambda d=did: api.document_status(d), f"doc {name}", every=10)
    config.save_state(merged_documents=merged)
    return list(merged.values())


def _combined_doc(api: Nugen) -> list[str]:
    """Everything (BNS + BNSS + BSA + mapping) in ONE document: Nugen currently only
    accepts single-document alignment requests."""
    state = config.load_state()
    if state.get("combined_document"):
        return [state["combined_document"]]
    p = config.DATA / "merged" / "nyaya_full_corpus.txt"
    p.parent.mkdir(exist_ok=True)
    parts = [config.CORPUS / "old_to_new_mapping.txt"] + sorted(config.CORPUS.glob("b*_part*.txt"))
    p.write_text("\n\n".join(x.read_text(encoding="utf-8", errors="replace") for x in parts))
    print(f"Uploading combined corpus ({len(p.read_text(encoding="utf-8", errors="replace").split())} words)...")
    did = api.upload_documents([p], categories=["indian-criminal-law"])["document_ids"][0]
    api.wait(lambda: api.document_status(did), "doc nyaya_full_corpus.txt", every=10)
    config.save_state(combined_document=did)
    return [did]


def _train_doc(api: Nugen, name: str) -> list[str]:
    """Upload a Q&A training JSONL (built by scripts/build_train.py) once; cache its id."""
    state = config.load_state()
    cache = state.get("train_documents", {})
    if name in cache:
        return [cache[name]]
    p = config.DATA / name
    if not p.exists():
        sys.exit("Run: python scripts/build_train.py")
    print(f"Uploading training dataset {name} ...")
    res = api.post("/knowledge/create", retries=1,
                   files=[("files", (p.name, p.read_bytes(), "application/jsonl"))],
                   data=[("names", p.stem), ("categories", "indian-criminal-law")])
    did = res["document_ids"][0]
    api.wait(lambda: api.document_status(did), f"doc {name}", every=10)
    cache[name] = did
    config.save_state(train_documents=cache)
    return [did]


def align(api: Nugen, args):
    state = config.load_state()
    docs = state.get("documents") or sys.exit("Run upload first.")
    runs = state.get("alignments", {})
    if args.label in runs:
        print(f"Alignment '{args.label}' exists: {runs[args.label]['alignment_id']} (use status/deploy)")
        return
    bench = state.get("auto_benchmark_id") or state.get("golden_benchmark_id")
    mapping = [docs["old_to_new_mapping.txt"]] if "old_to_new_mapping.txt" in docs else []
    attempts = [(lambda: _combined_doc(api), bench, "1 combined document (all 3 acts + mapping) + benchmark"),
                (lambda: _combined_doc(api), None, "1 combined document, no benchmark")]
    if args.train:
        attempts = [(lambda: _train_doc(api, "train_full.jsonl"), bench, "Q&A dataset (all sections + mapping) + benchmark"),
                    (lambda: _train_doc(api, "train_small.jsonl"), bench, "Q&A dataset (mapping only) + benchmark")]
    if args.mapping_only:
        attempts = [(lambda: mapping, bench, "mapping document only + benchmark")]
    res = None
    for get_ids, b, label in attempts:
        ids = get_ids()
        if not ids:
            continue
        try:
            res = api.create_alignment(
                name=f"nyaya-lens-{args.label}", base_model_id=args.base_model, document_ids=ids,
                benchmark_id=b, description="Domain alignment on BNS/BNSS/BSA bare acts + old-to-new section mapping")
            print(f"Alignment accepted with {label}.")
            break
        except NugenError as e:
            print(f"  alignment with {label} failed ({e.status}: {str(e.body)[:150]}); trying next option...")
    if not res:
        sys.exit("Nugen rejected every alignment request. Send results/api_log.jsonl to support / to me.")
    runs[args.label] = {"alignment_id": res["alignment_id"], "base_model": args.base_model,
                        "created": time.strftime("%Y-%m-%d %H:%M"), "setup": label}
    config.save_state(alignments=runs, active=args.label)
    print(f"Started alignment {res['alignment_id']} on {args.base_model}")
    if not args.no_wait:
        api.wait(lambda: api.alignment_status(res["alignment_id"]), f"align {args.label}", every=60)
        deploy(api, args)


def _find_model_id(api: Nugen, alignment_id: str) -> str | None:
    proj = api.alignment(alignment_id)
    if proj.get("model_id"):
        return proj["model_id"]
    for m in _items(api.aligned_models(limit=100), "domain_aligned_models"):
        if m.get("alignment_id") == alignment_id:
            return m.get("model_id")
    return None


def deploy(api: Nugen, args):
    state = config.load_state()
    run = state["alignments"][args.label]
    mid = run.get("model_id") or _find_model_id(api, run["alignment_id"])
    if not mid:
        sys.exit("No aligned model id yet - is the alignment READY? (python scripts/nugen.py status)")
    run["model_id"] = mid
    config.save_state(alignments=state["alignments"])
    try:
        api.deploy(mid)
        print(f"Deploying {mid} (usually 5-15 min)...")
    except NugenError as e:
        if e.status != 400:
            raise
        print(f"Deploy returned 400 (often 'already deployed'): {e.body}")
    api.wait(lambda: api.deployment_status(mid), f"deploy {args.label}", every=30,
             ok={"DEPLOYED", "READY", "RUNNING", "ACTIVE"})
    print(f"Live: {mid}. Put this in .env as NUGEN_ALIGNED_MODEL={mid} (or the app reads state.json).")


def evaluate(api: Nugen, args):
    state = config.load_state()
    run = state["alignments"][args.label]
    base_id = args.baseline or state.get("base_inference_model") or run["base_model"]
    evals = run.setdefault("evaluations", {})
    for bname in ("golden_benchmark_id", "auto_benchmark_id"):
        bid = state.get(bname)
        if not bid or bname in evals:
            continue
        res = api.create_evaluation(run["model_id"], bid, baseline_model_id=base_id)
        evals[bname] = res["evaluation_id"]
        config.save_state(alignments=state["alignments"])
        print(f"Evaluation {res['evaluation_id']} on {bname} (vs {base_id})")
    out = {}
    for bname, eid in evals.items():
        api.wait(lambda e=eid: api.evaluation_status(e), f"eval {bname}", every=30,
                 ok={"READY", "COMPLETED", "EVALUATED", "SUCCEEDED"})
        out[bname] = api.evaluation_results(eid)
        print(bname, json.dumps(out[bname].get("comparison") or out[bname].get("metrics"), indent=1))
    path = config.RESULTS / f"nugen_eval_{args.label}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("Saved", path.relative_to(config.ROOT))


def status(api: Nugen, args):
    state = config.load_state()
    print(json.dumps({k: v for k, v in state.items() if k != "documents"}, indent=1))
    print(f"documents: {len(state.get('documents', {}))}")
    for label, run in state.get("alignments", {}).items():
        try:
            st = api.alignment_status(run["alignment_id"])
            print(f"[{label}] alignment {Nugen.status_of(st)} queue={st.get('queue_position')} "
                  f"eval={st.get('evaluation_status')}")
            proj = api.alignment(run["alignment_id"])
            if proj.get("performance_metrics"):
                print(f"  metrics: {proj['performance_metrics']}")
            if proj.get("model_id"):
                print(f"  model_id: {proj['model_id']} adapter_ready={proj.get('is_adapter_available')}")
        except NugenError as e:
            print(f"[{label}] {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke"); s.add_argument("--model")
    sub.add_parser("upload")
    b = sub.add_parser("benchmark"); b.add_argument("--n-samples", type=int, default=100)
    a = sub.add_parser("align")
    a.add_argument("--label", required=True)
    a.add_argument("--base-model", default=config.BASE_MODEL)
    a.add_argument("--no-wait", action="store_true")
    a.add_argument("--mapping-only", action="store_true")
    a.add_argument("--train", action="store_true", help="align on Q&A JSONL from scripts/build_train.py")
    d = sub.add_parser("deploy"); d.add_argument("--label", required=True)
    e = sub.add_parser("evaluate"); e.add_argument("--label", required=True); e.add_argument("--baseline")
    sub.add_parser("status")
    args = ap.parse_args()
    api = Nugen()
    {"smoke": smoke, "upload": upload, "benchmark": benchmark, "align": align,
     "deploy": deploy, "evaluate": evaluate, "status": status}[args.cmd](api, args)


if __name__ == "__main__":
    main()
