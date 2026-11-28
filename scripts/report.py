"""Render results/summary.json (+ raw answers) into a self-contained results/report.html
and results/summary.md (paste-ready table for the README)."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nyaya import config, legal  # noqa: E402

ORDER = ["base", "base_rag", "aligned", "aligned_rag"]
NAMES = {"base": "Base model", "base_rag": "Base + RAG", "aligned": "Nugen aligned",
         "aligned_rag": "Aligned + RAG"}
CAT_NAMES = {"mapping": "Old→new mapping", "reverse": "Section meaning", "omitted": "Omitted offences",
             "new": "New offences", "scenario": "Fact scenarios", "trap": "IPC-number traps"}


def pct(x):
    return "—" if x is None else f"{x * 100:.0f}%"


def bars_overall(S, cfgs):
    w, rowh, left = 640, 38, 130
    h = rowh * len(cfgs) + 24
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Accuracy by configuration">']
    for t in (0, .25, .5, .75, 1):
        x = left + t * (w - left - 60)
        out.append(f'<line x1="{x}" y1="0" x2="{x}" y2="{h-20}" class="grid"/>'
                   f'<text x="{x}" y="{h-4}" class="tick" text-anchor="middle">{int(t*100)}%</text>')
    for i, c in enumerate(cfgs):
        a = S[c]["accuracy"]; y = i * rowh + 6
        bw = max(a * (w - left - 60), 2)
        cls = "bar hi" if c.startswith("aligned") else "bar"
        out.append(f'<text x="{left-10}" y="{y+17}" class="lbl" text-anchor="end">{NAMES[c]}</text>'
                   f'<rect x="{left}" y="{y}" width="{bw}" height="24" rx="4" class="{cls}" '
                   f'data-tip="{NAMES[c]}: {pct(a)} correct of {S[c]["n"]}"/>'
                   f'<text x="{left+bw+8}" y="{y+17}" class="val">{pct(a)}</text>')
    return "".join(out) + "</svg>"


def bars_category(S, cfgs):
    cats = [k for k in CAT_NAMES if any(k in S[c]["by_category"] for c in cfgs)]
    w, left, gh, bh = 640, 130, 22 + 14 * len(cfgs), 12
    h = gh * len(cats) + 24
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Accuracy by question type">']
    for t in (0, .5, 1):
        x = left + t * (w - left - 50)
        out.append(f'<line x1="{x}" y1="0" x2="{x}" y2="{h-20}" class="grid"/>'
                   f'<text x="{x}" y="{h-4}" class="tick" text-anchor="middle">{int(t*100)}%</text>')
    for i, k in enumerate(cats):
        y0 = i * gh + 4
        out.append(f'<text x="{left-10}" y="{y0 + gh/2}" class="lbl" text-anchor="end">{CAT_NAMES[k]}</text>')
        for j, c in enumerate(cfgs):
            a = S[c]["by_category"].get(k)
            if a is None:
                continue
            bw = max(a * (w - left - 50), 2)
            out.append(f'<rect x="{left}" y="{y0 + j*14}" width="{bw}" height="{bh}" rx="3" '
                       f'class="s{ORDER.index(c)+1}" data-tip="{CAT_NAMES[k]} · {NAMES[c]}: {pct(a)}"/>')
    return "".join(out) + "</svg>"


def selective(S, cfgs):
    rows = [(c, S[c]["confidence"]) for c in cfgs if S[c].get("confidence")]
    if not rows:
        return "<p class=muted>No confidence scores (only aligned models return them).</p>"
    body = "".join(
        f"<tr><td>{NAMES[c]}</td>" + "".join(f"<td>{pct(v)}</td>" for v in cf["selective_accuracy"].values()) +
        f"<td>{cf['auroc'] if cf['auroc'] is not None else '—'}</td>"
        f"<td>{cf['mean_conf_correct']} / {cf['mean_conf_wrong']}</td></tr>" for c, cf in rows)
    heads = "".join(f"<th>Top {k}</th>" for k in rows[0][1]["selective_accuracy"])
    return (f"<table><tr><th>Config</th>{heads}<th>AUROC</th><th>Mean conf. right / wrong</th></tr>{body}</table>"
            "<p class=muted>Selective accuracy: accuracy when the assistant only answers its most confident "
            "N% of questions and defers the rest. AUROC 0.5 = confidence is noise, 1.0 = perfectly separates right from wrong.</p>")


def failures(cfg, limit=12):
    p = config.RESULTS / f"raw_{cfg}.jsonl"
    if not p.exists():
        return ""
    S = json.loads((config.RESULTS / "summary.json").read_text(encoding="utf-8"))
    model = S.get(cfg, {}).get("model")
    gold = {x["id"]: x for x in map(json.loads, config.GOLDEN_FILE.read_text(encoding="utf-8").splitlines()) if x}
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8", errors="replace").splitlines()]
    rows = [r for r in rows if r.get("model") == model and "error" not in r and r["id"] in gold]
    for r in rows:  # re-score with the current scorer
        sc = legal.score(gold[r["id"]], r["answer"])
        r.update(correct=sc.correct, stale=sc.stale, reason=sc.reason)
    bad = list({r["id"]: r for r in rows if not r["correct"]}.values())[:limit]
    return "".join(f"<details><summary>{html.escape(r['question'])}</summary><p><b>Answer:</b> "
                   f"{html.escape(r['answer'][:700])}</p><p class=muted>{html.escape(r['reason'])}"
                   f"{' · stale IPC number' if r['stale'] else ''}</p></details>" for r in bad)


def main():
    S = json.loads((config.RESULTS / "summary.json").read_text(encoding="utf-8", errors="replace"))
    cfgs = [c for c in ORDER if c in S]
    nugen = {p.stem: json.loads(p.read_text(encoding="utf-8", errors="replace")) for p in config.RESULTS.glob("nugen_eval_*.json")}

    table = "".join(
        f"<tr><td>{NAMES[c]}</td><td class=num>{pct(S[c]['accuracy'])}</td><td class=num>{pct(S[c]['stale_rate'])}</td>"
        f"<td class=num>{pct(S[c]['hallucination_rate'])}</td><td class=num>{S[c]['latency_p50']}s</td>"
        f"<td class=num>{S[c]['avg_tokens']}</td></tr>" for c in cfgs)
    legend = "".join(f'<span><i class="sw s{ORDER.index(c)+1}"></i>{NAMES[c]}</span>' for c in cfgs)
    nugen_html = "".join(f"<h3>{k}</h3><pre>{html.escape(json.dumps(v, indent=1)[:3000])}</pre>" for k, v in nugen.items())
    worst = "aligned_rag" if "aligned_rag" in S else cfgs[-1]

    doc = f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Nyaya Lens: evaluation report</title>
<style>
:root{{--bg:#fff;--fg:#191919;--mut:#666;--grid:#e6e6e6;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--card:#f7f7f5}}
@media (prefers-color-scheme:dark){{:root{{--bg:#191919;--fg:#efefef;--mut:#9c9c9c;--grid:#333;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--card:#222}}}}
body{{font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--bg);color:var(--fg);max-width:860px;margin:auto;padding:28px 20px}}
h1{{font-size:26px;margin:0}} h2{{font-size:18px;margin-top:36px}} .muted{{color:var(--mut);font-size:13px}}
svg{{width:100%;height:auto;overflow:visible}} .grid{{stroke:var(--grid)}} .tick{{fill:var(--mut);font-size:11px}}
.lbl{{fill:var(--fg);font-size:13px}} .val{{fill:var(--fg);font-size:13px;font-weight:600}}
.bar{{fill:var(--s1)}} .bar.hi{{fill:var(--s1)}} .s1{{fill:var(--s1)}} .s2{{fill:var(--s2)}} .s3{{fill:var(--s3)}} .s4{{fill:var(--s4)}}
rect[data-tip]:hover{{opacity:.8}} .legend{{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--mut)}}
.sw{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}} .sw.s1{{background:var(--s1)}}.sw.s2{{background:var(--s2)}}.sw.s3{{background:var(--s3)}}.sw.s4{{background:var(--s4)}}
table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{padding:7px 8px;border-bottom:1px solid var(--grid);text-align:left}} .num{{text-align:right;font-variant-numeric:tabular-nums}}
.card{{background:var(--card);border-radius:10px;padding:16px 18px}} details{{margin:6px 0}} summary{{cursor:pointer}}
pre{{background:var(--card);padding:12px;border-radius:8px;overflow:auto;font-size:12px}}
#tip{{position:fixed;pointer-events:none;background:var(--fg);color:var(--bg);padding:4px 8px;border-radius:6px;font-size:12px;display:none}}
</style></head><body>
<h1>Nyaya Lens: does domain alignment fix legal citations?</h1>
<p class=muted>{S[cfgs[0]]['n']} hand-verified questions on India's new criminal laws (BNS / BNSS / BSA). Scoring is deterministic: an answer is correct only if it cites the right new section number.</p>
<h2>Overall accuracy</h2><div class=card>{bars_overall(S, cfgs)}</div>
<h2>Where each setup fails</h2><div class=legend>{legend}</div><div class=card>{bars_category(S, cfgs)}</div>
<h2>All metrics</h2><table><tr><th>Config</th><th class=num>Accuracy</th><th class=num>Stale IPC citations</th><th class=num>Non-existent sections</th><th class=num>p50 latency</th><th class=num>Avg tokens</th></tr>{table}</table>
<p class=muted>Stale = answered with the old IPC/CrPC number instead of the new one. Non-existent = cited a section number that is not in the act.</p>
<h2>Can the model tell when it's wrong?</h2>{selective(S, cfgs)}
<h2>Nugen's own evaluation (eval-compare)</h2>{nugen_html or '<p class=muted>Run scripts/nugen.py evaluate.</p>'}
<h2>Sample failures: {NAMES[worst]}</h2>{failures(worst)}
<div id=tip></div>
<script>const t=document.getElementById('tip');document.querySelectorAll('[data-tip]').forEach(e=>{{e.addEventListener('mousemove',v=>{{t.textContent=e.dataset.tip;t.style.display='block';t.style.left=v.clientX+12+'px';t.style.top=v.clientY+12+'px'}});e.addEventListener('mouseleave',()=>t.style.display='none')}})</script>
</body></html>"""
    (config.RESULTS / "report.html").write_text(doc, encoding="utf-8")

    md = ["| Setup | Accuracy | Stale IPC citations | Non-existent sections | p50 latency |", "|---|---|---|---|---|"]
    md += [f"| {NAMES[c]} | **{pct(S[c]['accuracy'])}** | {pct(S[c]['stale_rate'])} | {pct(S[c]['hallucination_rate'])} | {S[c]['latency_p50']}s |" for c in cfgs]
    (config.RESULTS / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Wrote results/report.html and results/summary.md")


if __name__ == "__main__":
    main()
