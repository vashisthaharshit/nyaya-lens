"""Nyaya Lens web app.   Run:  uvicorn app.server:app --reload --port 8000
Set NUGEN_MOCK=1 to try the UI without an API key."""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nyaya import assistant, config, legal  # noqa: E402

STATIC = Path(__file__).parent / "static"
MOCK = bool(os.getenv("NUGEN_MOCK"))
pool = ThreadPoolExecutor(4)


def api():
    if MOCK:
        from nyaya.mock import MockNugen
        return MockNugen()
    from nyaya.client import Nugen
    return Nugen()


def models() -> dict:
    if MOCK:
        return {"base": "mock-base", "aligned": "mock-aligned"}
    st = config.load_state()
    run = st.get("alignments", {}).get(st.get("active", ""), {})
    return {"base": os.getenv("NUGEN_BASE_INFERENCE_MODEL") or st.get("base_inference_model") or config.BASE_MODEL,
            "aligned": os.getenv("NUGEN_ALIGNED_MODEL") or run.get("model_id")}


async def index(_):
    return FileResponse(STATIC / "index.html")


async def info(_):
    summ = config.RESULTS / "summary.json"
    return JSONResponse({"models": models(), "mock": MOCK, "sections": len(legal.section_index()),
                         "summary": json.loads(summ.read_text(encoding="utf-8", errors="replace")) if summ.exists() else None})


async def ask(request: Request):
    body = await request.json()
    q = (body.get("question") or "").strip()[:1500]
    if not q:
        return JSONResponse({"error": "empty question"}, status_code=400)
    m, client = models(), api()
    grounded = body.get("grounded", True)
    jobs = {"base": pool.submit(assistant.ask, client, m["base"], q, False)}
    if m["aligned"]:
        jobs["aligned"] = pool.submit(assistant.ask, client, m["aligned"], q, grounded)
    out = {}
    for k, f in jobs.items():
        try:
            out[k] = f.result(timeout=120)
        except Exception as e:  # noqa: BLE001
            out[k] = {"error": str(e)[:400]}
    out["mapping"] = assistant.converter_facts(q)
    return JSONResponse(out)


async def convert(request: Request):
    code, sec = request.query_params.get("code", "IPC"), request.query_params.get("section", "")
    rows = legal.convert(code, sec)
    res = []
    for r in rows:
        rec = legal.section_index().get((r.new_code, legal.split_ref(r.new_section)[0]))
        res.append({**r.__dict__, "omitted": r.omitted, "text": (rec or {}).get("text", "")[:1200]})
    return JSONResponse({"results": res})


async def section(request: Request):
    act, sec = request.query_params.get("act", "BNS"), request.query_params.get("section", "").upper()
    rec = legal.section_index().get((act, legal.split_ref(sec)[0]))
    return JSONResponse(rec or {"error": "not found"}, status_code=200 if rec else 404)


async def report(_):
    p = config.RESULTS / "report.html"
    return FileResponse(p) if p.exists() else JSONResponse({"error": "run scripts/report.py"}, status_code=404)


app = Starlette(routes=[
    Route("/", index), Route("/api/info", info), Route("/api/ask", ask, methods=["POST"]),
    Route("/api/convert", convert), Route("/api/section", section), Route("/report", report),
    Mount("/static", StaticFiles(directory=STATIC), name="static"),
])
