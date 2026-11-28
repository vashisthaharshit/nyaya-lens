"""Thin, defensive client for the Nugen v3 API (https://docs.nugen.in).

Every raw response is appended to results/api_log.jsonl so that if the live API
differs from the docs, you can see exactly what came back and adjust.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import requests

from . import config

TERMINAL_OK = {"READY", "DEPLOYED", "EVALUATED", "COMPLETED", "SUCCEEDED"}
TERMINAL_BAD = {"FAILED", "STOPPED", "ERROR", "CANCELLED"}


class NugenError(RuntimeError):
    def __init__(self, status: int, body: Any, url: str):
        super().__init__(f"Nugen API {status} on {url}: {body}")
        self.status, self.body, self.url = status, body, url


class Nugen:
    def __init__(self, api_key: str | None = None, base_url: str | None = None, timeout: int = 120):
        self.api_key = api_key or config.require_key()
        self.base = (base_url or config.BASE_URL).rstrip("/") + "/api/v3"
        self.timeout = timeout
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {self.api_key}"
        self.log_path = config.RESULTS / "api_log.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ core
    def _req(self, method: str, path: str, retries: int = 4, **kw) -> Any:
        url = self.base + path
        for attempt in range(retries):
            try:
                r = self.s.request(method, url, timeout=self.timeout, **kw)
            except requests.RequestException as e:  # network blip
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
                continue
            try:
                body = r.json()
            except ValueError:
                body = r.text
            self._log(method, path, r.status_code, body)
            if r.status_code in (429, 502, 503, 504) and attempt < retries - 1:
                time.sleep(int(r.headers.get("Retry-After", 2 ** (attempt + 1))))
                continue
            if r.status_code >= 400:
                raise NugenError(r.status_code, body, url)
            return body
        raise RuntimeError("unreachable")

    def _log(self, method: str, path: str, status: int, body: Any) -> None:
        raw = body if isinstance(body, str) else json.dumps(body, default=str)
        snippet = body if len(raw) < 4000 else raw[:3000] + " ...<truncated>"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "method": method, "path": path,
                                "status": status, "body": snippet}, default=str) + "\n")

    def get(self, path: str, **kw):
        return self._req("GET", path, **kw)

    def post(self, path: str, **kw):
        return self._req("POST", path, **kw)

    # ------------------------------------------------------------- knowledge
    def upload_documents(self, paths: Iterable[Path], categories: list[str] | None = None) -> dict:
        paths = list(paths)
        files = [("files", (p.name, p.open("rb"), "text/plain")) for p in paths]
        data: list[tuple[str, str]] = [("names", p.stem) for p in paths]
        for c in categories or []:
            data.append(("categories", c))
        try:
            return self.post("/knowledge/create", files=files, data=data, retries=1)
        finally:
            for _, (_, fh, _) in files:
                fh.close()

    def document_status(self, document_id: str) -> dict:
        return self.get(f"/knowledge/{document_id}/status")

    # ------------------------------------------------------------ benchmarks
    def create_benchmark(self, document_ids: list[str], name: str, n_samples: int = 100) -> dict:
        return self.post("/benchmarks/create", json={
            "document_ids": document_ids, "benchmark_name": name, "n_samples": n_samples})

    def upload_benchmark(self, path: Path, document_id: str, name: str, description: str = "") -> dict:
        with path.open("rb") as fh:
            return self.post("/benchmarks/upload", retries=1,
                             files={"file": (path.name, fh, "application/json")},
                             data={"document_id": document_id, "name": name,
                                   "benchmark_name": name, "description": description})

    def benchmark(self, benchmark_id: str) -> dict:
        return self.get(f"/benchmarks/{benchmark_id}")

    def benchmark_data(self, benchmark_id: str) -> dict:
        return self.get(f"/benchmarks/{benchmark_id}/data")

    # ------------------------------------------------------------- alignment
    def create_alignment(self, name: str, base_model_id: str, document_ids: list[str],
                         benchmark_id: str | None = None, description: str = "") -> dict:
        return self.post("/alignment-projects/create", json={
            "alignment_name": name, "base_model_id": base_model_id,
            "document_ids": document_ids, "benchmark_id": benchmark_id,
            "description": description})

    def alignment_status(self, alignment_id: str) -> dict:
        return self.get(f"/alignment-projects/{alignment_id}/status")

    def alignment(self, alignment_id: str) -> dict:
        return self.get(f"/alignment-projects/{alignment_id}")

    def list_alignments(self) -> Any:
        return self.get("/alignment-projects")

    # ---------------------------------------------------------------- models
    def base_models(self) -> Any:
        return self.get("/models/base")

    def aligned_models(self, **params) -> Any:
        return self.get("/models/aligned", params=params)

    def deploy(self, model_id: str, early: bool = False) -> dict:
        return self.post(f"/models/{model_id}/deployment", params={"early": str(early).lower()})

    def deployment_status(self, model_id: str) -> dict:
        return self.get(f"/models/{model_id}/deployment/status")

    # ----------------------------------------------------------- evaluations
    def create_evaluation(self, model_id: str, benchmark_id: str,
                          baseline_model_id: str | None = None) -> dict:
        body = {"model_id": model_id, "benchmark_id": benchmark_id}
        if baseline_model_id:
            body["baseline_model_id"] = baseline_model_id
        return self.post("/evaluations/create", json=body)

    def evaluation_status(self, evaluation_id: str) -> dict:
        return self.get(f"/evaluations/{evaluation_id}/status")

    def evaluation_results(self, evaluation_id: str) -> dict:
        return self.get(f"/evaluations/{evaluation_id}/results")

    # ------------------------------------------------------------- inference
    def chat(self, model: str, messages: list[dict], max_tokens: int = 400,
             temperature: float = 0.1, **extra) -> dict:
        out = self.post("/inference/chat/completions", json={
            "model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "stream": False, **extra})
        return out if isinstance(out, dict) else parse_sse(out)

    def embed(self, model: str, inputs: list[str]) -> list[list[float]]:
        out = self.post("/inference/embeddings", json={"model": model, "input": inputs})
        data = sorted(out["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    def rerank(self, model: str, query: str, documents: list[str], top_n: int = 5) -> list[dict]:
        out = self.post("/inference/reranker", json={
            "model": model, "query": query, "documents": documents, "top_n": top_n})
        return out.get("results", [])

    # --------------------------------------------------------------- helpers
    @staticmethod
    def status_of(obj: dict) -> str:
        for key in ("status", "deployment_status", "state"):
            v = obj.get(key) if isinstance(obj, dict) else None
            if isinstance(v, str):
                return v.upper()
            if isinstance(v, dict) and "status" in v:
                return str(v["status"]).upper()
        return "UNKNOWN"

    def wait(self, fetch: Callable[[], dict], label: str, every: int = 20,
             timeout_s: int = 6 * 3600, ok: set[str] = TERMINAL_OK) -> dict:
        start, last = time.time(), None
        while True:
            obj = fetch()
            st = self.status_of(obj)
            if st != last:
                eta = obj.get("eta_seconds") or obj.get("queue_position")
                print(f"  [{label}] {st}" + (f" (eta/queue: {eta})" if eta else ""), flush=True)
                last = st
            if st in ok:
                return obj
            if st in TERMINAL_BAD:
                raise RuntimeError(f"{label} ended with {st}: {obj}")
            if time.time() - start > timeout_s:
                raise TimeoutError(f"{label} still {st} after {timeout_s}s")
            time.sleep(every)


def parse_sse(text: str) -> dict:
    """Rebuild a chat.completion dict from a server-sent-events stream
    ('data: {...}' lines with choices[].delta, plus Nugen 'confidence' events)."""
    content, usage, confs, model, rid = [], None, [], None, None
    for line in str(text).splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            ev = json.loads(payload)
        except ValueError:
            continue
        if ev.get("object") == "confidence":
            c = ev.get("confidence_score", ev.get("confidence", ev.get("score")))
            if isinstance(c, (int, float)):
                confs.append(c)
            continue
        model, rid = ev.get("model", model), ev.get("id", rid)
        for ch in ev.get("choices") or []:
            piece = (ch.get("delta") or {}).get("content") or (ch.get("message") or {}).get("content")
            if piece:
                content.append(piece)
        usage = ev.get("usage") or usage
        if ev.get("confidence_score") is not None:
            confs.append(ev["confidence_score"])
    return {"id": rid, "model": model, "usage": usage or {},
            "choices": [{"message": {"role": "assistant", "content": "".join(content)}}],
            "confidence_score": (sum(confs) / len(confs)) if confs else None}


def answer_text(resp: dict) -> str:
    try:
        return resp["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""
