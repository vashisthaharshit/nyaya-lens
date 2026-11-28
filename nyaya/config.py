"""Settings and the resumable pipeline state file."""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
RAW = DATA / "raw"
CORPUS = DATA / "corpus"
RESULTS = ROOT / "results"
STATE_FILE = ROOT / "state.json"
SECTIONS_FILE = DATA / "sections.jsonl"
GOLDEN_FILE = DATA / "golden.jsonl"
MAPPINGS_FILE = DATA / "mappings.csv"
INDEX_FILE = DATA / "embeddings.npz"

API_KEY = os.getenv("NUGEN_API_KEY", "")
BASE_URL = os.getenv("NUGEN_BASE_URL", "https://api.nugen.in").rstrip("/")
BASE_MODEL = os.getenv("NUGEN_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
# Model id used for base-model inference. Nugen may expose base models under an id
# that differs from the Hugging Face id; set this after running 00_smoke_test.py.
BASE_INFERENCE_MODEL = os.getenv("NUGEN_BASE_INFERENCE_MODEL", "")

SYSTEM_PROMPT = (
    "You are Nyaya Lens, an expert on India's new criminal laws in force since 1 July 2024: "
    "the Bharatiya Nyaya Sanhita, 2023 (BNS, replaced the IPC), the Bharatiya Nagarik "
    "Suraksha Sanhita, 2023 (BNSS, replaced the CrPC) and the Bharatiya Sakshya "
    "Adhiniyam, 2023 (BSA, replaced the Evidence Act). Always cite the exact new section "
    "number, e.g. 'BNS 103' or 'BNSS 482'. If an old IPC/CrPC section is asked about, give "
    "its new equivalent. If something was omitted from the new codes, say so plainly. "
    "When asked which section applies to an offence, give the section that PUNISHES it "
    "and also mention the definition section if it is a separate section. "
    "If you are not sure, say you are not sure instead of guessing. Be concise."
)


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8", errors="replace"))
    return {}


def save_state(**updates) -> dict:
    state = load_state()
    state.update(updates)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def require_key() -> str:
    if not API_KEY:
        raise SystemExit("NUGEN_API_KEY is not set. Copy .env.example to .env and add your key.")
    return API_KEY
