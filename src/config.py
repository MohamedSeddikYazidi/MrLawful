"""Central configuration loaded from environment / .env."""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
# Each embedding model needs its own vector store: point CHROMA_DIR elsewhere for the fine-tuned run.
def _project_path(value: str | Path) -> Path:
    """Relative paths in .env are resolved against the project root, not the current directory."""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


CHROMA_DIR = _project_path(os.getenv("CHROMA_DIR", ROOT / "data" / "chroma_db"))
# One BM25 pickle per language: <BM25_DIR>/bm25_<lang>.pkl
BM25_DIR = _project_path(os.getenv("BM25_DIR", ROOT / "data" / "bm25"))
LAWS_PATH = ROOT / "data" / "laws.json"
LEXICON_PATH = ROOT / "data" / "derja_lexicon.json"
QUESTIONS_PATH = ROOT / "data" / "evaluation" / "questions.json"
RESULTS_DIR = ROOT / "results"

COLLECTION_PREFIX = "tn_law"  # one Chroma collection per language: tn_law_ar, tn_law_fr
LANGS = ("ar", "fr")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
LLM_FALLBACK_PROVIDER = os.getenv("LLM_FALLBACK_PROVIDER", "").lower().strip()
LLM_CALL_DELAY_SECONDS = float(os.getenv("LLM_CALL_DELAY_SECONDS", "4"))
GROQ_REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")  # gpt-oss models: low | medium | high
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")


def load_laws() -> dict[str, dict]:
    """Return the law registry {law_id: {...}} from data/laws.json."""
    return {law["law_id"]: law for law in json.loads(LAWS_PATH.read_text(encoding="utf-8"))}
