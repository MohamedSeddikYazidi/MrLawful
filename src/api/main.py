"""REST API for the React frontend (FastAPI). Reuses the RAG pipeline and the MCP tool functions.

Run:  python -m src.api.main        -> http://localhost:8000  (or double-click run_app.bat)
Serves the built React app (frontend/dist) at / and the JSON API under /api.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # the e5 model is cached locally
os.environ.setdefault("TRANSFORMERS_OFFLINE", os.environ["HF_HUB_OFFLINE"])

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src import config  # noqa: E402
from src.mcp_server import server as tools  # noqa: E402  (same functions as the MCP tools)
from src.rag.answer import DISCLAIMER, answer_question  # noqa: E402
from src.rag.language import detect_language  # noqa: E402
from src.retrieval.arabizi import arabizi_to_arabic  # noqa: E402

DIST = ROOT / "frontend" / "dist"
MAX_TEXT = 4000

app = FastAPI(title="Tunisian law assistant API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    law_id: str | None = None


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    law_id: str | None = None
    top_k: int = Field(5, ge=1, le=15)


class CompareIn(BaseModel):
    topic: str = Field(min_length=1, max_length=500)
    top_k: int = Field(3, ge=1, le=10)


def _laws() -> dict[str, dict]:
    return config.load_laws()


def _article(r) -> dict[str, Any]:
    """One retrieved article with both language versions (Arabic = authentic, French = informative)."""
    law = _laws().get(r.law_id, {})
    ar, fr = r.version("ar"), r.version("fr")
    return {"article_id": r.article_id, "law_id": r.law_id, "article": r.article,
            "title_ar": law.get("title_ar", r.law_id), "title_fr": law.get("title_fr", r.law_id),
            "in_force": law.get("in_force", True), "score": round(float(r.score), 4),
            "heading": (ar or fr).heading if (ar or fr) else "",
            "ar": ar.text[:MAX_TEXT] if ar else None, "fr": fr.text[:MAX_TEXT] if fr else None,
            "ids": sorted(r.article_ids)}


def _check(law_id: str | None) -> list[str] | None:
    if law_id and law_id not in _laws():
        raise HTTPException(400, f"unknown law_id {law_id!r}")
    return [law_id] if law_id else None


@app.get("/api/health")
def health() -> dict:
    idx = tools.get_retriever().index
    return {"status": "ok", "articles": {lg: idx.collections[lg].count() for lg in config.LANGS},
            "laws": tools.list_laws()["laws"], "disclaimer": DISCLAIMER}


@app.post("/api/ask")
def ask(body: AskIn) -> dict:
    law_ids = _check(body.law_id)
    try:
        res = answer_question(body.question, tools.get_retriever(), law_ids)
    except Exception as exc:  # LLM key / network / rate limit -> readable message
        raise HTTPException(503, f"Answer generation failed ({type(exc).__name__}: {exc}). "
                                 "Check GROQ_API_KEY in .env and your internet connection.")
    cited = set(res["citations"])
    articles = [_article(r) for r in res["results"]]
    used = [a for a in articles if cited & set(a["ids"])]
    lang = res["language"]
    return {"question": body.question, "language": lang, "found": res["found"], "answer": res["answer"],
            "disclaimer": res["disclaimer"], "citations": res["citations"],
            "sources": used, "retrieved": articles,
            "transliteration": arabizi_to_arabic(body.question) if lang == "derja_latn" else None,
            "unsupported_citations": res["unsupported_citations"]}


@app.post("/api/search")
def search(body: SearchIn) -> dict:
    law_ids = _check(body.law_id)
    lang = detect_language(body.query)
    res = tools.get_retriever().search(body.query, law_ids, top_k=body.top_k, with_translation=True)
    return {"query": body.query, "language": lang,
            "transliteration": arabizi_to_arabic(body.query) if lang == "derja_latn" else None,
            "results": [_article(r) for r in res]}


@app.post("/api/compare")
def compare(body: CompareIn) -> dict:
    r = tools.get_retriever()
    out = {"topic": body.topic, "note": "The 2014 constitution is no longer in force since 2022."}
    for law in ("constitution_2014", "constitution_2022"):
        out[law] = [_article(x) for x in r.search(body.topic, [law], top_k=body.top_k, with_translation=True)]
    return out


@app.get("/api/article/{law_id}/{article}")
def article(law_id: str, article: str) -> dict:
    res = tools.get_article(law_id, article)
    if "error" in res:
        raise HTTPException(404, res["error"])
    law = _laws().get(law_id, {})
    return {**res, "title_ar": law.get("title_ar"), "title_fr": law.get("title_fr"),
            "in_force": law.get("in_force", True)}


# ---- React app (built files) ----
if (DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    index_html = DIST / "index.html"
    if full_path.startswith("api/") or not index_html.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(index_html)


def main() -> None:
    import uvicorn
    print("Loading the laws and the search model ...", flush=True)
    r = tools.get_retriever()          # load models in the main thread (Windows DLL deadlock otherwise)
    r.search("warm up", top_k=1)
    print("Tunisian law assistant running at http://localhost:8000", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
