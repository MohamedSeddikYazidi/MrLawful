"""MrLawful web app: one page to understand the project and ask questions. Runs locally.

    python -m app.server          # then open http://localhost:7860

The page (app/static/index.html) calls three JSON endpoints:
    POST /api/ask      {"question": "..."}  -> answer, cited articles, steps taken
    GET  /api/info                          -> laws covered, evaluation results, example questions
    GET  /report                            -> the PDF technical report
"""
from __future__ import annotations

import json
import logging
import webbrowser
from functools import lru_cache
from threading import Timer

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src import config, generate
from src.graph import build_graph, real_tools, run

STATIC = config.ROOT / "app" / "static"
EXAMPLES = ["q020", "q051", "csp_01", "q026", "q049", "q033", "q065"]  # answers already cached: 0 API calls
app = FastAPI(title="MrLawful")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@lru_cache(maxsize=1)
def graph():
    """Load the index, both models and the LangGraph workflow once (about 20-40 s), so the first question is fast."""
    tools = real_tools()
    tools.rerank("warm up", tools.search("warm up")[:1])  # loads the embedder and the cross-encoder now
    return build_graph(tools)


@lru_cache(maxsize=1)
def articles() -> dict[str, dict]:
    """article_id -> {law_id, article_no, ar, fr, source_ar, source_fr}: full texts to show both versions."""
    out: dict[str, dict] = {}
    for a in config.read_jsonl(config.path("articles")):
        item = out.setdefault(a["article_id"], {"law_id": a["law_id"], "article_no": a["article_no"]})
        item[a["lang"]], item[f"source_{a['lang']}"] = a["text"], a["source_url"]
    return out


def read(name: str) -> dict | list:
    return json.loads((config.ROOT / name).read_text(encoding="utf-8"))


class Question(BaseModel):
    question: str


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/report")
def report() -> FileResponse:
    return FileResponse(config.ROOT / "docs" / "MrLawful_Technical_Report.pdf", media_type="application/pdf")


@app.post("/api/ask")
def ask(q: Question) -> JSONResponse:
    """Run the LangGraph workflow and return what the page needs to explain the answer."""
    question = q.question.strip()[:500]
    if len(question) < 3:
        return JSONResponse({"error": "empty"}, status_code=400)
    try:
        state = run(graph(), question)
    except RuntimeError as exc:  # quota exhausted or missing key: say so plainly
        kind = "quota" if "quota" in str(exc) or "retries" in str(exc) else "llm"
        return JSONResponse({"error": kind, "detail": str(exc)}, status_code=503)
    cited = generate.citations(state["answer"])
    return JSONResponse({
        "answer": state["answer"], "not_found": state.get("not_found", False),
        "citations": [{"id": c, **articles()[c]} for c in cited if c in articles()],
        "retrieved": [f"{d['law_id']}:{d['article_no']}" for d in state.get("docs", [])],
        "path": state["path"], "queries": state.get("tried_queries", []),
        "disclaimer": generate.DISCLAIMER})


@app.get("/api/info")
def info() -> dict:
    """Everything the explanatory tabs show, read from the real result files."""
    gold = {g["id"]: g for g in read("data/eval/gold.json")}
    counts: dict[str, dict[str, int]] = {}
    for a in config.read_jsonl(config.path("articles")):
        counts.setdefault(a["law_id"], {"ar": 0, "fr": 0})[a["lang"]] += 1
    gen = read("results/generation.json")
    answered: dict[str, list[int]] = {}  # language -> [answered, answerable] for the fine-tuned system
    for r in gen["questions"]:
        g = gold[r["id"]]
        if r["system"] == "rag_finetuned" and g["gold_articles"]:
            pair = answered.setdefault(g["language"], [0, 0])
            pair[0] += not r["not_found"]
            pair[1] += 1
    return {"laws": read("data/corpus/laws.json"), "counts": counts, "answered_by_language": answered,
            "retrieval": {k: v["overall"] for k, v in read("results/retrieval.json").items()},
            "generation": gen["summary"], "finetune": {k: v for k, v in read("results/finetune.json").items()
                                                       if k in ("train_minutes", "device", "n_pairs", "before", "after")},
            "examples": [{"id": e, "question": gold[e]["question"], "language": gold[e]["language"]} for e in EXAMPLES],
            "links": {"repo": "https://github.com/MohamedSeddikYazidi/MrLawful",
                      "model": "https://huggingface.co/" + config.load()["embedding"]["finetuned_model"]}}


def main() -> None:
    import uvicorn
    logging.basicConfig(level=logging.WARNING)
    print("Loading MrLawful (models + index)...")
    graph()
    print("Ready: http://localhost:7860  (Ctrl+C to stop)")
    Timer(1.5, lambda: webbrowser.open("http://localhost:7860")).start()
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")


if __name__ == "__main__":
    main()
