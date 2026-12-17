"""The LangGraph workflow: one typed state, one small function per node, two decision points.

    rewrite_query -> retrieve -> rerank -> grade_documents
        grade_documents --relevant--> generate
        grade_documents --not relevant, rewrites left--> rewrite_query   (max 2 extra loops)
        grade_documents --not relevant, no rewrites left--> give_up ("not found in the documents")
    generate -> check_grounding
        check_grounding --grounded (or NOT_FOUND)--> END
        check_grounding --not grounded, 1st try--> generate (once more, with the reason)
        check_grounding --not grounded again--> give_up ("insufficient evidence")

Every node is logged (input -> output) and appended to state["path"], so the route taken
for each question can be printed and explained.

Run `python -m src.graph` to regenerate the Mermaid diagram in docs/ARCHITECTURE.md.
"""
from __future__ import annotations

import json
import logging
import operator
from dataclasses import dataclass
from typing import Annotated, Callable, TypedDict

from langgraph.graph import END, StateGraph

from src import config, generate
from src.retrieval import unique_articles

log = logging.getLogger("graph")


class RAGState(TypedDict, total=False):
    question: str               # the user's question, never modified
    query: str                  # what we search with (question + LLM rewrite)
    tried_queries: list[str]    # rewrites already tried (so a retry uses other words)
    candidates: list[dict]      # fused BM25 + dense chunks
    docs: list[dict]            # top_k articles after reranking
    relevant: bool              # grade_documents verdict
    answer: str
    not_found: bool             # the LLM said the articles do not answer
    grounded: bool
    grounding_reason: str
    rewrites: int
    generations: int
    path: Annotated[list[str], operator.add]   # node names, appended by each node


@dataclass
class Tools:
    """What the nodes call. Real models in production, fakes in the tests."""
    rewrite: Callable[[str, list[str]], str]
    search: Callable[[str], list[dict]]
    rerank: Callable[[str, list[dict]], list[dict]]
    answer: Callable[[str, list[dict], str], str]
    check: Callable[[list[dict], str], tuple[bool, str]]


def _summary(value: object) -> object:
    """Short, loggable view of a state value (chunks -> their citation labels)."""
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return [generate.cite(c) for c in value]
    return value if not isinstance(value, str) else value[:200]


def _traced(name: str, node: Callable[[RAGState], dict]) -> Callable[[RAGState], dict]:
    """Wrap a node: log what it produced and record its name in state['path']."""
    def run(state: RAGState) -> dict:
        update = node(state)
        log.info("[%s] %s", name, json.dumps({k: _summary(v) for k, v in update.items()},
                                             ensure_ascii=False))
        return {**update, "path": [name]}
    return run


def build_graph(tools: Tools, settings: dict | None = None):
    """Compile the workflow. `settings` defaults to config.yaml (tests pass their own)."""
    cfg = settings or config.load()
    on, top_k = cfg["techniques"], cfg["retrieval"]["top_k"]
    max_rewrites, threshold = cfg["graph"]["max_rewrites"], cfg["graph"]["relevance_threshold"]

    def rewrite_query(s: RAGState) -> dict:
        tried = s.get("tried_queries", [])
        if not on["query_rewrite"]:
            return {"query": s["question"], "rewrites": s.get("rewrites", 0) + 1}
        new = tools.rewrite(s["question"], tried)
        return {"query": f"{s['question']}\n{new}", "tried_queries": tried + [new],
                "rewrites": s.get("rewrites", 0) + 1}

    def retrieve(s: RAGState) -> dict:
        return {"candidates": tools.search(s["query"])}

    def rerank(s: RAGState) -> dict:
        ranked = tools.rerank(s["query"], s["candidates"]) if on["rerank"] else s["candidates"]
        return {"docs": unique_articles(ranked, top_k)}

    def grade_documents(s: RAGState) -> dict:
        docs = s["docs"]
        if not (on["grade_documents"] and on["rerank"]):
            return {"relevant": bool(docs)}
        return {"relevant": bool(docs) and docs[0]["rerank_score"] >= threshold}

    def generate_node(s: RAGState) -> dict:
        feedback = s.get("grounding_reason", "") if s.get("generations", 0) else ""
        text = tools.answer(s["question"], s["docs"], feedback)
        not_found = text.strip() == generate.NOT_FOUND_TOKEN
        return {"answer": generate.NOT_FOUND_MESSAGE if not_found else text,
                "not_found": not_found, "generations": s.get("generations", 0) + 1}

    def check_grounding(s: RAGState) -> dict:
        if s["not_found"] or not on["check_grounding"]:
            return {"grounded": True, "grounding_reason": "not checked"}
        ok, reason = tools.check(s["docs"], s["answer"])
        return {"grounded": ok, "grounding_reason": reason}

    def give_up(s: RAGState) -> dict:
        msg = generate.INSUFFICIENT_MESSAGE if s.get("relevant") else generate.NOT_FOUND_MESSAGE
        return {"answer": msg, "not_found": True}

    def after_grading(s: RAGState) -> str:
        if s["relevant"]:
            return "generate"
        if on["query_rewrite"] and s["rewrites"] <= max_rewrites:
            return "rewrite_query"
        return "give_up"

    def after_grounding(s: RAGState) -> str:
        if s["grounded"]:
            return END
        return "generate" if s["generations"] < 2 else "give_up"

    g = StateGraph(RAGState)
    for name, fn in [("rewrite_query", rewrite_query), ("retrieve", retrieve), ("rerank", rerank),
                     ("grade_documents", grade_documents), ("generate", generate_node),
                     ("check_grounding", check_grounding), ("give_up", give_up)]:
        g.add_node(name, _traced(name, fn))
    g.set_entry_point("rewrite_query")
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "grade_documents")
    g.add_conditional_edges("grade_documents", after_grading,
                            ["generate", "rewrite_query", "give_up"])
    g.add_edge("generate", "check_grounding")
    g.add_conditional_edges("check_grounding", after_grounding, ["generate", "give_up", END])
    g.add_edge("give_up", END)
    return g.compile()


def real_tools(which: str | None = None) -> Tools:
    """Tools backed by the real index, reranker and LLM. which: 'base' | 'finetuned' | None (config)."""
    from src.retrieval import Retriever, rerank

    if which is None:
        use_ft = config.load()["embedding"]["use_finetuned"]
        which = "finetuned" if use_ft and (config.path("index_dir") / "finetuned").exists() else "base"
    retriever = Retriever(config.path("index_dir") / which)
    mode = "hybrid" if config.load()["techniques"]["hybrid"] else "dense"
    return Tools(rewrite=generate.rewrite_query, search=lambda q: retriever.search(q, mode),
                 rerank=rerank, answer=generate.answer, check=generate.check_grounding)


def run(graph, question: str) -> RAGState:
    """Answer one question; the returned state holds answer, docs, path, etc."""
    return graph.invoke({"question": question, "path": []}, {"recursion_limit": 30})


def export_mermaid() -> None:
    """Write the compiled graph as Mermaid into docs/ARCHITECTURE.md (between the markers)."""
    fake = Tools(lambda q, p: q, lambda q: [], lambda q, c: c, lambda q, c, f: "", lambda c, a: (True, ""))
    diagram = build_graph(fake).get_graph().draw_mermaid()
    doc = config.ROOT / "docs" / "ARCHITECTURE.md"
    start, end = "<!-- graph:start -->", "<!-- graph:end -->"
    text = doc.read_text(encoding="utf-8")
    before, after = text.split(start)[0], text.split(end)[1]
    doc.write_text(f"{before}{start}\n```mermaid\n{diagram}```\n{end}{after}", encoding="utf-8")
    print(diagram)


if __name__ == "__main__":
    export_mermaid()
