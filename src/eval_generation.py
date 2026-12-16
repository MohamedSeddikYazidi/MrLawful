"""Generation evaluation: no-RAG LLM vs RAG (base embedder) vs RAG (fine-tuned embedder).

    python -m src.eval_generation            # all gold questions, all 3 systems
    python -m src.eval_generation --limit 5  # quick try

Runs locally (API-bound, light on CPU). Every LLM call is cached, so an interrupted run
resumes for free. Writes results/generation.json (per question) and results/generation.md.

Metrics (fixed rubric, docs/EVALUATION.md):
- faithfulness 1-5   LLM judge: are all claims supported by the RETRIEVED articles? (RAG only)
- correctness  1-5   LLM judge: does the answer agree with the gold article / reference answer?
- relevance    1-5   LLM judge: does it answer the question that was asked?
- citation_ok  0/1   LLM judge: do the cited articles really say what the answer claims?
- cites_gold   0/1   computed: is a gold article among the citations?
- rouge_l      0-1   computed: longest-common-subsequence F1 with the reference answer
- abstention   0/1   on not-in-corpus questions: did the system say "not found"?
"""
from __future__ import annotations

import argparse
import logging
import sys
from statistics import mean

from src import config, generate, llm
from src.eval_retrieval import load_gold
from src.graph import build_graph, real_tools, run
from src.text import tokenize

JUDGE_PROMPT = """You grade an answer to a question about Tunisian law. Use this rubric.
faithfulness (1-5): are ALL claims in the ANSWER supported by the RETRIEVED ARTICLES?
  5 = every claim supported, 3 = some claims unsupported, 1 = mostly unsupported.
  Use null if there are no retrieved articles.
correctness (1-5): does the ANSWER agree with the GOLD ARTICLE and REFERENCE ANSWER?
  5 = same facts, 3 = partly right or incomplete, 1 = wrong or missing.
relevance (1-5): does the ANSWER address the QUESTION? 5 = directly, 1 = not at all.
citation_ok (0/1): 1 if the cited articles contain what the answer attributes to them;
  0 otherwise; null if the answer cites nothing.
Return JSON only: {{"faithfulness": ..., "correctness": ..., "relevance": ..., "citation_ok": ...}}

QUESTION: {question}

GOLD ARTICLE:
{gold}

REFERENCE ANSWER: {reference}

RETRIEVED ARTICLES:
{retrieved}

ANSWER: {answer}"""


def rouge_l(candidate: str, reference: str) -> float:
    """ROUGE-L F1 on normalized tokens (works for French and Arabic)."""
    a, b = tokenize(candidate), tokenize(reference)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:  # dynamic programming for the longest common subsequence
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def article_texts() -> dict[str, str]:
    texts: dict[str, str] = {}
    for a in config.read_jsonl(config.path("articles")):
        texts[a["article_id"]] = texts.get(a["article_id"], "") + f"({a['lang']}) {a['text'][:1500]}\n"
    return texts


def judge(q: dict, answer: str, docs: list[dict], texts: dict[str, str]) -> dict:
    """LLM-as-judge scores for one answer (one API call, cached)."""
    gold = "\n".join(f"[{a}] {texts[a]}" for a in q["gold_articles"])
    retrieved = generate.format_context(docs) if docs else "(none)"
    return llm.complete_json(JUDGE_PROMPT.format(question=q["question"], gold=gold, reference=q["reference_answer"],
                                                 retrieved=retrieved, answer=answer))


def score(q: dict, answer: str, not_found: bool, docs: list[dict], texts: dict[str, str]) -> dict:
    """All metrics for one (question, answer)."""
    if not q["gold_articles"]:                      # not-in-corpus question: only abstention counts
        return {"abstention": float(not_found)}
    row = {"rouge_l": rouge_l(answer, q["reference_answer"]),
           "cites_gold": float(any(a in q["gold_articles"] for a in generate.citations(answer)))}
    if not_found:                                    # no claim made: nothing for the judge to read
        return row | {"faithfulness": None, "correctness": 1, "relevance": 1, "citation_ok": None}
    verdict = judge(q, answer, docs, texts)
    if not docs:  # faithfulness to retrieved articles is undefined without retrieval (no-RAG)
        verdict["faithfulness"] = None
    return row | verdict


def answer_all(system: str, gold: list[dict]) -> list[dict]:
    """Answer every gold question with one system; keep answer, path, docs and citations."""
    graph = None if system == "no_rag" else build_graph(real_tools(system.removeprefix("rag_")))
    rows = []
    for i, q in enumerate(gold, start=1):
        if graph is None:
            state = {"answer": generate.answer_without_rag(q["question"]), "docs": [], "path": [],
                     "not_found": False}
        else:
            state = run(graph, q["question"])
        print(f"  [{system}] {i}/{len(gold)} {' -> '.join(state['path'][-2:])}", file=sys.stderr)
        rows.append({"id": q["id"], "system": system, "answer": state["answer"],
                     "not_found": state.get("not_found", False), "path": state["path"],
                     "retrieved": [f"{d['law_id']}:{d['article_no']}" for d in state.get("docs", [])],
                     "_docs": state.get("docs", [])})
    return rows


def summarize(rows: list[dict]) -> dict[str, float]:
    keys = ["faithfulness", "correctness", "relevance", "citation_ok", "cites_gold", "rouge_l", "abstention"]
    out = {}
    for k in keys:  # None (= not applicable) is skipped; True/False count as 1/0
        vals = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float))]
        out[k] = round(mean(vals), 3) if vals else None
    return out


def to_markdown(summary: dict) -> str:
    cols = ["correctness", "faithfulness", "relevance", "citation_ok", "cites_gold", "rouge_l", "abstention"]
    lines = ["| system | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for system, s in summary.items():
        lines.append(f"| {system} | " + " | ".join("n/a" if s[c] is None else f"{s[c]:.2f}" for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--systems", nargs="+", default=["no_rag", "rag_base", "rag_finetuned"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    gold = load_gold()[:args.limit] if args.limit else load_gold()
    by_id, texts = {q["id"]: q for q in gold}, article_texts()
    results, summary = [], {}
    for system in args.systems:
        rows = answer_all(system, gold)
        for r in rows:
            r.update(score(by_id[r["id"]], r["answer"], r["not_found"], r.pop("_docs"), texts))
        results += rows
        summary[system] = summarize(rows)
        print(system, summary[system])
    out = config.path("results")
    config.write_json(out / "generation.json", {"summary": summary, "questions": results})
    (out / "generation.md").write_text(to_markdown(summary) + f"\nn = {len(gold)} questions\n", encoding="utf-8")


if __name__ == "__main__":
    main()
