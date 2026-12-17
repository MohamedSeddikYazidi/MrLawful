"""Ask one question from the command line.

    python -m src.ask "Combien de jours de congé payé par an ?"
    python -m src.ask "nejem nekhdem bla contrat?" --which base --verbose

Prints the answer, the cited articles (with their source) and the path taken through the graph.
"""
from __future__ import annotations

import argparse
import logging
import sys

from src import generate
from src.graph import build_graph, real_tools, run


def show(state: dict) -> str:
    """Human-readable report of a finished graph run."""
    lines = [state["answer"], ""]
    cited = set(generate.citations(state["answer"]))
    docs = state.get("docs", [])
    if cited:
        lines.append("Citations:")
        for d in docs:
            if f"{d['law_id']}:{d['article_no']}" in cited:
                lines.append(f"  {generate.cite(d)} ({d['lang']}) {d['text'][:160]}...")
                lines.append(f"      source: {d.get('source_url', '')}")
    elif docs:
        lines.append("Retrieved (not cited): " + ", ".join(generate.cite(d) for d in docs))
    lines += ["", "Graph path: " + " -> ".join(state["path"])]
    if state.get("tried_queries"):
        lines.append("Search queries: " + " | ".join(state["tried_queries"]))
    lines += ["", generate.DISCLAIMER]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask MrLawful a question about Tunisian law.")
    parser.add_argument("question")
    parser.add_argument("--which", choices=["base", "finetuned"], help="embedder index (default: config)")
    parser.add_argument("--verbose", action="store_true", help="log every node's output")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic on Windows terminals
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    print(show(run(build_graph(real_tools(args.which)), args.question)))


if __name__ == "__main__":
    main()
