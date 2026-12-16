"""Interactive chat in the terminal: ask questions one after another (FR, AR, Derja or Arabizi).

python scripts/chat.py        (or double-click run_project.bat)
Type a question and press Enter. Empty line or "exit" quits. The model and index load once.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    print("Loading the laws and the search model ...", flush=True)
    from src.rag.answer import answer_question
    from src.retrieval.hybrid import HybridRetriever

    retriever = HybridRetriever()
    retriever.search("warm up", top_k=1)
    print("\nTunisian law assistant - ask in French, Arabic, Derja or Arabizi.")
    print("Examples:  nejem nekhdem bla contrat?   |   مرتي تنجم تطلب الطلاق؟   |   Combien de jours de congé par an ?")
    print("Empty line or 'exit' to quit.\n")
    while True:
        try:
            q = input("Question > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        try:
            res = answer_question(q, retriever)
            print("\n" + res["text"])
            print(f"\n[language: {res['language']} | articles: "
                  f"{', '.join(r.article_id for r in res['results']) or '-'}]\n" + "-" * 70 + "\n")
        except Exception as exc:  # network / API key / rate limit: keep the chat alive
            print(f"\nError: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
