"""Ask a question from the command line; the answer comes in the question's language.

python -m src.rag.cli "nejem nekhdem bla contrat?"
python -m src.rag.cli "مرتي تنجم تطلب الطلاق؟"
python -m src.rag.cli "Combien de jours de congé payé par an ?" --code code_travail
python -m src.rag.cli --retrieve-only --lang ar "قداش نهار كونجي في العام؟"

Filters: --code (repeatable), --lang ar|fr (article language searched, repeatable),
--version (exact version_date from data/laws.json). --answer-lang overrides detection.
"""
from __future__ import annotations

import argparse
import sys

from src.rag.language import LANGUAGES, detect_language


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Tunisian law assistant for citizens (information only).")
    p.add_argument("question")
    p.add_argument("--code", "--law", dest="codes", action="append", help="restrict to a code / law_id")
    p.add_argument("--lang", dest="langs", action="append", choices=["ar", "fr"],
                   help="article language to search (default: both)")
    p.add_argument("--version", help="exact version_date of the text (data/laws.json)")
    p.add_argument("--answer-lang", choices=LANGUAGES, help="force the answer language")
    p.add_argument("--retrieve-only", action="store_true", help="show retrieved articles, no LLM call")
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args(argv)

    from src.retrieval.hybrid import HybridRetriever  # heavy imports after argument parsing

    retriever = HybridRetriever()
    if args.retrieve_only:
        print(f"language: {args.answer_lang or detect_language(args.question)}")
        for r in retriever.search(args.question, args.codes, top_k=args.top_k, langs=args.langs,
                                  version=args.version, with_translation=True):
            langs = "+".join(f"{h.lang}{'' if h.retrieved else '*'}" for h in r.evidence)
            print(f"{r.score:.4f}  {r.article_id:<28} [{langs}]  {r.evidence[0].text[:120]!r}")
        print("(* = added as the aligned translation, not retrieved itself)")
        return

    from src.rag.answer import answer_question

    res = answer_question(args.question, retriever, args.codes, args.top_k, langs=args.langs,
                          version=args.version, answer_lang=args.answer_lang)
    print(res["text"])
    print(f"\n[language: {res['language']} | retrieved: "
          f"{', '.join(r.article_id for r in res['results']) or '-'}]", file=sys.stderr)
    if res["unsupported_citations"]:
        print("WARNING citations not in the retrieved articles:", res["unsupported_citations"],
              file=sys.stderr)
    if res["uncited_sentences"]:
        print("WARNING sentences without a citation:", res["uncited_sentences"], file=sys.stderr)


if __name__ == "__main__":
    main()
