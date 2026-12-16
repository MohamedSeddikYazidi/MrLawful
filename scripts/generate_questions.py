"""Generate citizen-style questions from ingested articles with the LLM.

--purpose eval      → data/evaluation/questions_draft.json (same schema as questions.json; review
                      by hand, then copy good items into questions.json with "verified": true, or
                      write questions directly with: streamlit run scripts/question_editor.py)
--purpose finetune  → moved to scripts/build_finetune_pairs.py (parallel AR↔FR, headings, citizen
                      questions in fr / ar / derja, PTCC, BM25 hard negatives, leakage check).

python scripts/generate_questions.py --purpose eval --per-law 14
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.ingestion.indexer import load_processed  # noqa: E402
from src.rag import llm_client  # noqa: E402

STYLES = {
    "derja_ar": "بالدارجة التونسية بالحروف العربية (كيف يحكي مواطن عادي، مثلا: نجم، شنوة، قداش، الباترون)",
    "arabizi": "بالدارجة التونسية بالحروف اللاتينية والأرقام (Arabizi، مثلا: nejem, chnowa, 9adech, 5edma)",
    "fr": "en français courant (comme un citoyen, pas un juriste)",
}

STYLE_LANGUAGE = {"derja_ar": "derja", "arabizi": "derja", "fr": "fr"}  # questions.json "language"

PROMPT = """Here is one article of Tunisian law ({law}).

ARTICLE {num}:
{text}

Write ONE realistic question that a Tunisian citizen with no legal training would ask, whose answer
is in this article. Write it {style}. Do NOT quote the article, do NOT mention its number or the
law's name, use everyday words and a concrete situation when possible.
Return JSON: {{"question": "..."}}"""


def eval_article_ids() -> set[str]:
    if not config.QUESTIONS_PATH.is_file():
        return set()
    qs = json.loads(config.QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    return {a for q in qs for a in q.get("relevant_articles", [])}


def ask(article: dict, law_title: str, style: str) -> str | None:
    raw = llm_client.generate(PROMPT.format(law=law_title, num=article["article_no"],
                                            text=article["text"][:2500], style=STYLES[style]),
                              json_mode=True)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(m.group(0))["question"].strip() if m else None
    except (json.JSONDecodeError, KeyError):
        return None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--purpose", choices=("eval", "finetune"), required=True)
    p.add_argument("--per-law", type=int, default=12)
    p.add_argument("--min-chars", type=int, default=80, help="skip trivially short articles")
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()
    if args.purpose == "finetune":
        sys.exit("use: python scripts/build_finetune_pairs.py  (writes data/finetune/pairs.jsonl)")
    rng = random.Random(args.seed)
    excluded = eval_article_ids() if args.purpose == "finetune" else set()
    out = []
    for law_id, law in config.load_laws().items():
        arts = [a for a in load_processed(law_id, "ar") if len(a["text"]) >= args.min_chars
                and a["article_id"] not in excluded]
        if not arts:
            print(f"skip {law_id}: not ingested")
            continue
        for a in rng.sample(arts, min(args.per_law, len(arts))):
            style = rng.choice(list(STYLES))
            q = ask(a, law["title_ar"], style)
            if not q:
                continue
            out.append({"question": q, "style": style, "article_id": a["article_id"], "text": a["text"]})
            print(f"{a['article_id']:<28} {style:<9} {q}")

    if args.purpose == "eval":
        path = config.QUESTIONS_PATH.with_name("questions_draft.json")
        items = [{"id": f"draft_{i:03d}", "question": o["question"], "language": STYLE_LANGUAGE[o["style"]],
                  "type": "simple", "relevant_articles": [o["article_id"]], "verified": False,
                  "review_note": "check answer is in the article; add other relevant articles"}
                 for i, o in enumerate(out, 1)]
        path.write_text(json.dumps({"questions": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        path = config.ROOT / "data" / "finetune" / "pairs.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for o in out:
                f.write(json.dumps({"query": o["question"], "positive": o["text"],
                                    "article_id": o["article_id"], "style": o["style"]},
                                   ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} items → {path}")


if __name__ == "__main__":
    main()
