"""Build (question, positive passage[, hard negative]) pairs to fine-tune the embedder.

    python -m training.make_pairs                 # uses the cached synthetic questions (no API call)
    python -m training.make_pairs --generate 50   # ask the LLM for questions on 50 more articles

1. Split by DOCUMENT: every article (= document; its AR and FR texts and all its chunks) goes
   to exactly one of train / val / test. Articles of the gold evaluation questions are forced
   into test, so the evaluation never sees text the model was trained on (no leakage).
2. Questions: for each article the LLM wrote 4 citizen questions (French, Arabic, Derja in Arabic
   script, Derja in Latin script / Arabizi). They are cached in data/finetune/synthetic_questions.jsonl.
3. Positive = the article's first chunk in the matching language (French question -> French text,
   other questions -> Arabic text). Hard negative = the best BM25 chunk from ANOTHER article:
   it looks similar but is wrong, which teaches the model finer distinctions.
"""
from __future__ import annotations

import argparse
import json
import random

from rank_bm25 import BM25Okapi

from src import config, llm
from src.ingest import chunk_all, load_articles
from src.text import tokenize

QUESTION_LANGS = {"fr": "fr", "ar": "ar", "derja_ar": "ar", "derja_latn": "ar"}  # -> passage language
QUESTION_PROMPT = """Here is an article of Tunisian law (Arabic original and French translation).
Write 4 questions an ordinary citizen might ask whose answer is in this article. Everyday words,
no article number, no legal jargon. Return JSON only:
{{"fr": "<French>", "ar": "<Modern Standard Arabic>", "derja_ar": "<Tunisian Derja, Arabic script>",
"derja_latn": "<Tunisian Derja in Latin letters/Arabizi, e.g. 'nejem nekhdem bla contrat?'>"}}

ARTICLE {article_id}:
{text}"""


def split_articles(article_ids: list[str], forced_test: set[str], cfg: dict) -> dict[str, str]:
    """article_id -> 'train' | 'val' | 'test'. Deterministic (seeded), gold articles always in test."""
    n_articles = len(set(article_ids))  # the AR and FR texts of an article are ONE document
    rest = sorted(set(article_ids) - forced_test)
    random.Random(cfg["seed"]).shuffle(rest)
    n_test = max(int(n_articles * cfg["test_fraction"]) - len(forced_test), 0)
    n_val = int(n_articles * cfg["val_fraction"])
    split = {a: "test" for a in forced_test}
    split |= {a: "test" for a in rest[:n_test]}
    split |= {a: "val" for a in rest[n_test:n_test + n_val]}
    split |= {a: "train" for a in rest[n_test + n_val:]}
    return split


def gold_articles() -> set[str]:
    """Every article referenced by an evaluation question."""
    questions = json.loads(config.path("questions").read_text(encoding="utf-8"))["questions"]
    return {a for q in questions for a in q["relevant_articles"]}


def generate_questions(articles: list[dict], n: int) -> None:
    """Ask the LLM for questions on `n` articles that have none yet; append to the cache file."""
    file = config.path("synthetic_questions")
    done = {r["article_id"] for r in config.read_jsonl(file)}
    texts: dict[str, list[str]] = {}
    for a in articles:
        texts.setdefault(a["article_id"], []).append(a["text"][:1500])
    todo = [a for a in texts if a not in done][:n]
    with open(file, "a", encoding="utf-8") as f:
        for article_id in todo:
            qs = llm.complete_json(QUESTION_PROMPT.format(article_id=article_id, text="\n".join(texts[article_id])))
            if all(qs.get(k) for k in QUESTION_LANGS):
                f.write(json.dumps({"article_id": article_id, "questions": qs}, ensure_ascii=False) + "\n")


def build_pairs(questions: list[dict], chunks: list[dict]) -> list[dict]:
    """One pair per (article, question language): anchor question, positive passage."""
    first_chunk = {}
    for c in chunks:
        first_chunk.setdefault((c["article_id"], c["lang"]), c)
    pairs = []
    for row in questions:
        for qlang, plang in QUESTION_LANGS.items():
            chunk = first_chunk.get((row["article_id"], plang))
            if chunk and row["questions"].get(qlang):
                pairs.append({"anchor": row["questions"][qlang], "positive": chunk["text"],
                              "article_id": row["article_id"], "question_lang": qlang})
    return pairs


def add_hard_negatives(pairs: list[dict], chunks: list[dict]) -> None:
    """Add, in place, the top BM25 chunk that belongs to another article (same language)."""
    for lang in ("ar", "fr"):
        pool = [c for c in chunks if c["lang"] == lang]
        bm25 = BM25Okapi([tokenize(c["text"]) for c in pool])
        for p in pairs:
            if QUESTION_LANGS[p["question_lang"]] != lang:
                continue
            ranked = sorted(range(len(pool)), key=bm25.get_scores(tokenize(p["anchor"])).__getitem__, reverse=True)
            p["negative"] = next(pool[i]["text"] for i in ranked if pool[i]["article_id"] != p["article_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--generate", type=int, default=0, help="new articles to ask the LLM about")
    args = parser.parse_args()
    cfg = config.load()["finetune"]
    articles = load_articles()
    if args.generate:
        generate_questions(articles, args.generate)
    split = split_articles([a["article_id"] for a in articles], gold_articles(), cfg)
    config.write_json(config.path("splits"), split)
    chunks = chunk_all(articles)
    pairs = build_pairs(config.read_jsonl(config.path("synthetic_questions")), chunks)
    for name in ("train", "val", "test"):
        part = [p for p in pairs if split[p["article_id"]] == name]
        if name == "train" and cfg["hard_negatives"]:
            add_hard_negatives(part, chunks)
        config.write_jsonl(config.path("pairs_dir") / f"{name}.jsonl", part)
        n_articles = sum(1 for s in split.values() if s == name)
        print(f"{name:5s}: {n_articles:4d} articles, {len(part):5d} pairs")
    leaked = {p["article_id"] for p in pairs if split[p["article_id"]] == "train"} & gold_articles()
    assert not leaked, f"gold articles in train: {leaked}"
    print("leakage check passed: no gold article in train/val")


if __name__ == "__main__":
    main()
