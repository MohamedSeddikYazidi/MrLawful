"""Build the gold evaluation set: hand-checked questions + reference answers.

    python -m src.build_gold        # needs the LLM key once (answers are cached)

Questions and their gold articles come from data/eval/questions.json (written and checked by
hand). All their articles are in the TEST split (see training/make_pairs.py). The reference
answer is drafted by the LLM from the gold article text only, so it states what the law says.
"""
from __future__ import annotations

import json

from src import config, llm
from src.generate import NOT_FOUND_MESSAGE

REFERENCE_PROMPT = """Using ONLY the law article(s) below, answer the question in 1 to 3 short
sentences, in the language of the question, ending each sentence with its source like
[code_travail, art. 14].

QUESTION: {question}

ARTICLES:
{articles}

ANSWER:"""


def main() -> None:
    questions = json.loads(config.path("questions").read_text(encoding="utf-8"))["questions"]
    split = json.loads(config.path("splits").read_text(encoding="utf-8"))
    texts: dict[str, list[str]] = {}
    for a in config.read_jsonl(config.path("articles")):
        texts.setdefault(a["article_id"], []).append(
            f"[{a['law_id']}, art. {a['article_no']}] ({a['lang']}) {a['text'][:2000]}")
    gold = []
    for q in (q for q in questions if q["verified"]):
        assert all(split[a] == "test" for a in q["relevant_articles"]), q["id"]
        if q["relevant_articles"]:
            articles = "\n\n".join(t for a in q["relevant_articles"] for t in texts[a])
            reference = llm.complete(REFERENCE_PROMPT.format(question=q["question"], articles=articles))
        else:
            reference = NOT_FOUND_MESSAGE
        gold.append({"id": q["id"], "question": q["question"], "language": q["language"],
                     "type": q["type"], "gold_articles": q["relevant_articles"],
                     "reference_answer": reference})
    config.write_json(config.path("gold"), gold)
    print(f"{len(gold)} gold questions ({sum(not g['gold_articles'] for g in gold)} not in corpus)")


if __name__ == "__main__":
    main()
