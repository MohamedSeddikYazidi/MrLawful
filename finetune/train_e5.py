"""Fine-tune multilingual-e5-small on (Derja/French citizen question → law article) pairs.

Runs locally on CPU (slow) or on a Kaggle GPU: upload data/finetune/pairs.jsonl as a dataset.
Loss: MultipleNegativesRankingLoss (in-batch negatives). 10% of pairs are held out as a dev
check; the real comparison is run_eval.py on the verified questions (whose articles are
excluded from training by scripts/generate_questions.py).

python finetune/train_e5.py --pairs data/finetune/pairs.jsonl --out models/tn-law-e5-finetuned
"""
from __future__ import annotations

import argparse
import json
import random


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", default="data/finetune/pairs.jsonl")
    p.add_argument("--base", default="intfloat/multilingual-e5-small")
    p.add_argument("--out", default="models/tn-law-e5-finetuned")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    args = p.parse_args()

    from sentence_transformers import InputExample, SentenceTransformer, losses
    from sentence_transformers.evaluation import InformationRetrievalEvaluator
    from torch.utils.data import DataLoader

    rows = [json.loads(line) for line in open(args.pairs, encoding="utf-8")]
    # Split by article so the dev check never shares an article with training.
    arts = sorted({r["article_id"] for r in rows})
    random.Random(0).shuffle(arts)
    dev_arts = set(arts[: max(1, len(arts) // 10)])
    train = [r for r in rows if r["article_id"] not in dev_arts]
    dev = [r for r in rows if r["article_id"] in dev_arts]
    print(f"train pairs {len(train)}  dev pairs {len(dev)}  dev articles {len(dev_arts)}")

    model = SentenceTransformer(args.base)
    examples = [InputExample(texts=[f"query: {r['query']}", f"passage: {r['positive']}"]) for r in train]
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch)
    loss = losses.MultipleNegativesRankingLoss(model)

    corpus = {r["article_id"]: f"passage: {r['positive']}" for r in rows}
    queries = {f"q{i}": f"query: {r['query']}" for i, r in enumerate(dev)}
    relevant = {f"q{i}": {r["article_id"]} for i, r in enumerate(dev)}
    evaluator = InformationRetrievalEvaluator(queries, corpus, relevant, name="dev",
                                              mrr_at_k=[10], accuracy_at_k=[1, 5])
    print("before:", evaluator(model))
    model.fit(train_objectives=[(loader, loss)], epochs=args.epochs, warmup_steps=50,
              optimizer_params={"lr": args.lr}, show_progress_bar=True)
    print("after:", evaluator(model))
    model.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
