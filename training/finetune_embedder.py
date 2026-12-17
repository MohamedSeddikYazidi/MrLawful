"""Fine-tune the embedding model (multilingual-e5-small) for Tunisian legal retrieval. GPU: run online.

    python -m training.finetune_embedder      # on Kaggle / Colab, after training.make_pairs

Loss: MultipleNegativesRankingLoss. For a batch of (question, positive[, hard negative]) rows,
each question must score its own passage higher than every other passage in the batch
(in-batch negatives) and than its hard negative. No labels needed beyond the pairs.

Writes the model to finetune.output_dir and results/finetune.json (before/after metrics on the
val and test articles, loss history, duration) + results/finetune_loss.png.
"""
from __future__ import annotations

import time

import torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

from src import config
from src.ingest import chunk_all, load_articles
from src.retrieval import E5_PREFIX


def ir_evaluator(pairs: list[dict], chunks: list[dict], name: str) -> InformationRetrievalEvaluator:
    """Search each question against the WHOLE corpus; any chunk of its article counts as relevant."""
    corpus = {c["chunk_id"]: E5_PREFIX["passage"] + c["text"] for c in chunks}
    by_article: dict[str, set[str]] = {}
    for c in chunks:
        by_article.setdefault(c["article_id"], set()).add(c["chunk_id"])
    queries = {str(i): E5_PREFIX["query"] + p["anchor"] for i, p in enumerate(pairs)}
    relevant = {str(i): by_article[p["article_id"]] for i, p in enumerate(pairs)}
    return InformationRetrievalEvaluator(queries, corpus, relevant, name=name,
                                         accuracy_at_k=[1, 5, 10], mrr_at_k=[10], ndcg_at_k=[10],
                                         precision_recall_at_k=[5, 10], map_at_k=[10],
                                         show_progress_bar=False)


def to_dataset(pairs: list[dict]) -> Dataset:
    """Keep only the text columns the loss reads, with the e5 prefixes."""
    cols = {"anchor": [E5_PREFIX["query"] + p["anchor"] for p in pairs],
            "positive": [E5_PREFIX["passage"] + p["positive"] for p in pairs]}
    if all("negative" in p for p in pairs):
        cols["negative"] = [E5_PREFIX["passage"] + p["negative"] for p in pairs]
    return Dataset.from_dict(cols)


def plot_loss(history: list[dict], file) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [h["step"] for h in history if "loss" in h]
    plt.figure(figsize=(6, 3.5))
    plt.plot(steps, [h["loss"] for h in history if "loss" in h])
    plt.xlabel("step"), plt.ylabel("training loss (MNRL)"), plt.title("Embedder fine-tuning")
    plt.tight_layout()
    plt.savefig(file, dpi=120)


def main() -> None:
    cfg = config.load()["finetune"]
    pairs = {s: config.read_jsonl(config.path("pairs_dir") / f"{s}.jsonl") for s in ("train", "val", "test")}
    chunks = chunk_all(load_articles())
    val_eval, test_eval = ir_evaluator(pairs["val"], chunks, "val"), ir_evaluator(pairs["test"], chunks, "test")

    model = SentenceTransformer(config.load()["embedding"]["base_model"])
    model.max_seq_length = cfg["max_seq_length"]
    before = {"val": val_eval(model), "test": test_eval(model)}
    args = SentenceTransformerTrainingArguments(
        output_dir="checkpoints", num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"], learning_rate=cfg["learning_rate"],
        warmup_ratio=cfg["warmup_ratio"], fp16=torch.cuda.is_available(),
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # a duplicate in a batch would be a false negative
        eval_strategy="epoch", save_strategy="no", logging_steps=10, report_to="none", seed=cfg["seed"])
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=to_dataset(pairs["train"]),
                                         loss=MultipleNegativesRankingLoss(model), evaluator=val_eval)
    start = time.time()
    trainer.train()
    minutes = round((time.time() - start) / 60, 1)
    after = {"val": val_eval(model), "test": test_eval(model)}

    model.save(str(config.ROOT / cfg["output_dir"]))
    out = config.path("results")
    config.write_json(out / "finetune.json", {
        "base_model": config.load()["embedding"]["base_model"], "settings": cfg,
        "n_pairs": {s: len(p) for s, p in pairs.items()},
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_minutes": minutes, "before": before, "after": after,
        "log_history": trainer.state.log_history})
    plot_loss(trainer.state.log_history, out / "finetune_loss.png")
    for split in ("val", "test"):
        key = f"{split}_cosine_mrr@10"
        print(f"{split} MRR@10: {before[split][key]:.3f} -> {after[split][key]:.3f}")


if __name__ == "__main__":
    main()
