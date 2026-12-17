# Evaluation

All numbers below are real outputs of the code in this repo (files in `results/`).
Retrieval and fine-tuning ran on a Kaggle **Tesla T4** (commit in `results/commit.txt`);
generation ran locally against the Gemini free tier (`gemini-3.5-flash-lite`).

## Gold set

- 66 hand-written questions (`data/eval/questions.json`): 60 answerable + 6 whose answer is not in
  the corpus. 21 French, 8 Arabic, 31 Tunisian Derja (17 Arabic script, 14 Arabizi) among the answerable.
- Every gold article belongs to the **test split** (`data/splits.json`): the split is made by
  article (= document), so no text of a gold article is seen in training.
- Reference answers (`data/eval/gold.json`) are drafted by the LLM from the gold article text only.
- Limitations: 60 questions is small (one question = 1.7 points of Hit@k); the gold articles
  were checked by hand, but the reference answers were not all re-read.

## Retrieval (60 answerable questions, article level)

`python -m src.eval_retrieval` -> `results/retrieval.json`

| setup | Hit@1 | Hit@5 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 only | 0.183 | 0.300 | 0.264 | 0.378 | 0.246 |
| dense (base e5) | 0.300 | 0.550 | 0.511 | 0.536 | 0.410 |
| dense (fine-tuned e5) | **0.383** | 0.583 | 0.539 | 0.619 | 0.481 |
| hybrid (base) | 0.283 | 0.483 | 0.461 | 0.544 | 0.379 |
| hybrid + rerank (base) | 0.333 | 0.533 | 0.478 | 0.544 | 0.421 |
| hybrid + fine-tuned + rerank | 0.367 | 0.600 | 0.544 | 0.619 | 0.471 |
| **full pipeline: + LLM query rewrite** | 0.367 | **0.817** | **0.744** | **0.869** | **0.566** |

MRR@10 by question language:

| setup | French (21) | Arabic (8) | Derja (31) |
|---|---:|---:|---:|
| BM25 only | 0.435 | 0.139 | 0.145 |
| dense (base e5) | 0.683 | 0.391 | 0.230 |
| dense (fine-tuned e5) | 0.754 | 0.613 | 0.261 |
| hybrid + fine-tuned + rerank | 0.710 | 0.651 | 0.262 |
| full pipeline: + query rewrite | 0.653 | 0.562 | **0.508** |

What the table says:
- **Fine-tuning helps**: dense MRR 0.410 -> 0.481 (+17%), Hit@1 0.300 -> 0.383. The gain is largest
  for Arabic questions; for Derja it is small (0.230 -> 0.261).
- **BM25 is weak here** and hybrid (base) is *below* dense alone: half of the questions are in Derja
  or Arabizi, whose words rarely appear literally in formal Arabic/French law text, so BM25 mostly
  adds noise to the fusion. Hybrid is kept because it helps on exact terms and article numbers,
  and because the reranker recovers most of the loss (0.379 -> 0.421).
- **The reranker helps** on top of hybrid (MRR +0.04 with the base embedder), mostly for Arabic.
- **Query rewriting is the biggest single win** (Hit@5 0.600 -> 0.817), almost entirely on Derja
  questions (MRR 0.262 -> 0.508): the LLM translates colloquial words into the legal French and
  Arabic terms the articles use. It slightly lowers French/Arabic MRR, which were already well served.
  Caveat: the same LLM wrote the rewrites; they come from `data/llm_cache.json`, so the numbers are reproducible.

## Fine-tuning the embedder

`training/finetune_embedder.py` on Kaggle T4: 3 epochs, batch 64, lr 2e-5,
MultipleNegativesRankingLoss with one BM25 hard negative per pair, **1.2 minutes of training**
(about 7 minutes for the whole notebook). 2,552 train / 352 val / 499 test pairs from 781 / 103 / 155 articles.
Model: https://huggingface.co/Achrefbouka/mrlawful-e5-small-legal

Synthetic-question retrieval over the whole corpus (`results/finetune.json`):

| split | Acc@1 | Acc@5 | Acc@10 | MRR@10 |
|---|---:|---:|---:|---:|
| val, before -> after | 0.219 -> 0.332 | 0.395 -> 0.537 | 0.472 -> 0.599 | 0.293 -> 0.421 |
| test, before -> after | 0.230 -> 0.313 | 0.409 -> 0.555 | 0.491 -> 0.637 | 0.312 -> 0.418 |

![loss](../results/finetune_loss.png)

Why the gain on the hand-written gold set (+0.07 MRR) is smaller than on synthetic test questions
(+0.11): training questions are LLM-written and share its style; real Derja questions are messier.
More diverse (human) Derja questions would be the next step.

## Relevance threshold (grade_documents)

The cross-encoder's best score per question (full pipeline) on answerable vs not-in-corpus questions:

| threshold | answerable questions kept | not-in-corpus rejected |
|---:|---:|---:|
| -2.0 | 87% | 0/6 |
| **-1.5 (chosen)** | 82% | 1/6 |
| -1.0 | 77% | 3/6 |
| 0.0 | 60% | 5/6 |

-1.5 favors answering: rejected questions get up to 2 rewrite loops, and the LLM's NOT_FOUND
rule plus the grounding check are the next safety nets. Caveat: calibrated on the same 66 questions.

## Generation

`python -m src.eval_generation` -> `results/generation.json`. The answer LLM and the judge are both
`gemini-3.5-flash-lite` (free tier); every call is cached in `data/llm_cache.json`.

**Judge rubric** (fixed prompt in `src/eval_generation.py`):
- *correctness* 1-5: agrees with the gold article and the reference answer (5 = same facts, 3 = partly right, 1 = wrong or missing)
- *faithfulness* 1-5: every claim is supported by the retrieved articles (RAG only)
- *relevance* 1-5: addresses the question asked
- *citation_ok* 0/1: the cited articles really say what the answer attributes to them
- computed, no LLM: *cites_gold* (a gold article is cited), *ROUGE-L* F1 vs the reference answer,
  *abstention* (says "not found" on the 6 not-in-corpus questions)
- An answer of "not found" on an answerable question gets correctness 1 and relevance 1, without a judge call.

| system | correctness | faithfulness | relevance | citation_ok | cites_gold | ROUGE-L | abstention |
|---|---:|---:|---:|---:|---:|---:|---:|
| no RAG (LLM alone) | 2.97 | n/a | 5.00 | 0.17 | 0.00 | 0.22 | 0/6 |
| RAG, base embedder | **3.20** | **5.00** | 3.27 | **0.97** | **0.53** | **0.34** | **6/6** |
| RAG, fine-tuned embedder | **3.37** | **5.00** | **3.40** | **1.00** | **0.57** | **0.34** | **6/6** |

The whole comparison uses the same answer model and the same judge. The fine-tuned row was finished
the day after the others (the free tier allows 500 requests a day); thanks to the cache it needed only 42 new calls.

Answered vs refused, on the 60 answerable questions:

| system | answered | correctness when answering | refused: LLM said NOT_FOUND | refused: grading rejected docs | refused: grounding failed twice |
|---|---:|---:|---:|---:|---:|
| RAG, base | 34 | 4.88 | 14 | 11 | 1 |
| RAG, fine-tuned | 36 | 4.94 | 15 | 9 | 0 |

What the tables say:
- **The LLM alone sounds helpful but is often wrong**: relevance 5.0 (it always answers) but correctness
  2.97, it never cites a correct article, and it "answers" all 6 questions whose answer is not in the texts.
- **RAG is safe and precise when it answers**: correctness 4.88-4.94 / 5 on the questions it answers,
  94% cite the gold article, faithfulness 5.0, and it refuses all 6 out-of-corpus questions.
- **The fine-tuned embedder helps a little end to end**: correctness 3.20 -> 3.37, citation_ok 0.97 -> 1.00,
  2 more questions answered, fewer Derja refusals (22 -> 18). The gain is small, as expected from the
  retrieval gain (MRR +0.05 in the full pipeline), and 2 questions is within noise on a 60-question set.
- **But RAG refuses too often** (24-26 of 60 answerable questions), mostly on Derja. In 15-18 of these
  refusals the gold article *was* among the 5 retrieved, so the answer prompt's NOT_FOUND rule is too
  strict. This, not retrieval, is what holds the average correctness and relevance down.
  Next steps (not done, to avoid tuning on the test set): a looser NOT_FOUND rule in the prompt, a
  threshold tuned on a separate validation set, more Derja training questions.
