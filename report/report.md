# Citizens Derja: a Tunisian law assistant for questions in Derja, Arabic and French

AI Engineering project 2. A citizen asks about their rights in **Tunisian Derja** (Arabic script or Arabizi such as
`nejem nekhdem bla contrat?`), **Modern Standard Arabic** or **French**. The system retrieves the relevant articles from
five official bilingual texts with hybrid search, and answers in the same language, in simple words, citing
`[code, art. N]`, showing the authentic Arabic article first and the French *traduction informative*, and ending
with a "not legal advice" disclaimer.

## 1. Summary

- **Corpus:** 5 texts × 2 languages, **1,934 articles** indexed (one chunk = one article).
- **Evaluation:** **66 questions** (60 with gold articles + 6 not-in-corpus), 34 of them in Derja (17 Arabic script, 14 Arabizi among the scored ones).
- **Best retrieval:** hybrid (BM25 + e5, RRF) with the base model: **MRR 0.358, Recall@5 0.444**; French questions reach MRR 0.617.
- **Arabizi transliteration is the clearest win:** Arabizi questions went from **MRR 0.000 to 0.286** (hybrid). Overall MRR +0.067, 95% CI [+0.017, +0.133]. It never made a question worse.
- **Fine-tuning** (3 epochs, 5,774 pairs, evaluation articles held out) improved **vector** search (MRR 0.327 → 0.387, Arabic 0.281 → 0.396, Derja 0.260 → 0.337), but the gain is **not significant** on 60 questions (CI [−0.025, +0.147]), and **hybrid** search did not change (0.358 → 0.337, CI [−0.073, +0.024]). The base model stays in the app.
- **The Derja lexicon expansion** has no significant effect (hybrid MRR 0.358 with vs 0.376 without, CI [−0.021, +0.061]).

## 2. Architecture

```mermaid
flowchart LR
  PDF[PDF / text, AR + FR] --> P[parser.py<br/>text layer, OCR flag]
  P --> N[arabic_normalize.py<br/>search-only normalization]
  N --> S[splitter.py<br/>Article N / الفصل N, bis/مكرر]
  S --> A[aligner.py<br/>AR ↔ FR by code + number]
  A --> I[indexer.py<br/>Chroma per language + BM25 per language]
  Q[Citizen question] --> L[language.py<br/>fr / ar / derja_ar / derja_latn]
  L --> T[arabizi.py<br/>Arabizi → Arabic script]
  T --> X[derja.py<br/>lexicon expansion]
  X --> H[hybrid.py<br/>BM25 + e5 per language, RRF,<br/>AR+FR merged by aligned_id]
  I --> H
  H --> R[answer.py<br/>LLM answer, same language,<br/>citations + disclaimer]
  H --> M[MCP server<br/>5 tools]
```

## 3. Data

| law_id | Text | In force | Articles AR / FR | AR aligned to FR |
|---|---|---|---:|---:|
| `constitution_2014` | Constitution 2014 | no (comparison) | 147 / 149 | 100% |
| `constitution_2022` | Constitution 2022 | yes | 140 / 142 | 100% |
| `code_travail` | مجلة الشغل / Code du travail | yes | 419 / 308 | 72% |
| `code_statut_personnel` | مجلة الأحوال الشخصية / Code du statut personnel | yes | 206 / 216 | 100% |
| `loi_2004_63` | Loi organique 2004-63 (personal data) | yes | 102 / 105 | 100% |

Sources and versions are recorded in `data/laws.json`. Under Law 93-64 only the Arabic text published in the JORT is
authentic, so answers show the Arabic article first and label the French one as a translation.

**Known limits of the sources** (from `data/laws.json`):
- The Arabic **Code du statut personnel** is an **old consolidation**: art. 5 (marriage age) and art. 153 (majority)
  predate the 2007 and 2010 reforms, while the French version is up to date. An answer that cites the Arabic version of
  these articles can be outdated.
- The Arabic **Code du travail** is the 2004 official edition (later amendments missing); the French one is from 2010.
  The two editions split articles differently (e.g. FR `14 bis` is inside AR `14`), which explains the 72% alignment.
- PTCC (Parallel Tunisian Constitution Corpus, MIT) provides Derja ↔ MSA versions of 2014 constitution articles.

## 4. Ingestion and updates

`scripts/ingest_all.py` runs parse → normalize → split → align → index for every code and language. Re-ingesting
one code (`--code code_travail`) deletes its old chunks and inserts the new ones, so updates never duplicate.
Original text is kept for display; normalized text (alef/yaa/ta marbuta unification, no diacritics or tatweel,
Arabic-Indic digits → 0-9) is used for BM25 and embeddings, and queries go through the same function.

## 5. Retrieval

Per language (AR, FR): e5 vector search and BM25, fused with reciprocal rank fusion; the Arabic and French versions
of an article are merged through `aligned_id`, so a question in any language can be answered from either version.

Query preparation, in order (each step can be switched off for ablations):
1. **Language detection** (`src/rag/language.py`, rule-based): fr / ar / derja_ar / derja_latn. On the 878 generated
   Arabizi questions it detects 874 (99.5%) as Arabizi, and it never mistakes the 880 French ones for Arabizi.
2. **Arabizi → Arabic script** (`src/retrieval/arabizi.py`, new): 356 frequent Derja and legal words (1,353 Latin spellings,
   since Arabizi has no standard orthography), plus character rules (3=ع 7=ح 9=ق 5=خ, ch/kh/gh, glued article
   `fel`/`lel`/`ech-`, final -a → ة except after pronoun suffixes). Example:
   `9adech men nhar 3otla 3andi fel 3am?` → `قداش من نهار عطلة عندي في العام?`
3. **Derja lexicon expansion** (`src/retrieval/derja.py`): adds legal MSA/French equivalents (`باترون` → `مؤجر`, `employeur`).

## 6. Evaluation set

`data/evaluation/questions.json`: **66 questions**, written for this evaluation (not copied from the training questions).
Each gold article was checked by reading the article text; the set was drafted with AI assistance and is reviewed by
the author in `scripts/question_editor.py`.

| | fr | ar | derja (Arabic script) | derja (Arabizi) | total |
|---|---:|---:|---:|---:|---:|
| scored questions | 21 | 8 | 17 | 14 | 60 |

Types: 51 simple, 5 version_change (2014 vs 2022, gold = both articles), 3 multi_article, 1 cross_lingual, plus 6
not_in_corpus (adoption, traffic fine, rent tax, theft penalty, SMIG amount, passport). Laws: 16 Code du statut
personnel, 15 Code du travail, 11 Constitution 2014 (incl. version changes), 10 Loi 2004-63, 8 Constitution 2022.

Metrics are article-level: a result counts as correct if either language version of the article is gold
(`src/evaluation/run_eval.py`). Recall@1, Recall@5 and MRR over the top 5.

## 7. Results (base model `intfloat/multilingual-e5-small`)

| Mode | Recall@1 | Recall@5 | MRR |
|---|---:|---:|---:|
| vector | 0.167 | 0.528 | 0.327 |
| BM25 | 0.200 | 0.339 | 0.255 |
| **hybrid** | **0.300** | 0.444 | **0.358** |

MRR by question style (hybrid): French **0.617**, Arabic 0.250, Derja Arabizi 0.286, Derja Arabic script 0.149.
The gap between French and Derja is the central problem of the project: the documents are legal MSA and French,
the questions are colloquial.

**Ablations** (`results/comparison.md`, `results/bootstrap.md`; paired bootstrap, 10,000 resamples, seed 0):

| Change | Mode | MRR | Δ MRR | 95% CI | better / worse |
|---|---|---|---:|---|---|
| without → with Arabizi transliteration | hybrid | 0.291 → 0.358 | **+0.067** | **[+0.017, +0.133]** | 4 / 0 |
| without → with Arabizi transliteration | vector | 0.266 → 0.327 | **+0.062** | **[+0.012, +0.125]** | 5 / 0 |
| with → without lexicon expansion | hybrid | 0.358 → 0.376 | +0.018 | [−0.021, +0.061] | 4 / 3 |
| with → without lexicon expansion | vector | 0.327 → 0.308 | −0.019 | [−0.056, +0.010] | 2 / 4 |

Transliteration is the only significant change: Arabizi questions go from MRR **0.000** (the e5 model has seen almost
no Arabizi) to **0.286**, slightly above Derja in Arabic script. Lexicon expansion helps vector search a little and
BM25/hybrid slightly hurts, but neither is significant on 60 questions.

## 8. Fine-tuning

**Data** (`scripts/build_finetune_pairs.py` → `data/finetune/pairs.jsonl`, 5,774 pairs):

| Source | Pairs |
|---|---:|
| AR ↔ FR parallel articles (both directions) | 1,674 |
| LLM citizen questions: simple FR / simple AR / Derja Arabic script / Arabizi | 835–837 each (3,342) |
| chapter heading → article | 621 |
| PTCC Derja → MSA (2014 constitution) | 137 |

Each pair has a BM25 hard negative from the same code. **Leakage control:** every article of the 66 evaluation
questions (61 articles, including one whose text is identical to a held-out article) is removed from positives,
negatives and BM25 candidates; the built-in check verifies that no held-out id, article text or question text appears.

**Training** (Kaggle T4, `finetune/kaggle_kernel_v2/train_kaggle_v2.ipynb`, launched by `scripts/kaggle_retrain.py`):
multilingual-e5-small, CachedMultipleNegativesRankingLoss (= MNRL with GradCache), 3 epochs, lr 1e-5, batch 32,
NO_DUPLICATES batches, 13 minutes.

**Dev check inside the notebook** (5% of articles held out, synthetic citizen questions, MRR@10):

| Style | before | after |
|---|---:|---:|
| French | 0.339 | 0.545 |
| Arabic | 0.532 | 0.515 |
| Derja Arabic script | 0.286 | 0.410 |
| Arabizi | 0.031 | 0.116 |
| all | 0.313 | 0.414 |

**Real evaluation (66-question set):**

| Mode | base MRR | fine-tuned MRR | Δ | 95% CI |
|---|---:|---:|---:|---|
| vector | 0.327 | **0.387** | +0.059 | [−0.025, +0.147] (15 better, 9 worse) |
| hybrid | **0.358** | 0.337 | −0.021 | [−0.073, +0.024] (7 better, 6 worse) |

Vector MRR by style, base → fine-tuned: Arabic 0.281 → 0.396, Derja 0.260 → 0.337, French 0.444 → 0.456.

**Interpretation.** Fine-tuning moves the embeddings in the right direction, most for Arabic and Derja in Arabic
script, which is what the citizen questions trained. But on 60 questions the vector gain is within noise, and in the
hybrid system BM25 already supplies what the better embeddings add, so the fused ranking does not improve (French
questions even lose 0.09 in hybrid). With transliteration in front, Arabizi no longer depends on the embedder learning
Arabizi, which is why the fine-tuned model's Arabizi gain does not carry over (hybrid Arabizi 0.286 → 0.238).
Decision: the app keeps the base model; the fine-tuned model is available with `EMBEDDING_MODEL=models/tn-law-e5-finetuned-v2`.

An earlier fine-tuning run (before the 66-question set existed) was discarded because its training data
contained articles that are now evaluation answers.

## 9. MCP server

`src/mcp_server/server.py` (FastMCP, stdio; `run_mcp.bat` for Claude Desktop): `list_laws`, `search_law`,
`get_article`, `compare_constitutions` (2014 vs 2022 on a topic), `ask_in_derja` (full answer with citations).

## 10. Limitations

- **Small evaluation:** 60 scored questions; confidence intervals are wide (±0.05–0.09 MRR). One cross_lingual question.
- **Labels by one person, with AI assistance;** another reader may accept additional relevant articles.
- **Outdated Arabic sources** for the Code du statut personnel (marriage age, majority) and the Code du travail (2004).
- **Alignment of the Code du travail is 72%**: some `bis`/`ter` articles exist only in one language.
- **Transliteration word list** was partly built from the generated Arabizi questions, so its dev-set gain is optimistic;
  the 14 Arabizi evaluation questions were written separately and are the fairer test.
- **The not-found behaviour depends on the LLM** (see `results/abstention.md`).
- Only five texts: most citizen questions (tax, traffic, rent, penal law) are out of scope and must be answered "not found".

## 11. Responsible use

Information only, not legal advice: every answer ends with a disclaimer and points to the official JORT and a lawyer.
The Arabic text is shown first because it is the authentic one. The system answers only from retrieved articles and
says "not found" otherwise; outdated sources are documented above. No personal data is collected; questions are not
stored.

## 12. Reproducing

```bash
python scripts/ingest_all.py
python -m src.evaluation.run_eval --run_name baseline            # + --no-expand / --no-translit for ablations
python scripts/build_finetune_pairs.py --llm-articles 0          # cached LLM questions, leakage check
python scripts/kaggle_retrain.py                                 # or run_retrain.bat
python scripts/compare_runs.py baseline finetuned_v2 baseline_no_translit baseline_no_expand
python scripts/bootstrap_ci.py baseline finetuned_v2 --mode hybrid
```

The numbers in this report were computed with the same retrieval and evaluation code, using a NumPy implementation of
the e5 forward pass whose embeddings match sentence-transformers (cosine ≥ 0.9999999 on 630 stored vectors).
