# Citizens Derja: Tunisian law assistant in Tunisian dialect

AI Engineering project (2nd project for the course, sibling of the HR CV Assistant). A citizen asks a
question about their rights in **French, Arabic or Tunisian Derja** (Arabic script, or Arabizi like
`nejem nekhdem bla contrat?`); the system retrieves the relevant **articles** from five official bilingual
(AR/FR) texts with hybrid search, and answers **in the same language**, in simple words, with
`[code, art. N]` citations, the authentic Arabic article and its French *traduction informative*.

| law_id | Text | In force |
|---|---|---|
| `constitution_2014` | دستور 2014 / Constitution 2014 | no (comparison only) |
| `constitution_2022` | دستور 2022 / Constitution 2022 | yes |
| `code_travail` | مجلة الشغل / Code du travail | yes |
| `code_statut_personnel` | مجلة الأحوال الشخصية / Code du statut personnel | yes |
| `loi_2004_63` | القانون الأساسي 2004-63 / Loi organique 2004-63 (données personnelles) | yes |

## Course requirements → where to find them

| Requirement | Implementation |
|---|---|
| Ingestion pipeline with metadata and updates | `src/ingestion/`: `parser.py` (PyMuPDF, flags pages with no text layer → OCR) → `arabic_normalize.py` (search-only normalization; original text kept for display) → `splitter.py` (`Article N` / `الفصل N`, premier/الأول, bis/مكرر, hierarchy as `chapter`) → `aligner.py` (AR↔FR by code + number) → `indexer.py` (one chunk = one article, Chroma + BM25 per language). Re-ingesting a code replaces it. |
| RAG evaluated with Recall@k and MRR | `src/retrieval/hybrid.py` (BM25 + e5 + RRF, Derja query expansion, filters code / language / version, AR+FR merged by `aligned_id`), `src/rag/language.py` (fr / ar / derja_ar / derja_latn), `src/rag/answer.py`, `src/evaluation/run_eval.py` → `results/*.md` (overall, by language, by question type, by law; ablation `--no-expand`) |
| One fine-tuning experiment vs baseline | `scripts/build_finetune_pairs.py` → `data/finetune/pairs.jsonl` (5,774 pairs; every evaluation article held out + leakage check) → `scripts/kaggle_retrain.py` / `run_retrain.bat` (Kaggle GPU, `finetune/kaggle_kernel_v2/`) → `models/tn-law-e5-finetuned-v2`. Results: `results/comparison.md`, `results/bootstrap.md`, report §8 |
| MCP server with ≥ 2 tools | `src/mcp_server/server.py`: `list_laws`, `search_law`, `get_article`, `compare_constitutions`, `ask_in_derja` |
| ≥ 50 evaluation questions | `data/evaluation/questions.json`: **66 questions** (60 scored + 6 not_in_corpus; 21 FR, 8 AR, 17 Derja Arabic script, 14 Arabizi among the scored), every gold article checked in the article text. Edit with `streamlit run scripts/question_editor.py`, check with `python -m src.evaluation.questions validate` |

**What makes it different from the HR project:** the query language (Derja / Arabizi) is not the
document language (MSA legal Arabic + French). The project measures how much that gap costs and
what closes it: lexicon expansion, cross-lingual retrieval over AR+FR, and fine-tuning on Derja questions.

## Results at a glance

| Retrieval (60 questions) | MRR | Recall@5 |
|---|---:|---:|
| hybrid, base model (app default) | 0.358 | 0.444 |
| hybrid, without Arabizi transliteration | 0.291 | 0.378 |
| vector, base model | 0.327 | 0.528 |
| vector, fine-tuned v2 | 0.387 | 0.589 |

Arabizi questions: MRR 0.000 → 0.286 with `src/retrieval/arabizi.py` (significant, see `results/bootstrap.md`).
Full write-up: [`report/report.md`](report/report.md).

## Run the web app

Double-click **`run_app.bat`** (Windows): it starts the FastAPI backend (`src/api/main.py`) and opens the
React app (`frontend/`) at http://localhost:8000. Tabs: ask a question (FR / AR / Derja / Arabizi, answer with
clickable citations), search, compare the 2014 and 2022 constitutions, read an article. `run_project.bat` is the
terminal chat; `run_mcp.bat` the MCP server for Claude Desktop.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -c requirements-lock.txt --only-binary=:all:
copy .env.example .env      # add GROQ_API_KEY (or GEMINI_API_KEY, or use Ollama)
```

`requirements-lock.txt` pins the versions tested on Python 3.14 (Windows). Without it pip may pick a numpy
that has no 3.14 wheel and try to compile it (fails without a C compiler). All commands below assume the
venv is active (`.venv\Scripts\activate`), or call `.venv\Scripts\python.exe` directly.

Put the PDFs here (text-layer PDFs; scanned ones need OCR first):

```
data/raw/constitution_2014/ar.pdf   fr.pdf
data/raw/constitution_2022/ar.pdf   fr.pdf
data/raw/code_travail/ar.pdf        fr.pdf
data/raw/code_statut_personnel/ar.pdf  fr.pdf
data/raw/loi_2004_63/ar.pdf         fr.pdf
```

## Run

```bash
python scripts/ingest_all.py                      # all codes in data/raw/, both languages; prints the summary
python scripts/ingest_all.py --code code_travail  # update (replace) one code
python -m src.rag.cli "nejem nekhdem bla contrat?"                 # answer in Arabizi Derja
python -m src.rag.cli "مرتي تنجم تطلب الطلاق؟"                       # answer in Derja (Arabic script)
python -m src.rag.cli "Combien de jours de congé payé par an ?" --code code_travail
python -m src.rag.cli --retrieve-only --lang ar --version 2024-01-01 "قداش نهار كونجي في العام؟"

streamlit run scripts/question_editor.py                          # write questions by hand, per article
python -m src.evaluation.questions validate                       # every article_id exists, types consistent
python scripts/generate_questions.py --purpose eval --per-law 14   # → questions_draft.json, review by hand
python -m src.evaluation.run_eval --run_name baseline
python -m src.evaluation.run_eval --run_name no_expansion --no-expand

python scripts/build_finetune_pairs.py --llm-articles 20  # try the LLM prompt on 20 articles first
python scripts/build_finetune_pairs.py                    # all sources → data/finetune/pairs.jsonl + leakage check
python scripts/build_finetune_pairs.py --check-only       # re-check after editing questions.json
:: Kaggle: upload pairs.jsonl as a dataset, run finetune/train_kaggle.ipynb (GPU), download tn-law-e5-finetuned.zip
:: unzip it into models/tn-law-e5-finetuned   (local CPU alternative: python finetune/train_e5.py)
set EMBEDDING_MODEL=models/tn-law-e5-finetuned
set CHROMA_DIR=data/chroma_ft
set BM25_DIR=data/bm25_ft
python scripts/ingest_all.py
python -m src.evaluation.run_eval --run_name finetuned

python -m src.mcp_server.server                   # MCP (stdio), or run_mcp.bat
pytest
```

## Citizen answers (`python -m src.rag.cli "<question>"`)

1. **Language**: `src/rag/language.py` labels the question `fr`, `ar` (MSA), `derja_ar`, `derja_latn`
   (or `en`) with marker words and Arabizi digits (3/5/7/9); the answer uses the same language
   (`--answer-lang` overrides).
2. **Retrieval** (cross-lingual): the question searches both the Arabic and the French articles
   (BM25 + `intfloat/multilingual-e5-small`, 4 rankings fused with RRF). Filters: `--code` (repeatable),
   `--lang ar|fr` (article language searched), `--version` (exact `version_date`). The AR and FR versions
   of an article are merged by `aligned_id` into one result, and the missing twin is fetched so both
   versions can be shown.
3. **Answer**: simple, non-technical words; every claim ends with `[code, art. N]`. Citations that were
   not retrieved (`unsupported_citations`) and factual sentences without a citation (`uncited_sentences`)
   are reported on stderr.
4. **Sources**: each cited article is shown with the **authentic Arabic text first**, then the French
   version labelled **"Traduction informative"**.
5. **Not found**: if the articles do not answer, the LLM returns `NOT_FOUND` and the CLI prints the fixed
   message ("Not found in these texts." / "Je n'ai pas trouvé la réponse dans ces textes." /
   "ما لقيتش الجواب في النصوص هاذي." …).
6. **Disclaimer**, always last, in the answer language: *"Information only, not legal advice. Check the
   official JORT text or consult a lawyer."*

## Ingestion checks to do on the real PDFs

1. The `ingest_all.py` summary shows, per code and language, `articles`, `first`, `last`, duplicates and
   pages needing OCR: compare with the known article count of each text (gaps or duplicates mean the heading
   regex missed a format, see `src/ingestion/splitter.py`). Scanned pages are skipped until OCR'd.
2. The alignment section lists article numbers missing in AR or FR; a low rate usually means one side's
   headings were not detected. Open `data/processed/<code>.ar.json`: Arabic must read in the right order
   (the parser auto-reverses visually ordered PDFs, but check).
3. Fill `version_date` and `source_url` (per language) for each text in `data/laws.json`; they go into every chunk's metadata.
4. The code du travail has many amended articles (`(nouveau)`, `(نقح)`, `مكرر`): spot-check them.

## Responsible use

General legal information, **not legal advice**: every answer ends with a disclaimer ("check the official JORT text or consult a lawyer") and cites the
articles it uses; citations not in the retrieved context are flagged (`unsupported_citations`). Answers about the 2014
constitution say it is no longer in force. Texts change: record the version/date of each PDF in `data/laws.json`.

## Fine-tuning data (`scripts/build_finetune_pairs.py`)

| source | query → positive |
|---|---|
| `parallel_ar_fr`, `parallel_fr_ar` | Arabic article → French article, and back |
| `heading` | "Code du travail : Du contrat de travail" → an article of that chapter (≤ 3 per heading), same language |
| `citizen_fr`, `citizen_ar`, `citizen_derja_ar`, `citizen_derja_latn` | LLM citizen question (everyday words, no jargon) → FR article for French, AR article otherwise. Answers cached in `data/finetune/citizen_questions.jsonl`, so a stopped run resumes |
| `ptcc` | PTCC derja explanation → MSA article of the 2014 constitution ([AMR-KELEG/PTCC](https://huggingface.co/datasets/AMR-KELEG/PTCC), MIT, `data/external/ptcc/`). Until the 2014 constitution is ingested, PTCC's OCR'd MSA text is the positive |

Hard negative = another article of the same code ranked in BM25's top 3 for the query. Every article
in `data/evaluation/questions.json` (verified or not) is excluded everywhere; the leakage check fails the
run if a held-out article id, article text or question appears. **Re-run the builder after adding
evaluation questions**, otherwise newly held-out articles stay in the training data.

#   T N - L A W -  
 