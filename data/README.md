# Data, sources and licenses

| file | content | origin |
|---|---|---|
| `corpus/articles.jsonl` | 1,934 article texts (1,039 articles x Arabic/French) with `article_id`, `law_id`, `article_no`, `lang`, `chapter`, `source_url` | extracted from public PDFs (URLs per text in `corpus/laws.json`) by the v1 pipeline (tag `v1-original`), exported from its index |
| `corpus/laws.json` | titles, version dates, source URLs and notes of the 5 texts | hand-written |
| `eval/questions.json` | 66 hand-checked questions (60 answerable + 6 not in the corpus) with their gold articles | hand-written, gold article checked in the article text |
| `eval/gold.json` | the same questions + a reference answer drafted by the LLM from the gold article only | `python -m src.build_gold` |
| `finetune/synthetic_questions.jsonl` | 4 citizen questions per article (FR, AR, Derja Arabic script, Arabizi) for 881 articles | LLM-generated (cached; `python -m training.make_pairs --generate N` adds more) |
| `finetune/pairs/*.jsonl`, `splits.json` | train/val/test pairs, split **by article** | `python -m training.make_pairs` |
| `llm_cache.json` | every LLM answer used for the reported results | `src/llm.py` |

**Licenses.** The legal texts are official Tunisian legislation (constitutions, codes, organic
law). Official legislative texts are public documents and generally not protected by copyright; the
French versions are informative translations published with the official journal or by the
listed sites. They are reproduced here for education and research. The questions, splits and
synthetic data are part of this project (the repository has no license file yet: add one to set terms).
The base embedder `intfloat/multilingual-e5-small` is MIT-licensed, so the fine-tuned model is published as MIT. Not legal advice: check the official JORT text.
