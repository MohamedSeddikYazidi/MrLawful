# Evaluation: finetuned_v2_no_expand

- Embedding model: `/sessions/rcw-01r77zgzantbakdxwneb71qp/mnt/TN-LAW/models/tn-law-e5-finetuned-v2`, store `chroma_db`
- Derja query expansion: off; Arabizi transliteration: on
- 60 retrieval questions; article-level metrics (AR and FR versions of an article count as one article)

## Retrieval, overall

| Mode | Recall@1 | Recall@5 | MRR | n |
|---|---:|---:|---:|---:|
| vector | 0.183 | 0.583 | 0.381 | 60 |
| bm25 | 0.217 | 0.331 | 0.265 | 60 |
| hybrid | 0.2 | 0.528 | 0.337 | 60 |

## Retrieval by language

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ar | 0.25 | 0.625 | 0.417 | 0.125 | 0.125 | 0.125 | 0.125 | 0.312 | 0.181 | 8 |
| derja | 0.194 | 0.484 | 0.328 | 0.129 | 0.242 | 0.178 | 0.129 | 0.452 | 0.248 | 31 |
| fr | 0.143 | 0.714 | 0.444 | 0.381 | 0.54 | 0.446 | 0.333 | 0.722 | 0.528 | 21 |

## Retrieval by question type

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cross_lingual | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1 |
| multi_article | 0.0 | 0.333 | 0.333 | 0.667 | 0.278 | 0.667 | 0.333 | 0.722 | 0.583 | 3 |
| simple | 0.216 | 0.637 | 0.413 | 0.196 | 0.333 | 0.244 | 0.196 | 0.539 | 0.331 | 51 |
| version_change | 0.0 | 0.3 | 0.15 | 0.2 | 0.4 | 0.29 | 0.2 | 0.4 | 0.317 | 5 |

## Retrieval by law

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code_statut_personnel | 0.188 | 0.594 | 0.385 | 0.312 | 0.281 | 0.312 | 0.312 | 0.469 | 0.361 | 16 |
| code_travail | 0.2 | 0.433 | 0.367 | 0.067 | 0.222 | 0.124 | 0.0 | 0.444 | 0.206 | 15 |
| constitution_2014 | 0.091 | 0.5 | 0.265 | 0.091 | 0.273 | 0.162 | 0.091 | 0.455 | 0.235 | 11 |
| constitution_2022 | 0.125 | 0.875 | 0.406 | 0.5 | 0.75 | 0.625 | 0.375 | 0.75 | 0.562 | 8 |
| loi_2004_63 | 0.3 | 0.65 | 0.5 | 0.2 | 0.3 | 0.225 | 0.3 | 0.65 | 0.428 | 10 |

## not_in_corpus: RAG answer says "not found"

Not run in this pass (needs the LLM API): see results/abstention.md.
