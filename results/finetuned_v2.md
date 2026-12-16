# Evaluation: finetuned_v2

- Embedding model: `/sessions/rcw-01r77zgzantbakdxwneb71qp/mnt/TN-LAW/models/tn-law-e5-finetuned-v2`, store `chroma_db`
- Derja query expansion: on; Arabizi transliteration: on
- 60 retrieval questions; article-level metrics (AR and FR versions of an article count as one article)

## Retrieval, overall

| Mode | Recall@1 | Recall@5 | MRR | n |
|---|---:|---:|---:|---:|
| vector | 0.2 | 0.589 | 0.387 | 60 |
| bm25 | 0.2 | 0.339 | 0.255 | 60 |
| hybrid | 0.217 | 0.486 | 0.337 | 60 |

## Retrieval by language

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ar | 0.25 | 0.562 | 0.396 | 0.125 | 0.25 | 0.156 | 0.25 | 0.312 | 0.275 | 8 |
| derja | 0.226 | 0.5 | 0.337 | 0.129 | 0.226 | 0.167 | 0.129 | 0.371 | 0.223 | 31 |
| fr | 0.143 | 0.73 | 0.456 | 0.333 | 0.54 | 0.422 | 0.333 | 0.722 | 0.528 | 21 |

## Retrieval by question type

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cross_lingual | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1 |
| multi_article | 0.0 | 0.444 | 0.417 | 0.333 | 0.278 | 0.5 | 0.333 | 0.722 | 0.583 | 3 |
| simple | 0.235 | 0.647 | 0.419 | 0.196 | 0.353 | 0.246 | 0.216 | 0.5 | 0.336 | 51 |
| version_change | 0.0 | 0.2 | 0.117 | 0.2 | 0.3 | 0.25 | 0.2 | 0.3 | 0.267 | 5 |

## Retrieval by law

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code_statut_personnel | 0.188 | 0.594 | 0.385 | 0.312 | 0.344 | 0.328 | 0.375 | 0.406 | 0.388 | 16 |
| code_travail | 0.267 | 0.556 | 0.45 | 0.0 | 0.222 | 0.091 | 0.0 | 0.511 | 0.222 | 15 |
| constitution_2014 | 0.091 | 0.364 | 0.22 | 0.091 | 0.227 | 0.144 | 0.091 | 0.227 | 0.167 | 11 |
| constitution_2022 | 0.125 | 0.875 | 0.358 | 0.5 | 0.75 | 0.604 | 0.375 | 0.75 | 0.562 | 8 |
| loi_2004_63 | 0.3 | 0.65 | 0.5 | 0.2 | 0.3 | 0.225 | 0.3 | 0.65 | 0.433 | 10 |

## not_in_corpus: RAG answer says "not found"

Not run in this pass (needs the LLM API): see results/abstention.md.
