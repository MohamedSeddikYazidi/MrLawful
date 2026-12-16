# Evaluation: baseline_no_expand

- Embedding model: `intfloat/multilingual-e5-small`, store `chroma_db`
- Derja query expansion: off; Arabizi transliteration: on
- 60 retrieval questions; article-level metrics (AR and FR versions of an article count as one article)

## Retrieval, overall

| Mode | Recall@1 | Recall@5 | MRR | n |
|---|---:|---:|---:|---:|
| vector | 0.133 | 0.506 | 0.308 | 60 |
| bm25 | 0.217 | 0.331 | 0.265 | 60 |
| hybrid | 0.3 | 0.461 | 0.376 | 60 |

## Retrieval by language

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ar | 0.125 | 0.375 | 0.25 | 0.125 | 0.125 | 0.125 | 0.125 | 0.25 | 0.188 | 8 |
| derja | 0.161 | 0.387 | 0.247 | 0.129 | 0.242 | 0.178 | 0.194 | 0.339 | 0.261 | 31 |
| fr | 0.095 | 0.73 | 0.421 | 0.381 | 0.54 | 0.446 | 0.524 | 0.722 | 0.617 | 21 |

## Retrieval by question type

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cross_lingual | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1 |
| multi_article | 0.333 | 0.611 | 0.667 | 0.667 | 0.278 | 0.667 | 0.667 | 0.556 | 0.667 | 3 |
| simple | 0.137 | 0.529 | 0.309 | 0.196 | 0.333 | 0.244 | 0.275 | 0.461 | 0.354 | 51 |
| version_change | 0.0 | 0.3 | 0.14 | 0.2 | 0.4 | 0.29 | 0.4 | 0.5 | 0.5 | 5 |

## Retrieval by law

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code_statut_personnel | 0.125 | 0.531 | 0.312 | 0.312 | 0.281 | 0.312 | 0.312 | 0.375 | 0.344 | 16 |
| code_travail | 0.0 | 0.389 | 0.197 | 0.067 | 0.222 | 0.124 | 0.2 | 0.344 | 0.263 | 15 |
| constitution_2014 | 0.0 | 0.318 | 0.132 | 0.091 | 0.273 | 0.162 | 0.273 | 0.409 | 0.348 | 11 |
| constitution_2022 | 0.375 | 0.75 | 0.51 | 0.5 | 0.75 | 0.625 | 0.375 | 0.75 | 0.562 | 8 |
| loi_2004_63 | 0.3 | 0.65 | 0.5 | 0.2 | 0.3 | 0.225 | 0.4 | 0.6 | 0.475 | 10 |

## not_in_corpus: RAG answer says "not found"

Not run in this pass (needs the LLM API): see results/abstention.md.
