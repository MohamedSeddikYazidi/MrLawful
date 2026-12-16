# Evaluation: baseline

- Embedding model: `intfloat/multilingual-e5-small`, store `chroma_db`
- Derja query expansion: on; Arabizi transliteration: on
- 60 retrieval questions; article-level metrics (AR and FR versions of an article count as one article)

## Retrieval, overall

| Mode | Recall@1 | Recall@5 | MRR | n |
|---|---:|---:|---:|---:|
| vector | 0.167 | 0.528 | 0.327 | 60 |
| bm25 | 0.2 | 0.339 | 0.255 | 60 |
| hybrid | 0.3 | 0.444 | 0.358 | 60 |

## Retrieval by language

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ar | 0.125 | 0.5 | 0.281 | 0.125 | 0.25 | 0.156 | 0.25 | 0.25 | 0.25 | 8 |
| derja | 0.194 | 0.387 | 0.26 | 0.129 | 0.226 | 0.167 | 0.161 | 0.306 | 0.211 | 31 |
| fr | 0.143 | 0.746 | 0.444 | 0.333 | 0.54 | 0.422 | 0.524 | 0.722 | 0.617 | 21 |

## Retrieval by question type

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cross_lingual | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1 |
| multi_article | 0.333 | 0.722 | 0.667 | 0.333 | 0.278 | 0.5 | 0.667 | 0.556 | 0.667 | 3 |
| simple | 0.176 | 0.559 | 0.336 | 0.196 | 0.353 | 0.246 | 0.275 | 0.451 | 0.343 | 51 |
| version_change | 0.0 | 0.2 | 0.1 | 0.2 | 0.3 | 0.25 | 0.4 | 0.4 | 0.4 | 5 |

## Retrieval by law

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code_statut_personnel | 0.125 | 0.469 | 0.292 | 0.312 | 0.344 | 0.328 | 0.375 | 0.375 | 0.375 | 16 |
| code_travail | 0.133 | 0.444 | 0.28 | 0.0 | 0.222 | 0.091 | 0.2 | 0.444 | 0.299 | 15 |
| constitution_2014 | 0.0 | 0.273 | 0.114 | 0.091 | 0.227 | 0.144 | 0.273 | 0.273 | 0.273 | 11 |
| constitution_2022 | 0.375 | 0.875 | 0.542 | 0.5 | 0.75 | 0.604 | 0.375 | 0.625 | 0.5 | 8 |
| loi_2004_63 | 0.3 | 0.75 | 0.52 | 0.2 | 0.3 | 0.225 | 0.3 | 0.6 | 0.4 | 10 |

## not_in_corpus: RAG answer says "not found"

Not run in this pass (needs the LLM API): see results/abstention.md.
