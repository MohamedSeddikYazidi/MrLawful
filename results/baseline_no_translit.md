# Evaluation: baseline_no_translit

- Embedding model: `intfloat/multilingual-e5-small`, store `chroma_db`
- Derja query expansion: on; Arabizi transliteration: off
- 60 retrieval questions; article-level metrics (AR and FR versions of an article count as one article)

## Retrieval, overall

| Mode | Recall@1 | Recall@5 | MRR | n |
|---|---:|---:|---:|---:|
| vector | 0.117 | 0.444 | 0.266 | 60 |
| bm25 | 0.15 | 0.272 | 0.199 | 60 |
| hybrid | 0.233 | 0.378 | 0.291 | 60 |

## Retrieval by language

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ar | 0.125 | 0.5 | 0.281 | 0.125 | 0.25 | 0.156 | 0.25 | 0.25 | 0.25 | 8 |
| derja | 0.097 | 0.226 | 0.141 | 0.032 | 0.097 | 0.059 | 0.032 | 0.177 | 0.082 | 31 |
| fr | 0.143 | 0.746 | 0.444 | 0.333 | 0.54 | 0.422 | 0.524 | 0.722 | 0.617 | 21 |

## Retrieval by question type

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cross_lingual | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1 |
| multi_article | 0.333 | 0.722 | 0.667 | 0.333 | 0.278 | 0.5 | 0.667 | 0.556 | 0.667 | 3 |
| simple | 0.118 | 0.461 | 0.264 | 0.137 | 0.275 | 0.18 | 0.196 | 0.373 | 0.264 | 51 |
| version_change | 0.0 | 0.2 | 0.1 | 0.2 | 0.3 | 0.25 | 0.4 | 0.4 | 0.4 | 5 |

## Retrieval by law

| Group | vector Recall@1 | vector Recall@5 | vector MRR | bm25 Recall@1 | bm25 Recall@5 | bm25 MRR | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code_statut_personnel | 0.062 | 0.406 | 0.229 | 0.25 | 0.281 | 0.266 | 0.312 | 0.312 | 0.312 | 16 |
| code_travail | 0.133 | 0.378 | 0.247 | 0.0 | 0.156 | 0.069 | 0.133 | 0.378 | 0.232 | 15 |
| constitution_2014 | 0.0 | 0.273 | 0.114 | 0.091 | 0.227 | 0.144 | 0.273 | 0.273 | 0.273 | 11 |
| constitution_2022 | 0.25 | 0.75 | 0.417 | 0.375 | 0.625 | 0.479 | 0.25 | 0.5 | 0.375 | 8 |
| loi_2004_63 | 0.2 | 0.55 | 0.4 | 0.1 | 0.2 | 0.125 | 0.2 | 0.5 | 0.3 | 10 |

## not_in_corpus: RAG answer says "not found"

Not run in this pass (needs the LLM API): see results/abstention.md.
