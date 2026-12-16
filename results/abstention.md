# Evaluation: abstention

- Embedding model: `intfloat/multilingual-e5-small`, store `chroma_db`
- Derja query expansion: on; Arabizi transliteration: on
- 60 retrieval questions; article-level metrics (AR and FR versions of an article count as one article)

## Retrieval, overall

| Mode | Recall@1 | Recall@5 | MRR | n |
|---|---:|---:|---:|---:|
| hybrid | 0.217 | 0.436 | 0.297 | 60 |

## Retrieval by language

| Group | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|
| ar | 0.125 | 0.25 | 0.167 | 8 |
| derja | 0.161 | 0.306 | 0.211 | 31 |
| fr | 0.333 | 0.698 | 0.473 | 21 |

## Retrieval by question type

| Group | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|
| cross_lingual | 0.0 | 0.0 | 0.0 | 1 |
| multi_article | 0.333 | 0.389 | 0.4 | 3 |
| simple | 0.196 | 0.451 | 0.286 | 51 |
| version_change | 0.4 | 0.4 | 0.4 | 5 |

## Retrieval by law

| Group | hybrid Recall@1 | hybrid Recall@5 | hybrid MRR | n |
|---|---:|---:|---:|---:|
| code_statut_personnel | 0.062 | 0.281 | 0.132 | 16 |
| code_travail | 0.2 | 0.444 | 0.299 | 15 |
| constitution_2014 | 0.273 | 0.273 | 0.273 | 11 |
| constitution_2022 | 0.375 | 0.75 | 0.525 | 8 |
| loi_2004_63 | 0.3 | 0.6 | 0.4 | 10 |

## not_in_corpus: RAG answer says "not found"

Full pipeline (hybrid retrieval + LLM). Correct = the answer is the localized "not found" message.

| Group | not_found_rate | n | errors |
|---|---:|---:|---:|
| overall | 1.0 | 6 | 0 |
| ar | 1.0 | 1 | 0 |
| derja | 1.0 | 3 | 0 |
| fr | 1.0 | 2 | 0 |
