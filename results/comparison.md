# Retrieval comparison

Article-level metrics on the verified questions (60 with gold articles). MRR = mean reciprocal rank of the first correct article (top 5).

## hybrid

| Run | Recall@1 | Recall@5 | MRR |
|---|---:|---:|---:|
| baseline | 0.3 | 0.444 | 0.358 |
| finetuned_v2 | 0.217 | 0.486 | 0.337 |
| baseline_no_translit | 0.233 | 0.378 | 0.291 |
| baseline_no_expand | 0.3 | 0.461 | 0.376 |
| finetuned_v2_no_expand | 0.2 | 0.528 | 0.337 |

## vector

| Run | Recall@1 | Recall@5 | MRR |
|---|---:|---:|---:|
| baseline | 0.167 | 0.528 | 0.327 |
| finetuned_v2 | 0.2 | 0.589 | 0.387 |
| baseline_no_translit | 0.117 | 0.444 | 0.266 |
| baseline_no_expand | 0.133 | 0.506 | 0.308 |
| finetuned_v2_no_expand | 0.183 | 0.583 | 0.381 |

## bm25

| Run | Recall@1 | Recall@5 | MRR |
|---|---:|---:|---:|
| baseline | 0.2 | 0.339 | 0.255 |
| finetuned_v2 | 0.2 | 0.339 | 0.255 |
| baseline_no_translit | 0.15 | 0.272 | 0.199 |
| baseline_no_expand | 0.217 | 0.331 | 0.265 |
| finetuned_v2_no_expand | 0.217 | 0.331 | 0.265 |

## MRR by question style (hybrid)

| Style | n | baseline | finetuned_v2 | baseline_no_translit | baseline_no_expand | finetuned_v2_no_expand |
|---|---:|---:|---:|---:|---:|---:|
| ar | 8 | 0.25 | 0.275 | 0.25 | 0.188 | 0.181 |
| derja (Arabic script) | 17 | 0.149 | 0.211 | 0.149 | 0.221 | 0.289 |
| derja (arabizi) | 14 | 0.286 | 0.238 | 0.0 | 0.31 | 0.199 |
| fr | 21 | 0.617 | 0.528 | 0.617 | 0.617 | 0.528 |

## MRR by question style (vector)

| Style | n | baseline | finetuned_v2 | baseline_no_translit | baseline_no_expand | finetuned_v2_no_expand |
|---|---:|---:|---:|---:|---:|---:|
| ar | 8 | 0.281 | 0.396 | 0.281 | 0.25 | 0.417 |
| derja (Arabic script) | 17 | 0.257 | 0.456 | 0.257 | 0.244 | 0.431 |
| derja (arabizi) | 14 | 0.264 | 0.193 | 0.0 | 0.25 | 0.202 |
| fr | 21 | 0.444 | 0.456 | 0.444 | 0.421 | 0.444 |

## MRR by question type and law (hybrid)

| type | n | baseline | finetuned_v2 | baseline_no_translit | baseline_no_expand | finetuned_v2_no_expand |
|---|---:|---:|---:|---:|---:|---:|
| cross_lingual | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| multi_article | 3 | 0.667 | 0.583 | 0.667 | 0.667 | 0.583 |
| simple | 51 | 0.343 | 0.336 | 0.264 | 0.354 | 0.331 |
| version_change | 5 | 0.4 | 0.267 | 0.4 | 0.5 | 0.317 |

| law | n | baseline | finetuned_v2 | baseline_no_translit | baseline_no_expand | finetuned_v2_no_expand |
|---|---:|---:|---:|---:|---:|---:|
| code_statut_personnel | 16 | 0.375 | 0.388 | 0.312 | 0.344 | 0.361 |
| code_travail | 15 | 0.299 | 0.222 | 0.232 | 0.263 | 0.206 |
| constitution_2014 | 11 | 0.273 | 0.167 | 0.273 | 0.348 | 0.235 |
| constitution_2022 | 8 | 0.5 | 0.562 | 0.375 | 0.562 | 0.562 |
| loi_2004_63 | 10 | 0.4 | 0.433 | 0.3 | 0.475 | 0.428 |

