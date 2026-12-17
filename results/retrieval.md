| setup | hit@1 | hit@5 | recall@5 | recall@10 | mrr |
|---|---:|---:|---:|---:|---:|
| BM25 only | 0.183 | 0.300 | 0.264 | 0.378 | 0.246 |
| dense (base e5) | 0.300 | 0.550 | 0.511 | 0.536 | 0.410 |
| dense (fine-tuned e5) | 0.383 | 0.583 | 0.539 | 0.619 | 0.481 |
| hybrid (base) | 0.283 | 0.483 | 0.461 | 0.544 | 0.379 |
| hybrid + rerank (base) | 0.333 | 0.533 | 0.478 | 0.544 | 0.421 |
| hybrid + fine-tuned + rerank | 0.367 | 0.600 | 0.544 | 0.619 | 0.471 |
| full pipeline: + query rewrite | 0.367 | 0.817 | 0.744 | 0.869 | 0.566 |

n = 60 questions
