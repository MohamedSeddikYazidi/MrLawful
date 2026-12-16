# Paired bootstrap, MRR difference (b - a), 10,000 resamples of the 60 questions, seed 0

| a | b | mode | mean diff | 95% CI | better / worse / same |
|---|---|---|---:|---|---|
| baseline | finetuned_v2 | vector | +0.059 | [-0.025, +0.147] | 15 / 9 / 36 |
| baseline | finetuned_v2 | hybrid | -0.021 | [-0.073, +0.024] | 7 / 6 / 47 |
| baseline_no_translit | baseline | hybrid | +0.067 | [+0.017, +0.133] | 4 / 0 / 56 |
| baseline_no_translit | baseline | vector | +0.062 | [+0.012, +0.125] | 5 / 0 / 55 |
| baseline | baseline_no_expand | hybrid | +0.018 | [-0.021, +0.061] | 4 / 3 / 53 |
| baseline | baseline_no_expand | vector | -0.019 | [-0.056, +0.010] | 2 / 4 / 54 |

A difference is significant at 95% when the interval does not contain 0.
