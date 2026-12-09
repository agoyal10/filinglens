Split: dev (100 questions), answer model gpt-5.4-mini, judge gpt-5.5

| Approach | Numeric acc | Narrative (1-5) | Abstention | False refusal | Recall@5 | Citation support | $/question | p50 s | p95 s | Tool calls |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 61.2% | 3.25 | 76.9% | 34.5% | 47.3% | 42.1% | 0.00294 | 1.93 | 10.9 | 0 |
| B | 97.0% | 4.65 | 92.3% | 0.0% | 98.3% | 94.2% | 0.00369 | 2.83 | 4.92 | 0 |
| C_sdk | 100.0% | 4.15 | 100.0% | 0.0% | – | 85.1% | 0.00601 | 5.43 | 12.69 | 2.19 |
| C_graph | 100.0% | 4.35 | 100.0% | 0.0% | – | 93.1% | 0.0057 | 5.33 | 9.72 | 2.08 |
