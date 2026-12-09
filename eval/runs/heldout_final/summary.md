Split: heldout (50 questions), answer model gpt-5.4-mini, judge gpt-5.5

| Approach | Numeric acc | Narrative (1-5) | Abstention | False refusal | Recall@5 | Citation support | $/question | p50 s | p95 s | Tool calls |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 60.6% | 3.4 | 100.0% | 25.6% | 30.2% | 34.4% | 0.00332 | 2.22 | 4.97 | 0 |
| B | 81.8% | 4.3 | 100.0% | 11.6% | 91.9% | 97.4% | 0.00387 | 3.35 | 4.97 | 0 |
| C_sdk | 100.0% | 4.5 | 100.0% | 0.0% | – | 90.7% | 0.00566 | 4.88 | 10.69 | 2.1 |
| C_graph | 93.9% | 4.2 | 100.0% | 0.0% | – | 97.7% | 0.00531 | 4.69 | 9.27 | 2.32 |
