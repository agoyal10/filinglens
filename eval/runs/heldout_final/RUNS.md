# Held-out runs (50 questions, never used for tuning)

## Run 1: all four approaches (original answer key)

The first held-out run, exactly as printed by the harness. The answer files for C_sdk and C_graph
were later overwritten by run 2; A and B are unchanged in this folder.

| Approach | Numeric acc | Narrative (1-5) | Abstention | False refusal | Recall@5 | Citation support | $/question | p50 s | p95 s | Tool calls |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 60.6% | 3.4 | 100.0% | 25.6% | 30.2% | 34.4% | 0.00332 | 2.22 | 4.97 | 0 |
| B | 81.8% | 4.3 | 100.0% | 11.6% | 91.9% | 97.4% | 0.00387 | 3.35 | 4.97 | 0 |
| C_sdk | 97.0% | 3.5 | 100.0% | 2.3% | – | 97.6% | 0.00553 | 5.17 | 11.34 | 2.46 |
| C_graph | 97.0% | 3.8 | 100.0% | 0.0% | – | 100.0% | 0.00554 | 5.2 | 11.09 | 2.34 |

The agents' narrative scores in run 1 are depressed by a measurement artifact, not by the answers:
agents stored only the first 2,000 characters of each tool result, so the judge could not see most
of the passages an agent had read and marked true details as unsupported.

## Run 2: agents re-run with full evidence stored (same system code)

C_sdk and C_graph were re-run so that up to 8,000 characters per tool result are stored for the judge.
No prompt, tool or model changed. `summary.md` in this folder shows run 2 for the agents.

| Approach | Numeric acc (original key) | Numeric acc (R26 both accepted) | Narrative (1-5) |
|---|---|---|---|
| C_sdk | 97.0% (32/33) | 100% | 4.5 |
| C_graph | 90.9% (30/33) | 93.9% | 4.2 |

**R26 (Meta free cash flow FY2023).** Meta prints capex twice: "Purchases of property and equipment,
net" (27,045, cash-flow statement p.80) and gross purchases (27,266, p.93, the XBRL value the key
used). All three systems used the cash-flow-statement line. Both readings are defensible, so from
run 2 onward both are accepted. The original-key column is the like-for-like comparison with run 1.

**Run-to-run variance.** C_graph scored 97.0% in run 1 and 90.9% in run 2 on identical code. In
run 2 it computed capex/revenue = 0.1215 and labelled it `percent` without multiplying by 100
(R14, R18). With 33 numeric questions, one question is 3 points, so single-run differences of
under about 6 points between C_sdk and C_graph are not meaningful.
