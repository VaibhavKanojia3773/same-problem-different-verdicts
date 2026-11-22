# Independent-seed reruns of the deployed rules (public problems; no validation labels)

| configuration | rule | seed | public rows correct | positive rate (41 problems) | readiness AUC |
|---|---|---|---|---|---|
| Qwen3.5-4B | >= 1 of 8 stop within 2,048 | 1234 (K10) | 11/12 | 0.24 |  |
| Qwen3.5-4B | >= 1 of 8 stop within 2,048 | 1234 (K11) | 11/12 | 0.27 |  |
| Qwen3.5-4B | >= 1 of 8 stop within 2,048 | 1234 (K16) | 10/12 | 0.22 |  |

## Decision changes between runs of the same configuration (all 41 public problems)

- Qwen3.5-4B: seed 1234 (K10) vs 1234 (K11): 1 of 41 problems change decision
- Qwen3.5-4B: seed 1234 (K10) vs 1234 (K16): 1 of 41 problems change decision
- Qwen3.5-4B: seed 1234 (K11) vs 1234 (K16): 2 of 41 problems change decision

## Readiness on other models (threshold refit inside leave-one-template-out folds)
