# Independent-seed reruns (public problems; no validation labels)

| model | rule | seed | correct | majority | auc | positive_rate | readiness_auc | readiness_refit |
|---|---|---|---|---|---|---|---|---|
| DeepSeek-R1-0528-Qwen3-8B | readiness >= 25% of 24 (deployed) | 101 | 7/10 | 7 | 0.81 | 0.67 |  |  |
| DeepSeek-R1-0528-Qwen3-8B | readiness >= 25% of 24 (deployed) | 202 | 7/10 | 7 | 0.81 | 0.67 |  |  |
| Qwen3.5-4B | >= 1 of 8 stop within 2,048 (deployed) | 101 | 8/12 | 8 | 0.75 | 0.28 | 0.31 | 8/12 |
| Qwen3.5-4B | >= 1 of 8 stop within 2,048 (deployed) | 202 | 8/12 | 8 | 0.75 | 0.17 | 0.44 | 7/12 |
| Skywork-OR1-Math-7B | readiness >= 25% of 24 (transfer test) | 101 | 9/12 | 9 | 0.46 | 1.00 | 0.46 | 8/12 |
| Qwen3.5-4B | >= 1 of 8 stop within 2,048 (deployed) | 1234 (K10, shared) | 11/12 | 8 | 0.94 | 0.24 |  |  |
| Qwen3.5-4B | >= 1 of 8 stop within 2,048 (deployed) | 1234 (K11, shared) | 11/12 | 8 | 0.94 | 0.27 |  |  |
| Qwen3.5-4B | >= 1 of 8 stop within 2,048 (deployed) | 1234 (K16, shared) | 10/12 | 8 | 0.88 | 0.22 |  |  |

## Decision changes between runs of the same configuration

- DeepSeek-R1-0528-Qwen3-8B: 101 vs 202: 6 of 36 problems change decision
- Qwen3.5-4B: 101 vs 202: 4 of 36 problems change decision
- Qwen3.5-4B: 101 vs 1234 (K10, shared): 4 of 36 problems change decision
- Qwen3.5-4B: 101 vs 1234 (K11, shared): 5 of 36 problems change decision
- Qwen3.5-4B: 101 vs 1234 (K16, shared): 3 of 36 problems change decision
- Qwen3.5-4B: 202 vs 1234 (K10, shared): 4 of 36 problems change decision
- Qwen3.5-4B: 202 vs 1234 (K11, shared): 5 of 36 problems change decision
- Qwen3.5-4B: 202 vs 1234 (K16, shared): 3 of 36 problems change decision
- Qwen3.5-4B: 1234 (K10, shared) vs 1234 (K11, shared): 1 of 41 problems change decision
- Qwen3.5-4B: 1234 (K10, shared) vs 1234 (K16, shared): 1 of 41 problems change decision
- Qwen3.5-4B: 1234 (K11, shared) vs 1234 (K16, shared): 2 of 41 problems change decision