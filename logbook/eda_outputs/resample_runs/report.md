# Resampled deployed-size runs (conditional on the attempt pool; supporting evidence only)

| cfg | pool | attempts_per_problem | K | n | majority | frozen_mean | frozen_p5_p95 | auc_mean | auc_p5_p95 | auc_whole_pool |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | fresh | 16 | 8 | 12 | 8 | 8.17 | 7-9 | 0.76 | 0.67-0.81 | 0.77 |
| Qwen3.5-4B | fresh + calib | 24 | 8 | 12 | 8 | 8.90 | 7-10 | 0.80 | 0.69-0.88 | 0.89 |
| DeepSeek-R1-0528-Qwen3-8B | fresh | 48 | 24 | 10 | 7 | 7.44 | 6-9 | 0.82 | 0.71-0.90 | 0.86 |