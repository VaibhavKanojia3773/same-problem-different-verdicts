difficulty direction [dsr1_qwen3_8b]: fit on 262 MathArena problems outside the labelled templates, layer 18 of 37
difficulty direction [skywork_7b]: fit on 262 MathArena problems outside the labelled templates, layer 14 of 29
# Unified evaluation: same rows, same leave-one-template-out folds, thresholds refit inside folds

Labelled public rows: 80 (59 robust), 28 templates. No validation labels used.

| cfg | n | robust | spurious | rule_in_sample | rule_cv | rule_cv_ci | majority_cv | length_cv | text3_cv | auc_rule | auc_length | auc_text3 | step_down | step_up | auc_probe[dsr1_qwen3_8b] | cv_probe[dsr1_qwen3_8b] | auc_difficulty[dsr1_qwen3_8b] | cv_difficulty[dsr1_qwen3_8b] | auc_probe[skywork_7b] | cv_probe[skywork_7b] | auc_difficulty[skywork_7b] | cv_difficulty[skywork_7b] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | 12 | 8 | 4 | 11 | 11 | [0.65, 0.99] | 8 | 4 | 11 | 0.938 | 0.500 | 0.969 | 8.000 | 7.000 | 0.750 | 5 | 0.844 | 8 | 0.625 | 6 | 0.719 | 6 |
| DeepSeek-R1-0528-Qwen3-8B | 10 | 7 | 3 | 9 | 8 | [0.49, 0.94] | 7 | 5 | 7 | 0.929 | 0.619 | 0.905 | 7.000 | 9.000 | 0.619 | 7 | 0.762 | 6 | 0.619 | 6 | 0.667 | 3 |
| Skywork-OR1-Math-7B | 12 | 9 | 3 | 10 | 8 | [0.39, 0.86] | 9 | 7 | 9 | 0.722 | 0.556 | 0.889 | 9.000 | 9.000 | 0.741 | 5 | 0.778 | 9 | 0.519 | 6 | 0.481 | 7 |
| Olmo-3-7B-Think | 9 | 7 | 2 | 9 | 8 | [0.56, 0.98] | 7 | 6 | 8 | 1.000 | 0.500 | 1.000 | 7.000 | 8.000 | 0.571 | 4 | 0.929 | 6 | 0.500 | 7 | 0.857 | 6 |
| gpt-oss-120b|low | 7 | 5 | 2 | 6 | 4 | [0.25, 0.84] | 5 | 3 | 6 | 0.900 | 0.700 | 0.800 | 5.000 | 6.000 | 0.700 | 2 | 1.000 | 6 | 0.900 | 4 | 0.700 | 5 |
| gpt-oss-120b|medium | 15 | 10 | 5 | 13 | 12 | [0.55, 0.93] | 10 | 9 | 8 | 0.900 | 0.860 | 0.580 | 10.000 | 12.000 | 0.760 | 10 | 0.920 | 10 | 0.820 | 10 | 0.880 | 10 |
| gpt-oss-120b|high | 15 | 13 | 2 | 13 | 13 | [0.62, 0.96] | 13 | 12 | 8 |  | 0.654 | 0.500 |  |  | 0.615 | 12 | 0.692 | 12 | 0.731 | 12 | 0.731 | 11 |

Pooled over configurations: rule in-sample 71/80, rule CV 64/80 [0.70, 0.87], majority CV 59/80, length rule CV 46/80, text3 CV 57/80
Pooled CV accuracy, probe[dsr1_qwen3_8b] (threshold refit per configuration and fold): 45/80 [0.45, 0.67]
Pooled CV accuracy, difficulty[dsr1_qwen3_8b] (threshold refit per configuration and fold): 57/80 [0.61, 0.80]
Pooled CV accuracy, probe[skywork_7b] (threshold refit per configuration and fold): 51/80 [0.53, 0.73]
Pooled CV accuracy, difficulty[skywork_7b] (threshold refit per configuration and fold): 48/80 [0.49, 0.70]

Pooled AUC over all rows: text3 0.797; length 0.653; probe[dsr1_qwen3_8b] 0.686; difficulty[dsr1_qwen3_8b] 0.812; probe[skywork_7b] 0.667; difficulty[skywork_7b] 0.697

Olmo effective cap (in-sample accuracy of >= 1 of 3 closes within c): 7000: 8/9, 7400: 9/9, 10240: 9/9