difficulty direction [DeepSeek]: fit on 262 MathArena problems outside the labelled templates, layer 18 of 37
difficulty direction [Skywork]: fit on 262 MathArena problems outside the labelled templates, layer 14 of 29

# Unified evaluation: 80 public rows, leave-one-template-out, nothing fitted on the test fold

Rows 80 (59 robust), 28 templates; templates with mixed labels across configurations: 3; exact prompts with mixed labels: 1.

## Behavioural rules by configuration and evidence source

| cfg | source | n | robust | spurious | frozen | refit | majority | auc |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | calibration run | 12 | 8 | 4 | 11 | 11 | 8 | 0.94 |
| Qwen3.5-4B | fresh seed 101 | 12 | 8 | 4 | 8 | 3 | 8 | 0.75 |
| Qwen3.5-4B | fresh seed 202 | 12 | 8 | 4 | 8 | 3 | 8 | 0.75 |
| DeepSeek-R1-0528-Qwen3-8B | calibration run | 10 | 7 | 3 | 9 | 8 | 7 | 0.93 |
| DeepSeek-R1-0528-Qwen3-8B | fresh seed 101 | 10 | 7 | 3 | 7 | 6 | 7 | 0.81 |
| DeepSeek-R1-0528-Qwen3-8B | fresh seed 202 | 10 | 7 | 3 | 7 | 5 | 7 | 0.81 |
| Skywork-OR1-Math-7B | single run | 12 | 9 | 3 | 10 | 8 | 9 | 0.72 |
| Olmo-3-7B-Think | single run | 9 | 7 | 2 | 9 | 8 | 7 | 1.00 |
| gpt-oss-120b|low | single run | 7 | 5 | 2 | 6 | 4 | 5 | 0.90 |
| gpt-oss-120b|medium | single run | 15 | 10 | 5 | 13 | 12 | 10 | 0.90 |
| gpt-oss-120b|high | single run | 15 | 13 | 2 | 13 | 13 | 13 |  |

## Pooled over the seven configurations

| evidence | n | frozen | refit | majority | refit_ci95 |
|---|---|---|---|---|---|
| calibration runs (as submitted) | 80 | 71 | 64 | 59 | [0.70, 0.87] |
| fresh seed 101 for Qwen and DeepSeek | 80 | 66 | 54 | 59 | [0.57, 0.77] |
| fresh seed 202 for Qwen and DeepSeek | 80 | 66 | 53 | 59 | [0.55, 0.76] |

## Problem-level controls and internal readouts (pooled over configurations; thresholds per configuration)

| method | correct | auc | ci95 |
|---|---|---|---|
| majority label of the training fold | 59 |  | [0.63, 0.82] |
| problem length | 53 | 0.65 | [0.55, 0.76] |
| difficulty direction, DeepSeek states | 57 | 0.81 | [0.61, 0.80] |
| difficulty direction, Skywork states | 48 | 0.70 | [0.49, 0.70] |
| text control (3 counts, logistic) (nested) | 63 | 0.80 | [0.69, 0.86] |
| robustness probe, DeepSeek states (nested) | 52 | 0.69 | [0.54, 0.75] |
| robustness probe, Skywork states (nested) | 51 | 0.67 | [0.53, 0.73] |

Olmo effective cap (frozen rule >= 1 of 3 closes within c): 7000: 8/9, 7400: 9/9, 10240: 9/9