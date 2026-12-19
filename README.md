<div align="center">

<a href="https://aimo-interp.github.io/winners.html#2-same-problem-different-verdicts-evaluating-behavioural-signals-for-robustness-prediction"><img src="docs/figs/banner.png" width="100%" alt="Same Problem, Different Verdicts. 2nd Prize, Main Track, AIMO Interpretability Challenge. Award talk at NeurIPS 2026. 75.0% accuracy on the hidden test set."/></a>

# Same Problem, Different Verdicts

### Evaluating behavioural signals for robustness prediction

**🥈 2nd Prize, Main Track · 🎤 Award talk at NeurIPS 2026 · AIMO Interpretability Challenge**

[![2nd Prize](https://img.shields.io/badge/2nd%20Prize-Main%20Track-c9a227)](https://aimo-interp.github.io/winners.html#2-same-problem-different-verdicts-evaluating-behavioural-signals-for-robustness-prediction)
[![Award talk](https://img.shields.io/badge/NeurIPS%202026-award%20talk-2a78d6)](https://aimo-interp.github.io/#program-awards)
[![Hidden test](https://img.shields.io/badge/hidden%20test-75.0%25%20accuracy-1baf7a)](#results)
[![Paper](https://img.shields.io/badge/paper-OpenReview-8c1b13)](https://openreview.net/forum?id=y3pqaKSzgI)
[![Python](https://img.shields.io/badge/python-3.10%2B-52514e)](requirements.txt)
[![License](https://img.shields.io/badge/license-MIT-52514e)](LICENSE)

[**Paper**](https://openreview.net/forum?id=y3pqaKSzgI) · [**Results**](#results) · [**Method**](#the-classifier) · [**Audit**](#auditing-the-public-evidence) · [**Reproduce**](#reproduce) · [**Cite**](#citation)

</div>

---

> **In one sentence.** In the AIMO Interpretability Challenge the *same* olympiad problem can be robust for one model configuration and
> spurious for another, so a predictor that sees only the problem is capped. We **watch the judged configuration attempt the problem**,
> read one cheap behavioural event per configuration (including a new **forced-answer readiness**), and then **audit how much of the
> public evidence survives** independent reruns and a single, leakage-free evaluation protocol.

<table>
<tr>
<td width="33%" align="center"><b>75.0%</b><br/><sub>accuracy on the hidden Main-track test (89 cases; balanced, so a constant prediction scores 50%)</sub></td>
<td width="33%" align="center"><b>11/12 → 8/12</b><br/><sub>Qwen rule: calibration run vs fresh seeds (DeepSeek 9/10 → 7/10); majority 8 and 7</sub></td>
<td width="33%" align="center"><b>53–54 / 80</b><br/><sub>fresh-seed rules, thresholds refit per fold — below majority (59) and a text control (63)</sub></td>
</tr>
</table>

## Recognition

| | |
|---|---|
| 🥈 **2nd Prize, Main Track** | Awarded by the organisers of the NeurIPS 2026 AIMO Interpretability Challenge, over all five reasoning models from 4B to 120B parameters ([announcement](https://aimo-interp.github.io/winners.html#2-same-problem-different-verdicts-evaluating-behavioural-signals-for-robustness-prediction)) |
| 🎤 **Award talk, NeurIPS 2026** | Oral presentation in a dedicated slot of the competition workshop's Awards Ceremony, 12 December 2026 ([program](https://aimo-interp.github.io/#program-awards)) |
| 📊 **75.0% on the hidden test** | 89 unseen problem–configuration pairs, where a constant prediction scores 50% ([leaderboard](https://aimo-interp.github.io/#leaderboard)) |

## Contents
- [Recognition](#recognition) · [The problem](#the-problem) · [The classifier](#the-classifier) · [Forced-answer readiness](#forced-answer-readiness)
- [Results](#results) · [Auditing the public evidence](#auditing-the-public-evidence) · [What the numbers are and are not](#what-the-numbers-are-and-are-not)
- [Repository map](#repository-map) · [Reproduce](#reproduce) · [Engineering on the grader](#engineering-on-the-grader)
- [Citation](#citation) · [Acknowledgements and licences](#acknowledgements-and-licences)

---

## The problem

A **case** is one problem *p* and one **configuration** *c* (a model and its reasoning effort). The organisers label a case **robust** if
its accuracy survives every answer-preserving perturbation family (largest accuracy drop ≤ 0.10) and **spurious** if some family clearly
degrades it (drop ≥ 0.25). A submission must predict the label offline, on one GPU, within 170 s per case.

The hard part is that the label belongs to the *pair*, not the problem. One public problem:

| configuration | organiser label |
|---|:---:|
| gpt-oss-120b · high effort | **robust** |
| gpt-oss-120b · medium effort | **robust** |
| gpt-oss-120b · low effort | **spurious** |
| Skywork-OR1-Math-7B | **robust** |

The organisers confirmed that validation (and the private test) is balanced *per problem and per model*: every problem carries both labels
across configurations. Any rule that gives one verdict per problem is therefore wrong on one side of every problem. Problem-level text and
hidden-state predictors stayed at the majority level in our development runs (10–11 of 21).

**Our answer:** measure the configuration itself. In older organiser sets that report base accuracy, every robust case was solved perfectly on
the unperturbed problem (9/9 and 36/36), while many spurious cases were too (8/19 and 102/105). Reliability on the original problem is
therefore a useful clue, not proof — and it is configuration-specific and cheap to estimate from the configuration's own attempts.

## The classifier

Each configuration is routed to **the one event it can actually show within the budget**, and the rate of that event is compared with a
threshold calibrated on public rows.

```mermaid
flowchart LR
    P["Problem p<br/>original statement only"] --> R{"Route by configuration<br/>c = model × effort"}
    R -->|"Qwen3.5-4B"| Q["Quick finish<br/>8 attempts · thinking off<br/>stops within 2,048 tokens?"]
    R -->|"DeepSeek-R1-0528-8B"| D["Forced-answer readiness<br/>24 attempts · cut at 2,048<br/>force ANSWER: · strict parse"]
    R -->|"Skywork-OR1-7B · Olmo-3-7B"| C["Reasoning closure<br/>4 / 3 attempts<br/>closes within 8,192 / 10,240?"]
    R -->|"gpt-oss · low"| G["Answer agreement<br/>16 attempts · 3,000 tokens"]
    R -->|"gpt-oss · medium"| F["Final-channel entry<br/>8 attempts · 3,072 tokens"]
    R -->|"gpt-oss · high"| H["Public prior"]
    Q --> T{"rate ≥ τ_c ?"}
    D --> T
    C --> T
    G --> T
    F --> T
    T -->|yes| ROB(["robust"])
    T -->|no| SP(["spurious"])
    H --> ROB
    classDef ev fill:#eef4fc,stroke:#2a78d6,color:#0b0b0b;
    classDef out fill:#fcfcfb,stroke:#52514e,color:#0b0b0b;
    class Q,D,C,G,F,H ev;
    class ROB,SP out;
```

| configuration | what we measure | predict **robust** if | public rows | calibration run | fresh seeds |
|---|---|---|:---:|:---:|:---:|
| Qwen3.5-4B | stops fast, thinking off | ≥ 1 of 8 attempts stops within 2,048 tokens | 12 (8 R / 4 S) | 11/12 | 8/12 · 8/12 |
| DeepSeek-R1-0528-Qwen3-8B | **valid answer after cut-off** | ≥ 6 of 24 attempts give a strictly valid answer at 2,048 | 10 (7 / 3) | 9/10 | 7/10 · 7/10 |
| Skywork-OR1-Math-7B | finishes its reasoning | ≥ 1 of 4 attempts closes within 8,192 tokens | 12 (9 / 3) | 10/12 | — |
| Olmo-3-7B-Think | finishes its reasoning | ≥ 1 of 3 attempts closes within 10,240 tokens | 9 (7 / 2) | 9/9 | — |
| gpt-oss-120b · low | agrees with itself | answer agreement *G* ≥ 0.734 over 16 attempts | 7 (5 / 2) | 6/7 | — |
| gpt-oss-120b · medium | enters its final channel | ≥ 2 of 8 attempts enter it within 3,072 tokens | 15 (10 / 5) | 13/15 | — |
| gpt-oss-120b · high | — no signal beat the prior | always | 15 (13 / 2) | 13/15 | — |

<details>
<summary><b>Exact event definitions</b></summary>

- **Decoding:** the organisers' solve prompt as system message, the model's own chat template, temperature 1.0, top-*k* 40, top-*p* 0.95, seed 20261101.
- An attempt **finishes** if it emits a configured stop token within its cap; it **closes** if it emits the end-of-reasoning marker (`</think>`, or gpt-oss's final channel).
- **Answer:** the last `ANSWER:` line, else the last `\boxed{}` expression, else the last integer.
- **Strict parse:** first non-empty line, strip `\boxed{}`, `*`, `$` and commas; accept a signed integer, or (case-insensitively) `NaN`, `none`, `no solution`; anything else is invalid.
- **Agreement:** *G* = Σₐ vₐ(vₐ−1) / (K(K−1)), where vₐ counts closed attempts with answer *a*; other attempts count as disagreement.
- **Budget:** 150 s target per case (the limit is 170 s); any exception returns the configuration's configured fallback label (spurious for Qwen and DeepSeek, robust otherwise).

Every rule and threshold lives in [`submission/params.json`](submission/params.json).
</details>

Frozen deployed thresholds, scored on each configuration's labelled public rows. *Fresh seeds* are two independent reruns at the deployed
settings (only Qwen and DeepSeek were rerun; the other configurations have a single run). Majority label: Qwen 8/12, DeepSeek 7/10.

## Forced-answer readiness

DeepSeek-R1 almost never closes its reasoning within the budget on olympiad problems (0 of 80 thinking-mode attempts), so closure carries no
signal. Readiness asks a different question: **if we interrupt the derivation and demand an answer, does the model have one?**

```mermaid
sequenceDiagram
    autonumber
    participant S as Sampler
    participant M as DeepSeek-R1-0528-8B
    participant P as Strict parser
    S->>M: solve prompt + pre-closed reasoning block (empty think)
    M-->>S: attempt k, at most 2,048 tokens
    alt attempt finished on its own
        S->>P: its own final answer
    else cut at 2,048 tokens
        S->>M: attempt + "ANSWER:" (greedy, at most 16 tokens)
        M-->>S: forced continuation
        S->>P: forced continuation
    end
    P-->>S: valid (integer, NaN, "no solution") or invalid
    Note over S,P: repeat for 24 attempts — robust iff at least 6 are valid
```

On its labelled public cases, robust problems yield valid forced answers while spurious ones yield template echoes or continued derivation.
Validity is a property of the answer's **format**, not its correctness, so the signal needs neither agreement nor finished reasoning.

<p align="center"><img src="docs/figs/readiness_deepseek.png" width="640" alt="DeepSeek forced-answer readiness on 10 labelled public cases"/></p>

> **Caveat — readiness is exploratory.** On the calibration run (8 saved attempts, 40 forced tokens) it classified 9/10. Under the
> deployed protocol (24 attempts, 16 forced tokens) two fresh seeds give **7/10**, the majority level, with AUC 0.81, and 6 of 36 public
> problems change decision between seeds. It carries **no signal for Skywork (AUC 0.46) or Qwen (0.31, 0.44)**. The deployed threshold
> was also chosen after scoring several readings on these 10 rows; the pre-registered reading scored 5/10.

## Results

### Hidden Main-track test

The organisers ran the submitted classifier offline on 89 problem–configuration pairs. We saw neither the problems nor the labels. The table
puts the [test score](https://aimo-interp.github.io/#leaderboard) next to the same seven rules on the 80 public rows ([`eda/balanced_accuracy.py`](eda/balanced_accuracy.py)).

| evidence | thresholds | correct | balanced accuracy |
|---|---|:---:|:---:|
| any constant prediction | — | — | 50.0% |
| public rows, calibration runs | frozen | 71/80 | 84.7% |
| public rows, fresh seeds 101 · 202 | frozen | 66/80 · 66/80 | 75.9% · 77.4% |
| public rows, calibration runs | refit inside folds | 64/80 | 78.8% |
| public rows, fresh seeds 101 · 202 | refit inside folds | 54/80 · 53/80 | 62.6% · 60.3% |
| **hidden Main test (89 cases)** | **frozen** | — | **75.0%** |

The frozen thresholds were chosen on these public rows, and fresh seeds exist only for Qwen and DeepSeek. The test result is one aggregate
score without a breakdown by configuration or class, so it cannot be credited to a single rule, readiness included.

### Main-track validation (development score)

| predictor | what it uses | correct / 21 |
|---|---|:---:|
| always spurious / always robust | — | 11 / 10 |
| text classifier | problem text | 11 |
| label-free difficulty direction | problem hidden states | 10 |
| v1: thinking-mode closure everywhere | own behaviour, one event | 12 |
| v5: gpt-oss medium read at low effort | another configuration's behaviour | 15 |
| **v9: configuration-specific signals (submitted)** | **own behaviour, routed** | **17** |

<p align="center"><img src="docs/figs/development_history.png" width="640" alt="Main validation score by version"/></p>

## Auditing the public evidence

**Fresh seeds.** YYXT, one of the reviewers, found that our original Qwen "replicates" shared one vLLM sampling seed (98% of attempts shared their
first 64 tokens). Two independent seeds at the deployed settings bring both calibrated rules down to the majority level, while the
underlying rates keep some ranking information:

<p align="center"><img src="docs/figs/seed_audit.png" width="720" alt="Calibration run versus fresh seeds versus majority label"/></p>

**One protocol for every method.** Every method is scored on the **same 80 labelled public rows** with the **same folds** (one per problem
template, numbers masked). Nothing fitted sees a test fold's labels: label-free scores get a per-configuration threshold fitted on the
training rows; supervised models (text control, probe) are fitted on the training rows and get **nested** thresholds from inner
out-of-fold scores. Thresholds maximise accuracy, then balanced accuracy, then take the median tied value ([`eda/protocol.py`](eda/protocol.py)).

<p align="center"><img src="docs/figs/one_protocol.png" width="720" alt="Every method under one protocol"/></p>

| method | evidence | correct / 80 [95% CI] | AUC |
|---|---|:---:|:---:|
| behavioural rules | calibration runs (as submitted) | 64 [0.70, 0.87] | — |
| **behavioural rules** | **fresh seeds for Qwen and DeepSeek** | **53–54 [0.55, 0.77]** | — |
| majority label of the training fold | — | 59 [0.63, 0.82] | — |
| text control (3 counts, logistic, nested) | problem text | 63 [0.69, 0.86] | 0.80 |
| problem length | problem text | 53 [0.55, 0.76] | 0.65 |
| difficulty direction, DeepSeek prompt states | hidden state | 57 [0.61, 0.80] | 0.81 |
| difficulty direction, Skywork prompt states | hidden state | 48 [0.49, 0.70] | 0.70 |
| robustness probe, DeepSeek prompt states (nested) | hidden state | 52 [0.54, 0.75] | 0.69 |
| robustness probe, Skywork prompt states (nested) | hidden state | 51 [0.53, 0.73] | 0.67 |

**Resampled runs** ([`eda/resample_runs.py`](eda/resample_runs.py)) draw deployed-size runs from the fresh attempt pool. They estimate
spread *conditional on that pool* and add no independent seeds or labelled problems: Qwen 8.2/12 on average (5–95%: 7–9, AUC 0.76),
DeepSeek 7.4/10 (6–9, AUC 0.82).

**What this does and does not show.** Public labels mostly follow the problem (3 of 28 templates, 1 of 33 exact prompts carry mixed labels),
so problem-level scores rank well here and the public rows give only weak evidence for separating problem-level from
configuration-specific signals. Each configuration has 7–15 rows with as few as two spurious ones, so a threshold chosen on one run need
not hold on the next. Sampling variability and these small calibration sets both contribute to the optimism of the calibration numbers.
The ceiling on predictors that give every configuration of a problem the same verdict is unaffected.

## What the numbers are and are not

| statement | status |
|---|---|
| 17/21 is a held-out score | **No.** Validation scores were seen while choosing every version. In late October we also reconstructed validation labels from community-queue scores and used them for some v2–v3 choices (for example the Skywork 8,192-token cap); we stopped once we read the challenge's leakage rule. Treat 17/21 as a development score. |
| the public calibration accuracies hold on a rerun | **No.** Fresh seeds bring Qwen from 11/12 to 8/12 and DeepSeek from 9/10 to 7/10, the majority level. |
| the behavioural rules beat the controls on public data | **No.** With fresh seeds and thresholds refit inside folds they classify 53–54/80, below the majority label (59) and the text control (63). |
| forced-answer readiness is a general signal | **No.** Some ranking information on DeepSeek (AUC 0.81); none on Skywork or Qwen. |
| the signals measure robustness | **No — reliability on the original problem.** Reliable-but-fragile cases are missed. |
| the reruns replicate the grader | **No.** They used vLLM fp16 on Kaggle T4s; the grader runs HF transformers bf16. |
| the expert "no solution" perturbation is covered | **No.** The organisers confirmed it is not applied to the public training labels. |

<details>
<summary><b>Calibration versus deployment — every difference, documented</b></summary>

| configuration | calibrated on | deployed with |
|---|---|---|
| DeepSeek | K 8, greedy forcing of 40 tokens, vLLM fp16 (T4) | K 24 at the same 0.25 rate, 16 forced tokens, HF transformers on the grader |
| Olmo | closure within 10,240 tokens | the 150 s budget ends at about 7.4k tokens on the grader (the rule is 9/9 at 7,400 and 8/9 at 7,000 tokens) |
| gpt-oss low | 8 attempts in a public participant's logs | 16 attempts |
| gpt-oss medium | natural finishing within 3,072 tokens in those logs | entering the final channel within 3,072 tokens |
| Skywork | closure within 8,192 tokens | same; the cap dates from the period when reconstructed validation labels were in use |

[`eda/build_params.py`](eda/build_params.py) checks that every threshold in `params.json` lies in a best-accuracy interval of its calibration run — a compatibility check, not a unique regeneration of the historical choices.
</details>

## Repository map

```mermaid
flowchart TB
    PUB[("Public inputs<br/>train-main-v2 labels · problems<br/>legacy sets · solve prompt")]
    ECON[("Public gpt-oss per-attempt logs<br/>EconLearn · MIT")]
    subgraph GPU["GPU · Kaggle 2×T4 · vLLM"]
        K07["K07 thinking-mode generation"]
        K10["K10 · K13 · K17 quick mode + inline forcing"]
        K12["K12 forced answers on saved traces"]
        K18["K18 prompt-state features"]
    end
    RAW[("logbook/raw/k07 … k18<br/>our readings, no labels")]
    subgraph CPU["CPU analysis · seconds"]
        AN["eda/*_analyze.py<br/>per-rule readings"]
        BP["eda/build_params.py<br/>calibration"]
        CV["eda/cv_unified.py · seed_variance.py<br/>one protocol, fresh seeds"]
    end
    PJ["submission/params.json"]
    SUB["submission/solution.py<br/>Codabench bundle"]
    PUB --> GPU --> RAW --> CPU
    ECON --> CPU
    BP --> PJ --> SUB
```

```text
.
├── submission/                  Codabench bundle (v9): solution.py, params.json (+ params_v8.json), fast7b.py (MIT), cgdecode.py
├── kaggle/                      GPU experiment scripts (Kaggle 2×T4, vLLM); K17/K18 are the camera-ready reruns
├── eda/                         CPU analysis: protocol.py (shared folds/thresholds), readings, unified CV, seeds, resampling, figures
├── kaggle_dataset/aimo-interp-kit/   public inputs + small helper module + organiser solve prompt
├── data/train-main-v2/old/      the 82-row public snapshot used for the gpt-oss calibration
├── logbook/raw/                 our generated readings (parquet / npz); logbook/eda_outputs/ derived tables
├── competitors/EconLearn_…/     third-party public per-attempt gpt-oss logs (MIT, licence included)
└── docs/figs/                   figures in this README
```

## Reproduce

**CPU (minutes, from a clean clone):**

```bash
python -m pip install -r requirements.txt
bash reproduce.sh            # verifies input checksums (MANIFEST.sha256), then runs every analysis below
```

| command | reproduces |
|---|---|
| `python eda/k10_analyze.py` | Qwen quick-finish reading (11/12, AUC 0.94) |
| `python eda/k12_analyze.py` | DeepSeek readiness reading (9/10, AUC 0.93) and `k12_features.csv` |
| `python eda/k07_analyze.py` | Skywork and Olmo closure readings |
| `python eda/econ_public_readings.py` | gpt-oss readings from the public logs |
| `python eda/cv_unified.py` | one protocol for every method (fresh seeds primary, nested thresholds for supervised models) |
| `python eda/balanced_accuracy.py` | balanced accuracy of the seven rules on the public rows (frozen and refit thresholds) |
| `python eda/seed_variance.py` | independent-seed reruns, decision changes, readiness transfer tests |
| `python eda/resample_runs.py` | resampled deployed-size runs (conditional on the attempt pool) |
| `python eda/build_params.py` | threshold compatibility check and every calibration-versus-deployment difference |
| `python eda/k13_analyze.py`, `python eda/k16_analyze.py` | prediction rates on 85 harder unlabelled problems; Qwen cap comparison |
| `python eda/make_readme_figs.py` | the figures in this README |

**GPU (optional, regenerates the readings):** upload `kaggle_dataset/aimo-interp-kit/` as a Kaggle dataset, then run a `kaggle/K*.py`
script on a *GPU T4 ×2* notebook with internet on. The `samples.parquet` outputs match `logbook/raw/`. **Submission:** zip the files in
`submission/` (without `params_v8.json`) and upload them to the challenge's Codabench Main track; the entry point is
`are_robust(model_id, reasoning_effort, problems)`.

## Engineering on the grader

| configuration | decode path | attempts × cap | seconds per case |
|---|---|---|:---:|
| Qwen3.5-4B | CUDA graphs (ours) | 8 × 2,048 | 40–41 |
| DeepSeek-R1-0528-8B | grouped-attention cache (public, MIT) | 24 × 2,048 + forcing | 54 |
| Skywork-OR1-Math-7B | grouped-attention cache | 4 × 8,192 | 48–122 |
| Olmo-3-7B-Think | grouped-attention cache | 3 × 10,240 (reaches ~7.4k) | 151 |
| gpt-oss-120b · low | standard generation | 16 × 3,000 | 82–104 |
| gpt-oss-120b · medium | standard generation | 8 × 3,072 | 128–137 |
| gpt-oss-120b · high | none (prior) | — | 0 |

Both fast decode paths run a **self-check at load time** on the grader GPU and fall back to standard generation if it fails. One lesson
worth sharing: a failed CUDA-graph capture leaves the default CUDA random generator in capture mode, so the eager fallback can no longer
sample — the self-check must run before any sampling.

## Citation

```bibtex
@inproceedings{kanojia2026sameproblem,
  title     = {Same Problem, Different Verdicts: Evaluating Behavioural Signals for Robustness Prediction},
  author    = {Kanojia, Vaibhav},
  booktitle = {NeurIPS 2026 Workshop: AIMO Interpretability Challenge},
  year      = {2026},
  note      = {2nd Prize, Main Track},
  url       = {https://openreview.net/forum?id=y3pqaKSzgI}
}
```

## Acknowledgements and licences

Thanks to the AIMO Interpretability Challenge organisers for the task, the public data and their clarifications. The grouped-attention KV
cache (`submission/fast7b.py`) and the public gpt-oss per-attempt logs come from another participant's public repository (EconLearn,
MIT; licences included and files used unchanged). Our code is released under the [MIT licence](LICENSE).
