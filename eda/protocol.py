"""Shared evaluation protocol for the camera-ready analyses (imported by cv_unified.py, seed_variance.py, resample_runs.py, build_params.py).

Folds      leave-one-template-out on the labelled public rows (template_key: numbers masked, so variants of a problem share a fold).
Threshold  a rule "robust iff score >= t" is fitted on training rows only: maximise accuracy, then balanced accuracy, then take the
           median of the remaining tied candidates (candidates = observed training scores and +inf, i.e. "always spurious").
Strict     the answer parser of the paper: first non-empty line; a signed integer, or NaN / none / "no solution"; anything else invalid.
"""
import math
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def template_folds(keys):
    """[(test_mask, train_mask), ...] over an array of template keys."""
    keys = np.asarray(keys)
    return [(keys == g, keys != g) for g in pd.unique(keys)]


def fit_threshold(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    cands = np.unique(np.concatenate([np.unique(s), [np.inf]]))
    best, key = [], None
    for t in cands:
        p = (s >= t).astype(int)
        acc = (p == y).mean()
        tpr = p[y == 1].mean() if (y == 1).any() else 0.0
        tnr = (1 - p[y == 0]).mean() if (y == 0).any() else 0.0
        k = (round(acc, 9), round((tpr + tnr) / 2, 9))
        if key is None or k > key:
            key, best = k, [t]
        elif k == key:
            best.append(t)
    return best[len(best) // 2]


def cv_threshold(scores, y, keys):
    """Out-of-fold predictions of a LABEL-FREE score: only the threshold is fitted, on each fold's training rows."""
    scores, y = np.asarray(scores, float), np.asarray(y, int)
    pred = np.zeros(len(y), int)
    for te, tr in template_folds(keys):
        pred[te] = (scores[te] >= fit_threshold(scores[tr], y[tr])).astype(int)
    return pred


def cv_majority(y, keys):
    y = np.asarray(y, int)
    pred = np.zeros(len(y), int)
    for te, tr in template_folds(keys):
        pred[te] = int(y[tr].mean() >= 0.5)
    return pred


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 and len(np.unique(s)) > 1 else math.nan


def strict(raw):
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    raw = str(raw).replace("Ġ", " ").replace("Ċ", "\n")  # undo byte-level BPE (vLLM detokenisation glitch, DeepSeek)
    line = next((ln for ln in raw.splitlines() if ln.strip()), "").strip()
    line = re.sub(r"^\\boxed\{(.*)\}$", r"\1", line.strip("*$ ").strip())
    line = line.strip("*$ .").replace(",", "")
    if re.fullmatch(r"-?\d+", line):
        return str(int(line))
    if re.fullmatch(r"(?i)nan|none|no solution", line):
        return "NaN"
    return None


def attempt_events(samples_parquet, cap):
    """Per-attempt events of a quick-mode run (K10/K13/K17 format): fin = stopped within cap; valid = readiness (own answer if finished,
    else the forced continuation after 'ANSWER:')."""
    d = pd.read_parquet(samples_parquet)
    d["fin"] = d.closed & (d.close_pos.fillna(1e9) <= cap)
    forced = d["forced_raw"] if "forced_raw" in d else pd.Series([None] * len(d))
    d["valid"] = [strict(a) is not None if c else (strict(r) is not None if isinstance(r, str) else False)
                  for c, a, r in zip(d.closed, d.answer, forced)]
    return d[["uid", "sample", "fin", "valid"]]


def mdtable(df):
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join("" if (isinstance(v, float) and math.isnan(v)) else (f"{v:.2f}" if isinstance(v, float) else str(v))
                              for v in r) + " |" for r in df.itertuples(index=False)]
    return chr(10).join([head, sep] + body)
