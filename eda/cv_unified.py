"""One data setup for every method (camera-ready condition 1, reviewer V7Tg).    python eda/cv_unified.py

Every method is scored on the SAME 80 labelled public rows (train-main-v2, kit v4) with the SAME leave-one-template-out folds
(eda/protocol.py). Nothing fitted ever sees the test fold's labels:
  * label-free scores (behavioural readings, problem length, the difficulty direction): only the per-configuration threshold is fitted, on
    the training rows of each fold;
  * supervised scores (text-control logistic, robustness probe): NESTED. For each outer fold the model is fitted on the training rows; its
    per-configuration threshold is fitted on inner out-of-fold scores of those training rows (leave-one-template-out inside the training
    rows); the outer model and that threshold then score the test rows.
Accuracy is reported for the frozen deployed threshold (behavioural rules only) and for thresholds refit inside folds; AUC is
threshold-free. No validation labels are used.

Behavioural evidence comes in labelled sources:
  fresh seed 101 / 202   kaggle/K17 independent reruns at the deployed settings (Qwen K 8; DeepSeek K 24 with 16 forced tokens)  PRIMARY
  calibration run        the run each threshold was chosen on (Qwen K10 seed 1234; DeepSeek K12, 8 saved attempts, 40 forced tokens)
  single run             Skywork / Olmo (K07) and gpt-oss (a participant's public logs): only one run exists
Resampled estimates (conditional on the attempt pool) are in eda/resample_runs.py.
Outputs logbook/eda_outputs/cv_unified/{summary.csv, pooled.csv, report.md}
"""
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import attempt_events, auc, cv_majority, cv_threshold, fit_threshold, mdtable, template_folds, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data"
RAW = ROOT / "logbook" / "raw"
OUT = ROOT / "logbook" / "eda_outputs" / "cv_unified"
OUT.mkdir(parents=True, exist_ok=True)
ECON = ROOT / "competitors" / "EconLearn_aimo-interp-difficulty-vs-fragility" / "training" / "runs"
CFGS = ["Qwen3.5-4B", "DeepSeek-R1-0528-Qwen3-8B", "Skywork-OR1-Math-7B", "Olmo-3-7B-Think",
        "gpt-oss-120b|low", "gpt-oss-120b|medium", "gpt-oss-120b|high"]
REP = []


def md(x=""):
    REP.append(str(x))
    print(x)


# ------------------------------------------------------------------ rows
L = pd.read_parquet(KIT / "labels_train_main_v2.parquet")
L = L[L.label.notna()].copy()
L["y"] = L.label.astype(int)  # 1 = robust
L["cfg"] = [m.split("/")[1] + ("|" + e if "gpt-oss" in m else "") for m, e in zip(L.model_id, L.reasoning_effort)]
P = pd.read_parquet(KIT / "problems.parquet").set_index("uid")
L["text"] = L.uid.map(P.text)


def count_within(samples, cap):
    d = pd.read_parquet(samples, columns=["uid", "closed", "close_pos"])
    return (d.closed & (d.close_pos.fillna(1e9) <= cap)).groupby(d.uid).sum().astype(float)


# ------------------------------------------------------------------ calibration-run signals (the runs each v9 threshold was chosen on)
SIG, DEPLOYED = {}, {}
SIG["Qwen3.5-4B"] = count_within(RAW / "k10/qwen35-4b/K10_out/qwen35_4b/samples.parquet", 2048)  # stops of 8 within 2,048
DEPLOYED["Qwen3.5-4B"] = 1
k12 = pd.read_csv(ROOT / "logbook" / "eda_outputs" / "k12_features.csv")  # written by eda/k12_analyze.py
k12 = k12[(k12.model == "dsr1_qwen3_8b") & (k12.src == "quick") & (k12.cut == 2048)].set_index("uid")
SIG["DeepSeek-R1-0528-Qwen3-8B"] = k12.valid.astype(float)  # readiness share of 8
DEPLOYED["DeepSeek-R1-0528-Qwen3-8B"] = 0.25
SIG["Skywork-OR1-Math-7B"] = count_within(glob.glob(str(RAW / "k07/out/skywork/K07_out/*/samples.parquet"))[0], 8192)
DEPLOYED["Skywork-OR1-Math-7B"] = 1
olmo = glob.glob(str(RAW / "k07/out/olmo/K07_out/*/samples.parquet"))[0]
SIG["Olmo-3-7B-Think"] = count_within(olmo, 10240)
DEPLOYED["Olmo-3-7B-Think"] = 1
OLMO_EFFECTIVE = {c: count_within(olmo, c) for c in (7000, 7400, 10240)}


def stem(t):
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", t))[:60]


LINE = re.compile(r"(?:\]\s+)?([a-z_0-9]+) T(\d\d) drop [^|]*\| pair_nat ([\d.]+) natural ([\d.]+)[^|]*\| (.*)$")
recs = []
for f in sorted(ECON.glob("*.log")):
    for ln in open(f, encoding="utf-8", errors="replace"):
        m = LINE.search(ln.strip())
        if m:
            recs.append(dict(read=m.group(1), T=int(m.group(2)), pair=float(m.group(3)), toks=m.group(5).split()))
E = pd.DataFrame(recs)
old = pd.read_parquet(ROOT / "data" / "train-main-v2" / "old" / "train_2026-09-17.parquet")
first = {}
for t in old.problem:
    first.setdefault(stem(t), t)
texts = list(dict.fromkeys(first[stem(t)] for t in old.problem))
T_OF_STEM = {stem(t): i + 1 for i, t in enumerate(texts)}
L["tmpl"] = L.text.map(lambda t: T_OF_STEM.get(stem(t)))
low = E[E.read == "oss_low_3000"].groupby("T").pair.mean()


def nat_within(toks, cap):  # "<n>n<..>" = finished naturally after n tokens; any other token = cut by the clock or the cap
    return [m.group(2) == "n" and int(m.group(1)) <= cap for m in (re.match(r"(\d+)([a-z])", t) for t in toks) if m]


med = E[E.read == "oss_medium_5000"].groupby("T").toks.sum().map(lambda ts: float(np.mean(nat_within(ts, 3072))))
for eff, s in (("low", low), ("medium", med)):
    rows = L[L.cfg == f"gpt-oss-120b|{eff}"]
    SIG[f"gpt-oss-120b|{eff}"] = pd.Series(rows.tmpl.map(s).values, index=rows.uid.values).dropna()
DEPLOYED["gpt-oss-120b|low"] = 0.734
DEPLOYED["gpt-oss-120b|medium"] = 0.25  # >= 2 of 8
rows_h = L[L.cfg == "gpt-oss-120b|high"]
SIG["gpt-oss-120b|high"] = pd.Series(1.0, index=rows_h.uid.values)  # constant prior "robust"
DEPLOYED["gpt-oss-120b|high"] = 1.0

# ------------------------------------------------------------------ fresh-seed signals (kaggle/K17), the primary repeat evidence
FRESH = {}  # (cfg, seed) -> per-uid signal on the deployed scale
for f in sorted(glob.glob(str(RAW / "k17/**/samples.parquet"), recursive=True)):
    m = re.match(r"(.+)_k(\d+)_c(\d+)_s(\d+)$", Path(f).parent.name)
    short, k, cap, seed = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
    ev = attempt_events(f, cap)
    if short == "qwen35_4b":
        FRESH[("Qwen3.5-4B", seed)] = ev.groupby("uid").fin.sum().astype(float)
    elif short == "dsr1_qwen3_8b":
        FRESH[("DeepSeek-R1-0528-Qwen3-8B", seed)] = ev.groupby("uid").valid.mean()
SEEDS = sorted({s for _, s in FRESH})

# ------------------------------------------------------------------ problem-level controls and internal readouts
A = L.reset_index(drop=True)
KEYS = A.template_key.values
Y = A.y.values
A["length"] = -A.text.str.len()  # sign: shorter = more often robust (fixed in advance, label-free)


def text3(texts):
    s = pd.Series(list(texts))
    return np.c_[s.str.len(), s.str.count(r"\d+"), s.map(lambda x: max([len(z) for z in re.findall(r"\d+", x)] or [0]))]


def nested_supervised(X, make_model):
    """Outer leave-one-template-out; per-configuration thresholds from INNER out-of-fold scores of the outer training rows.
    Returns (outer out-of-fold scores, out-of-fold predictions)."""
    score, pred = np.zeros(len(A)), np.zeros(len(A), int)
    for te, tr in template_folds(KEYS):
        idx_tr = np.where(tr)[0]
        inner = np.zeros(len(idx_tr))
        for ite, itr in template_folds(KEYS[idx_tr]):
            mdl = make_model().fit(X[idx_tr[itr]], Y[idx_tr[itr]])
            inner[ite] = mdl.predict_proba(X[idx_tr[ite]])[:, 1]
        mdl = make_model().fit(X[tr], Y[tr])
        score[te] = mdl.predict_proba(X[te])[:, 1]
        for c in A.cfg[te].unique():
            tr_c = A.cfg.values[idx_tr] == c
            t = fit_threshold(inner[tr_c], Y[idx_tr][tr_c]) if tr_c.any() else 0.5
            sel = te & (A.cfg.values == c)
            pred[sel] = (score[sel] >= t).astype(int)
    return score, pred


SUPERVISED = {}
X3 = text3(A.text).astype(float)
SUPERVISED["text control (3 counts, logistic)"] = nested_supervised(
    X3, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000)))
LABEL_FREE = {"problem length": A.length.values}

STATES = {}
for f in glob.glob(str(RAW / "k18/**/hs_last_sys_solve.npz"), recursive=True):
    z = np.load(f, allow_pickle=True)
    hs = z["hs"].astype(np.float32)
    n_layers = int(z["n_layers"]) if "n_layers" in z.files else hs.shape[1]
    layers = list(z["layers"]) if "layers" in z.files else list(range(hs.shape[1]))
    STATES[Path(f).parent.name] = (list(z["uids"]), hs, layers, n_layers)
ENC = {"dsr1_qwen3_8b": "DeepSeek", "skywork_7b": "Skywork"}
ma = pd.read_parquet(KIT / "matharena_difficulty.parquet")
for enc, (uids, hs, layers, n_layers) in sorted(STATES.items()):
    idx = {u: i for i, u in enumerate(uids)}
    mid = layers.index(int(round(0.5 * (n_layers - 1))))  # pre-specified middle layer, last prompt token (no search)
    Xr = hs[[idx[u] for u in A.uid], mid]
    SUPERVISED[f"robustness probe, {ENC[enc]} states"] = nested_supervised(
        Xr, lambda: make_pipeline(StandardScaler(), PCA(n_components=16, random_state=0),
                                  LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)))
    pool = ma[ma.uid.isin(idx) & ~ma.uid.map(P.template_key).isin(set(L.template_key))]
    tgt = np.log(np.clip(pool.all_models_acc, .02, .98) / (1 - np.clip(pool.all_models_acc, .02, .98)))
    reg = make_pipeline(StandardScaler(), PCA(n_components=32, random_state=0), Ridge(alpha=10.0))
    reg.fit(hs[[idx[u] for u in pool.uid], mid], tgt)
    LABEL_FREE[f"difficulty direction, {ENC[enc]} states"] = reg.predict(Xr)
    md(f"difficulty direction [{ENC[enc]}]: fit on {len(pool)} MathArena problems outside the labelled templates, layer {layers[mid]} of {n_layers}")


# ------------------------------------------------------------------ behavioural rules per configuration and source
def eval_rule(cfg, sig, source):
    df = A[A.cfg == cfg].copy()
    df["sig"] = df.uid.map(sig)
    df = df[df.sig.notna()]
    y, k = df.y.values, df.template_key.values
    frozen = int((((df.sig >= DEPLOYED[cfg] - 1e-9).astype(int)).values == y).sum())
    refit = int((cv_threshold(df.sig.values, y, k) == y).sum())
    return dict(cfg=cfg, source=source, n=len(df), robust=int(y.sum()), spurious=int(len(y) - y.sum()), frozen=frozen, refit=refit,
                majority=int((cv_majority(y, k) == y).sum()), auc=auc(y, df.sig.values))


rows = []
for cfg in CFGS:
    single = cfg not in ("Qwen3.5-4B", "DeepSeek-R1-0528-Qwen3-8B")
    rows.append(eval_rule(cfg, SIG[cfg], "single run" if single else "calibration run"))
    for s in SEEDS:
        if (cfg, s) in FRESH:
            rows.append(eval_rule(cfg, FRESH[(cfg, s)], f"fresh seed {s}"))
R = pd.DataFrame(rows)
R.to_csv(OUT / "summary.csv", index=False)


# pooled evidence sets: each fresh seed (Qwen and DeepSeek from that seed, other configurations from their single run) and the calibration runs
def pooled(source_for):
    sub = pd.concat([R[(R.cfg == c) & (R.source == source_for(c))] for c in CFGS])
    return sub[["n", "frozen", "refit", "majority"]].sum()


sets = {"calibration runs (as submitted)": lambda c: "single run" if c not in ("Qwen3.5-4B", "DeepSeek-R1-0528-Qwen3-8B") else "calibration run"}
for s in SEEDS:
    sets[f"fresh seed {s} for Qwen and DeepSeek"] = (lambda s: lambda c: f"fresh seed {s}" if c in ("Qwen3.5-4B", "DeepSeek-R1-0528-Qwen3-8B") else "single run")(s)
PO = pd.DataFrame([{"evidence": k, **pooled(f).to_dict()} for k, f in sets.items()])


# problem-level methods pooled over all rows (same folds)
def per_cfg_refit(score):
    pred = np.zeros(len(A), int)
    for c in CFGS:
        m = (A.cfg == c).values
        pred[m] = cv_threshold(score[m], Y[m], KEYS[m])
    return pred


CTRL = [{"method": "majority label of the training fold", "correct": int(sum((cv_majority(Y[(A.cfg == c).values], KEYS[(A.cfg == c).values]) == Y[(A.cfg == c).values]).sum() for c in CFGS)), "auc": np.nan}]
for name, sc in LABEL_FREE.items():
    CTRL.append({"method": name, "correct": int((per_cfg_refit(sc) == Y).sum()), "auc": auc(Y, sc)})
for name, (sc, pr) in SUPERVISED.items():
    CTRL.append({"method": name + " (nested)", "correct": int((pr == Y).sum()), "auc": auc(Y, sc)})
C = pd.DataFrame(CTRL)
C["ci95"] = [("[{:.2f}, {:.2f}]".format(*wilson(k, len(A)))) for k in C.correct]
PO["refit_ci95"] = [("[{:.2f}, {:.2f}]".format(*wilson(k, n))) for k, n in zip(PO.refit, PO.n)]
PO.to_csv(OUT / "pooled.csv", index=False)
C.to_csv(OUT / "controls.csv", index=False)

md("\n# Unified evaluation: 80 public rows, leave-one-template-out, nothing fitted on the test fold\n")
md(f"Rows {len(A)} ({int(Y.sum())} robust), {A.template_key.nunique()} templates; templates with mixed labels across configurations: "
   f"{int((L.groupby('template_key').label.nunique() > 1).sum())}; exact prompts with mixed labels: {int((L.groupby('uid').label.nunique() > 1).sum())}.\n")
md("## Behavioural rules by configuration and evidence source\n")
md(mdtable(R))
md("\n## Pooled over the seven configurations\n")
md(mdtable(PO))
md("\n## Problem-level controls and internal readouts (pooled over configurations; thresholds per configuration)\n")
md(mdtable(C))
ol = A[A.cfg == "Olmo-3-7B-Think"]
md("\nOlmo effective cap (frozen rule >= 1 of 3 closes within c): " + ", ".join(
    f"{c}: {int((((OLMO_EFFECTIVE[c].reindex(ol.uid).fillna(0) >= 1).astype(int)).values == ol.y.values).sum())}/{len(ol)}" for c in OLMO_EFFECTIVE))
(OUT / "report.md").write_text("\n".join(REP), encoding="utf-8")
