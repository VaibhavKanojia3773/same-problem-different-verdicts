"""One data setup for every method (camera-ready, condition 1 / reviewer V7Tg).    python eda/cv_unified.py

Every method is scored on the SAME labelled public rows (train-main-v2, kit v4) with the SAME folds: leave-one-template-out (numbers
masked, so variants of a problem never sit on both sides). Anything fitted (a threshold, a logistic model, a probe) is refit inside each
training fold. No validation labels are used anywhere.

Methods
  behavioural rule   the configuration's deployed signal (Table 1); the rate threshold is refit inside each fold
  length rule        problem length (characters) with the same refit-threshold protocol, per configuration (text control)
  text3 logistic     pooled logistic on number of characters, count of numbers, length of the longest number (Table 3's text control)
  majority           the training fold's majority label for the configuration
  white-box          prompt-state readouts from kaggle/K18 (robustness probe, label-free difficulty direction), when the features exist

Outputs logbook/eda_outputs/cv_unified/{rows.csv, summary.csv, report.md}
"""
import glob
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data"
RAW = ROOT / "logbook" / "raw"
OUT = ROOT / "logbook" / "eda_outputs" / "cv_unified"
OUT.mkdir(parents=True, exist_ok=True)
ECON = ROOT / "competitors" / "EconLearn_aimo-interp-difficulty-vs-fragility" / "training" / "runs"
REP = []


def md(x=""):
    REP.append(str(x))
    print(x)


def mdtable(df):
    """Markdown table without the optional 'tabulate' dependency."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join("" if (isinstance(v, float) and math.isnan(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v))
                              for v in r) + " |" for r in df.itertuples(index=False)]
    return chr(10).join([head, sep] + body)


# ------------------------------------------------------------------ rows and folds
L = pd.read_parquet(KIT / "labels_train_main_v2.parquet")
L = L[L.label.notna()].copy()
L["y"] = L.label.astype(int)  # 1 = robust
L["cfg"] = [m.split("/")[1] + ("|" + e if "gpt-oss" in m else "") for m, e in zip(L.model_id, L.reasoning_effort)]
P = pd.read_parquet(KIT / "problems.parquet").set_index("uid")
L["text"] = L.uid.map(P.text)

# ------------------------------------------------------------------ signals (one per configuration, as deployed in v9)
SIG, DEPLOYED = {}, {}


def count_within(samples, cap):
    d = pd.read_parquet(samples, columns=["uid", "closed", "close_pos"])
    return (d.closed & (d.close_pos.fillna(1e9) <= cap)).groupby(d.uid).sum().astype(float)


# Qwen: >= 1 of 8 quick attempts (thinking off) stop within 2,048 tokens (K10, seed 1234)
SIG["Qwen3.5-4B"] = count_within(RAW / "k10/qwen35-4b/K10_out/qwen35_4b/samples.parquet", 2048)
DEPLOYED["Qwen3.5-4B"] = 1
# DeepSeek: forced-answer readiness = share of 8 attempts with a strictly valid answer at cut 2,048 (K12; >= 0.25 ~ >= 6 of 24 deployed)
k12 = pd.read_csv(ROOT / "logbook" / "eda_outputs" / "k12_features.csv")
k12 = k12[(k12.model == "dsr1_qwen3_8b") & (k12.src == "quick") & (k12.cut == 2048)].set_index("uid")
SIG["DeepSeek-R1-0528-Qwen3-8B"] = k12.valid.astype(float)
DEPLOYED["DeepSeek-R1-0528-Qwen3-8B"] = 0.25
# Skywork: >= 1 of 4 thinking attempts close within 8,192 tokens (K07)
SIG["Skywork-OR1-Math-7B"] = count_within(glob.glob(str(RAW / "k07/out/skywork/K07_out/*/samples.parquet"))[0], 8192)
DEPLOYED["Skywork-OR1-Math-7B"] = 1
# Olmo: >= 1 of 3 thinking attempts close within the cap (deployed cap 10,240; on the grader the 150 s budget ends at about 7.4k)
olmo = glob.glob(str(RAW / "k07/out/olmo/K07_out/*/samples.parquet"))[0]
SIG["Olmo-3-7B-Think"] = count_within(olmo, 10240)
DEPLOYED["Olmo-3-7B-Think"] = 1
OLMO_EFFECTIVE = {c: count_within(olmo, c) for c in (7000, 7400, 10240)}


# gpt-oss: re-derived from another participant's public per-attempt logs on the same public templates (MIT; see eda/oss_public_rules.py)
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


def nat_within(toks, cap):  # per attempt: "<n>n<..>" = finished naturally after n tokens; other tokens = cut by the clock or the cap
    out = []
    for t in toks:
        m = re.match(r"(\d+)([a-z])", t)
        if m:
            out.append(m.group(2) == "n" and int(m.group(1)) <= cap)
    return out


med = E[E.read == "oss_medium_5000"].groupby("T").toks.sum().map(lambda ts: float(np.mean(nat_within(ts, 3072))))
for eff, s in (("low", low), ("medium", med)):
    rows = L[L.cfg == f"gpt-oss-120b|{eff}"]
    SIG[f"gpt-oss-120b|{eff}"] = pd.Series(rows.tmpl.map(s).values, index=rows.uid.values).dropna()
DEPLOYED["gpt-oss-120b|low"] = 0.734
DEPLOYED["gpt-oss-120b|medium"] = 0.25  # >= 2 of 8
rows_h = L[L.cfg == "gpt-oss-120b|high"]
SIG["gpt-oss-120b|high"] = pd.Series(1.0, index=rows_h.uid.values)  # constant prior "robust"
DEPLOYED["gpt-oss-120b|high"] = 1.0

# optional: independent-seed reruns (kaggle/K17) for the same rules
SEED_RUNS = {}
for f in glob.glob(str(RAW / "k17/**/samples.parquet"), recursive=True):
    tag = Path(f).parent.name  # <short>_k<K>_c<cap>_s<seed>
    SEED_RUNS[tag] = f


# ------------------------------------------------------------------ protocol
def folds(df):
    return [(df.index[df.template_key == g], df.index[df.template_key != g]) for g in df.template_key.unique()]


def fit_threshold(s, y):
    """Rule 'robust iff s >= t'. Choose t maximising training accuracy, then balanced accuracy, then the median tied candidate."""
    cands = np.unique(np.concatenate([np.unique(s), [np.inf]]))
    best, keys = [], None
    for t in cands:
        p = (s >= t).astype(int)
        acc = (p == y).mean()
        tpr = p[y == 1].mean() if (y == 1).any() else 0.0
        tnr = (1 - p[y == 0]).mean() if (y == 0).any() else 0.0
        k = (round(acc, 9), round((tpr + tnr) / 2, 9))
        if keys is None or k > keys:
            keys, best = k, [t]
        elif k == keys:
            best.append(t)
    return best[len(best) // 2]


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 and len(np.unique(s)) > 1 else math.nan


def cv_rule(df, col):
    """Refit-threshold CV of a single signal column on one configuration's rows."""
    pred = pd.Series(np.nan, index=df.index)
    for te, tr in folds(df):
        t = fit_threshold(df.loc[tr, col].values, df.loc[tr, "y"].values)
        pred[te] = (df.loc[te, col] >= t).astype(int)
    return pred


def cv_majority(df):
    pred = pd.Series(np.nan, index=df.index)
    for te, tr in folds(df):
        pred[te] = int(df.loc[tr, "y"].mean() >= 0.5)
    return pred


def text3(texts):
    s = pd.Series(list(texts))
    return np.c_[s.str.len(), s.str.count(r"\d+"), s.map(lambda x: max([len(z) for z in re.findall(r"\d+", x)] or [0]))]


# pooled text3 logistic, out-of-fold over ALL rows with the same template folds (problem-level, as Table 3)
A = L.reset_index(drop=True)
X3 = text3(A.text)
A["text3"] = np.nan
for g in A.template_key.unique():
    te, tr = A.template_key == g, A.template_key != g
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000))
    clf.fit(X3[tr.values], A.y[tr])
    A.loc[te, "text3"] = clf.predict_proba(X3[te.values])[:, 1]
A["length"] = A.text.str.len()


# ------------------------------------------------------------------ white-box readouts (kaggle/K18), optional
def load_states():
    st = {}
    for f in glob.glob(str(RAW / "k18/**/hs_last_sys_solve.npz"), recursive=True):
        z = np.load(f, allow_pickle=True)
        hs = z["hs"].astype(np.float32)
        n_layers = int(z["n_layers"]) if "n_layers" in z.files else hs.shape[1]
        layers = list(z["layers"]) if "layers" in z.files else list(range(hs.shape[1]))
        st[Path(f).parent.name] = (list(z["uids"]), hs, layers, n_layers)
    return st


STATES = load_states()
WB = {}
if STATES:
    ma = pd.read_parquet(KIT / "matharena_difficulty.parquet")
    for enc, (uids, hs, layers, n_layers) in STATES.items():
        idx = {u: i for i, u in enumerate(uids)}
        mid = layers.index(int(round(0.5 * (n_layers - 1))))  # pre-specified: middle layer, last prompt token (no search)
        Xr = hs[[idx[u] for u in A.uid], mid]
        # robustness probe: PCA16 + logistic, refit inside each template fold (pooled over configurations)
        s = np.full(len(A), np.nan)
        for g in A.template_key.unique():
            te, tr = (A.template_key == g).values, (A.template_key != g).values
            clf = make_pipeline(StandardScaler(), PCA(n_components=16, random_state=0),
                                LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
            clf.fit(Xr[tr], A.y.values[tr])
            s[te] = clf.predict_proba(Xr[te])[:, 1]
        WB[f"probe[{enc}]"] = s
        # label-free difficulty direction: ridge from states to MathArena mean accuracy (problems outside the labelled templates)
        if "uid" in ma.columns:
            pool = ma[ma.uid.isin(idx) & ~ma.uid.map(P.template_key).isin(set(L.template_key))]
            md(f"difficulty direction [{enc}]: fit on {len(pool)} MathArena problems outside the labelled templates, layer {layers[mid]} of {n_layers}")
            if len(pool) >= 40:
                tgt = np.log(np.clip(pool.all_models_acc, .02, .98) / (1 - np.clip(pool.all_models_acc, .02, .98)))
                reg = make_pipeline(StandardScaler(), PCA(n_components=32, random_state=0), Ridge(alpha=10.0))
                reg.fit(hs[[idx[u] for u in pool.uid], mid], tgt)
                WB[f"difficulty[{enc}]"] = reg.predict(Xr)
    for k, v in WB.items():
        A[k] = v

# ------------------------------------------------------------------ evaluate
res = []
for cfg in ["Qwen3.5-4B", "DeepSeek-R1-0528-Qwen3-8B", "Skywork-OR1-Math-7B", "Olmo-3-7B-Think",
            "gpt-oss-120b|low", "gpt-oss-120b|medium", "gpt-oss-120b|high"]:
    df = A[A.cfg == cfg].copy()
    df["sig"] = df.uid.map(SIG[cfg])
    n_all = len(df)
    df = df[df.sig.notna()]
    y = df.y.values
    ins = ((df.sig >= DEPLOYED[cfg]).astype(int) == df.y)
    rule = cv_rule(df, "sig")
    maj = cv_majority(df)
    lenr = cv_rule(df, "length")
    r = dict(cfg=cfg, n=len(df), n_rows_total=n_all, robust=int(y.sum()), spurious=int((1 - y).sum()),
             rule_in_sample=int(ins.sum()), rule_cv=int((rule == df.y).sum()), majority_cv=int((maj == df.y).sum()),
             length_cv=int((lenr == df.y).sum()), text3_cv=int(((df.text3 >= 0.5).astype(int) == df.y).sum()),
             auc_rule=auc(y, df.sig.values), auc_length=auc(y, -df.length.values), auc_text3=auc(y, df.text3.values))
    lo, hi = wilson(r["rule_cv"], r["n"])
    r["rule_cv_ci"] = f"[{lo:.2f}, {hi:.2f}]"
    for k in WB:
        sc = df[k].values
        r[f"auc_{k}"] = auc(y, sc)
        df["_wb"] = sc
        r[f"cv_{k}"] = int((cv_rule(df, "_wb") == df.y).sum())
    # +/- one step of the deployed threshold (on the grid of observed signal values), in-sample
    grid = np.unique(df.sig.values)
    if len(grid) > 1:
        j = np.searchsorted(grid, DEPLOYED[cfg])
        lo_t = grid[max(j - 1, 0)]
        hi_t = grid[min(j + 1, len(grid) - 1)] if j < len(grid) and grid[j] == DEPLOYED[cfg] else grid[min(j, len(grid) - 1)]
        r["step_down"] = int(((df.sig >= lo_t).astype(int) == df.y).sum())
        r["step_up"] = int(((df.sig >= hi_t).astype(int) == df.y).sum())
    res.append(r)
R = pd.DataFrame(res)
R.to_csv(OUT / "summary.csv", index=False)
A.drop(columns=["text"]).to_csv(OUT / "rows.csv", index=False)

md("# Unified evaluation: same rows, same leave-one-template-out folds, thresholds refit inside folds\n")
md(f"Labelled public rows: {len(A)} ({int(A.y.sum())} robust), {A.template_key.nunique()} templates. No validation labels used.\n")
cols = ["cfg", "n", "robust", "spurious", "rule_in_sample", "rule_cv", "rule_cv_ci", "majority_cv", "length_cv", "text3_cv",
        "auc_rule", "auc_length", "auc_text3", "step_down", "step_up"] + [c for c in R.columns if c.startswith(("auc_probe", "auc_diff", "cv_probe", "cv_diff"))]
md(mdtable(R[[c for c in cols if c in R.columns]]))
tot = R[["n", "rule_in_sample", "rule_cv", "majority_cv", "length_cv", "text3_cv"]].sum()
md(f"\nPooled over configurations: rule in-sample {tot.rule_in_sample}/{tot.n}, rule CV {tot.rule_cv}/{tot.n} "
   "[{:.2f}, {:.2f}]".format(*wilson(tot.rule_cv, tot.n)) + f", majority CV {tot.majority_cv}/{tot.n}, length rule CV {tot.length_cv}/{tot.n}, text3 CV {tot.text3_cv}/{tot.n}")
for k in WB:
    c = int(R[f"cv_{k}"].sum())
    md(f"Pooled CV accuracy, {k} (threshold refit per configuration and fold): {c}/{tot.n} " + "[{:.2f}, {:.2f}]".format(*wilson(c, tot.n)))
md(f"\nPooled AUC over all rows: text3 {auc(A.y.values, A.text3.values):.3f}; length {auc(A.y.values, -A.length.values):.3f}"
   + "".join(f"; {k} {auc(A.y.values, A[k].values):.3f}" for k in WB))
md("\nOlmo effective cap (in-sample accuracy of >= 1 of 3 closes within c): "
   + ", ".join(f"{c}: {int((((OLMO_EFFECTIVE[c].reindex(A[A.cfg == 'Olmo-3-7B-Think'].uid).fillna(0) >= 1).astype(int)).values == A[A.cfg == 'Olmo-3-7B-Think'].y.values).sum())}/9" for c in OLMO_EFFECTIVE))
if SEED_RUNS:
    md(f"\nSeed reruns found: {sorted(SEED_RUNS)} (see eda/seed_variance.py)")
(OUT / "report.md").write_text("\n".join(REP), encoding="utf-8")
print("\nwrote", OUT)
