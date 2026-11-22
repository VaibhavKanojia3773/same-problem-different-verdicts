"""Analyse K07 own-generation samples (local CPU).

    python eda/k07_analyze.py [K07_out_dir ...]      (default: logbook/raw/k07/out/*)

For every (model, problem) and several token caps c, computes behaviour features from the model's own samples
(the cap is applied post hoc: a sample "finished within c" iff its reasoning closed at <= c tokens):
  fin@c       share of samples whose reasoning closed within c tokens
  agree@c     P(two finished-within-c samples give the same answer)   (NaN if < 2 finished)
  modal@c     share of ALL samples whose (finished) answer equals the modal finished answer
  tok_close   median tokens to close (cap-censored)
  lp_mean, lp_q4-lp_q1, wait_per_1k
Then evaluates them against train-main-v2 labels for the SAME model (own rows), leave-one-template-out.
Writes logbook/eda_outputs/k07/{features.csv, report.md}.
"""
import glob
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logbook" / "eda_outputs" / "k07"
OUT.mkdir(parents=True, exist_ok=True)
KIT = ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data"
CAPS = [2048, 4096, 6144, 8192, 10240, 12288, 16384]
REP = []


def md(x=""):
    REPORT_LINE = str(x)
    REP.append(REPORT_LINE)
    print(REPORT_LINE)


dirs = sys.argv[1:] or sorted(glob.glob(str(ROOT / "logbook" / "raw" / "k07" / "out" / "**" / "samples.parquet"), recursive=True))
files = [Path(d) if d.endswith(".parquet") else Path(d) / "samples.parquet" for d in dirs]
S = pd.concat([pd.read_parquet(f).drop(columns=["token_ids"], errors="ignore") for f in files if f.exists()], ignore_index=True)
md(f"# K07 analysis\n\nsamples {len(S)} | models {S.model.value_counts().to_dict()}")

labels = pd.read_parquet(KIT / "labels_train_main_v2.parquet")
lab = labels[labels.label.notna()].copy()
lab["y"] = lab.label.astype(int)


def pair_agree(ans):
    ans = [a for a in ans if a is not None]
    if len(ans) < 2:
        return np.nan
    pairs = list(itertools.combinations(ans, 2))
    return float(np.mean([a == b for a, b in pairs]))


rows = []
for (m, u), g in S.groupby(["model", "uid"]):
    cap_max = g.n_tokens.max() if (g.finish != "stop").any() else None
    r = {"model": m, "uid": u, "n": len(g), "lp_mean": g.lp_mean.mean(), "lp_drift": (g.lp_q4 - g.lp_q1).mean(),
         "wait_per_1k": 1000 * g.n_wait.sum() / max(1, g.n_tokens.sum())}
    cp = g.close_pos.where(g.closed, np.inf).astype(float).values
    r["tok_close_med"] = float(np.median(np.minimum(cp, 20000)))
    for c in CAPS:
        fin = cp <= c
        ans = [a if f else None for a, f in zip(g.answer, fin)]
        r[f"fin@{c}"] = float(fin.mean())
        r[f"agree@{c}"] = pair_agree(ans)
        fa = [a for a in ans if a is not None]
        if fa:
            top = pd.Series(fa).value_counts()
            r[f"modal@{c}"] = float(top.iloc[0] / len(g))
        else:
            r[f"modal@{c}"] = 0.0
    rows.append(r)
F = pd.DataFrame(rows)
F.to_csv(OUT / "features.csv", index=False)

D = lab.merge(F, left_on=["model_id", "uid"], right_on=["model", "uid"], how="inner")
md(f"labelled own rows with samples: {len(D)} | per model {D.model_id.value_counts().to_dict()} | robust {D.y.mean():.2f}\n")

feats = [c for c in F.columns if c not in ("model", "uid", "n")]
res = []
for f in feats:
    v = D[f].astype(float)
    ok = v.notna()
    if ok.sum() >= 8 and D.y[ok].nunique() == 2:
        r = {"feature": f, "n": int(ok.sum()), "AUC_pooled": roc_auc_score(D.y[ok], v[ok])}
        for m, g in D[ok].groupby("model_id"):
            if g.y.nunique() == 2 and len(g) >= 5:
                r[m.split("/")[1][:10]] = roc_auc_score(g.y, g[f].astype(float))
        res.append(r)
R = pd.DataFrame(res).set_index("feature")
md("## Univariate AUC (robust), own-model rows; pooled + per model\n")
md(R.round(3).to_markdown())

# leave-one-template-out logistic on a few pre-chosen feature sets (with fill for NaN agree)
groups = D.template_key.values
y = D.y.values


def loto(cols):
    X = D[cols].astype(float).copy()
    for c in cols:
        X[c] = X[c].fillna(X[c].median() if X[c].notna().any() else 0)
    X = X.values
    p = np.zeros(len(y))
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        if len(np.unique(y[tr])) < 2:
            p[te] = y[tr].mean()
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return {"AUC": roc_auc_score(y, p), "balacc@0.5": balanced_accuracy_score(y, p >= 0.5)}


md("\n## LOTO logistic (own rows, all small models pooled)\n")
out = []
for c in [4096, 8192, 12288, 16384]:
    for cols in [[f"fin@{c}"], [f"agree@{c}"], [f"fin@{c}", f"agree@{c}"], [f"fin@{c}", f"agree@{c}", "tok_close_med"],
                 [f"fin@{c}", f"modal@{c}"]]:
        if all(cc in D for cc in cols):
            out.append({"cap": c, "features": "+".join(cols), **loto(cols)})
md(pd.DataFrame(out).round(3).to_markdown(index=False))
(OUT / "report.md").write_text("\n".join(REP), encoding="utf-8")
print("written", OUT / "report.md")
