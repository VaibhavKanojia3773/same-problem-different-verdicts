"""White-box probe analysis on K08 hidden states (local CPU).

    python eda/k08_probe.py logbook/raw/k08out/K08_out

Question: does the hidden state after the first g generated tokens predict (a) whether this trace will close within the
cap (label-free target, every sample) and (b) the configuration's robustness label (own labelled rows)?
Leave-one-PROBLEM-out logistic (C small) per model x offset x layer. Writes logbook/eda_outputs/k08/report.md.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
IN = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logbook" / "raw" / "k08out" / "K08_out"
OUT = ROOT / "logbook" / "eda_outputs" / "k08"
OUT.mkdir(parents=True, exist_ok=True)
labels = pd.read_parquet(ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data" / "labels_train_main_v2.parquet")
REP = []


def md(x=""):
    REP.append(str(x))
    print(x)


def lopo_scores(X, y, groups, C=0.05, k=32):
    p = np.full(len(y), np.nan)
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        if len(np.unique(y[tr])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), PCA(n_components=min(k, tr.sum() - 1), random_state=0),
                            LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
        clf.fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


md("# K08 white-box probe report\n")
for npz in sorted(IN.glob("*.npz")):
    short = npz.stem
    Z = np.load(npz)
    H, offs, layers = Z["H"].astype(np.float32), Z["offs"], Z["layers"]
    meta = pd.read_csv(IN / f"{short}_meta.csv")
    model = meta.model.iloc[0]
    cp = meta.close_pos.fillna(1e9).values
    caps = [8192, 10240, 16384]
    md(f"## {short}: {H.shape} (samples, offsets {offs.tolist()}, layers {layers.tolist()}, D)")
    lab = labels[labels.model_id == model].set_index("uid")
    groups = meta.uid.values
    rows = []
    for cap in caps:
        y = (cp <= cap).astype(int)
        if y.sum() < 4 or (1 - y).sum() < 4:
            md(f"- target close<={cap}: positives {y.sum()}/{len(y)} -> skipped")
            continue
        for oi, off in enumerate(offs):
            for li in range(0, len(layers), 2):
                # only consider samples that have not closed before this offset (otherwise the target leaks)
                keep = cp > off
                X = H[keep, oi, li, :]
                p = lopo_scores(X, y[keep], groups[keep])
                ok = ~np.isnan(p)
                if ok.sum() < 10 or len(np.unique(y[keep][ok])) < 2:
                    continue
                auc_s = roc_auc_score(y[keep][ok], p[ok])
                # problem-level aggregation vs own robustness label
                dfp = pd.DataFrame({"uid": groups[keep][ok], "p": p[ok]}).groupby("uid").p.mean()
                lr = lab.reindex(dfp.index).is_robust
                m = lr.notna()
                auc_r = roc_auc_score(lr[m].astype(int), dfp[m]) if m.sum() >= 5 and lr[m].nunique() == 2 else np.nan
                rows.append({"target": f"close<={cap}", "offset": int(off), "layer": int(layers[li]), "n": int(ok.sum()),
                             "pos_rate": float(y[keep][ok].mean()), "AUC_sample(close)": auc_s, "AUC_problem(robust)": auc_r,
                             "n_lab": int(m.sum())})
    R = pd.DataFrame(rows)
    if len(R):
        R.to_csv(OUT / f"{short}_probe.csv", index=False)
        md(R.groupby(["target", "offset"])[["AUC_sample(close)", "AUC_problem(robust)"]].agg(["mean", "max"]).round(3).to_markdown())
    md("")
(OUT / "report.md").write_text("\n".join(REP), encoding="utf-8")
print("written", OUT / "report.md")
