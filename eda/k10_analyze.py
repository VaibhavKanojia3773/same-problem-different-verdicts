"""Analyse K10 quick-finish (thinking off, K x 2k) samples vs own labels (local CPU).
    python eda/k10_analyze.py
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data"
files = glob.glob(str(ROOT / "logbook" / "raw" / "k10" / "**" / "samples.parquet"), recursive=True)
S = pd.concat([pd.read_parquet(f).drop(columns=["token_ids"]) for f in files], ignore_index=True)
lab = pd.read_parquet(KIT / "labels_train_main_v2.parquet")
lab = lab[lab.label.notna()].copy()
lab["y"] = lab.label.astype(int)
gold = None
for f in KIT.glob("*.parquet"):
    d = pd.read_parquet(f)
    if "uid" in d and "answer" in d and f.name != "labels_train_main_v2.parquet":
        gold = d[["uid", "answer"]].drop_duplicates("uid").rename(columns={"answer": "gold"})
        print("gold from", f.name)
        break


def norm(a):
    if a is None or (isinstance(a, float) and np.isnan(a)):
        return None
    return str(a).strip().replace(" ", "").rstrip(".")


rows = []
for (m, u), g in S.groupby(["model", "uid"]):
    ans = [norm(a) if c else None for a, c in zip(g.answer, g.closed)]
    fa = [a for a in ans if a]
    top = pd.Series(fa).value_counts() if fa else pd.Series(dtype=int)
    r = {"model": m, "uid": u, "n": len(g), "fin": g.closed.mean(), "tok_med": g.n_tokens.median(),
         "modal": (top.iloc[0] / len(g)) if fa else 0.0, "n_distinct": len(top), "modal_ans": top.index[0] if fa else None,
         "lp_mean": g.lp_mean.mean(), "wait": g.n_wait.mean()}
    rows.append(r)
F = pd.DataFrame(rows)
if gold is not None:
    F = F.merge(gold, on="uid", how="left")
    F["gold"] = F.gold.map(norm)
    F["modal_correct"] = (F.modal_ans == F.gold).astype(float)
print(F.groupby("model")[["fin", "tok_med", "modal", "n_distinct"]].describe().T.round(2).to_string())

D = lab.merge(F, left_on=["model_id", "uid"], right_on=["model", "uid"])
feats = ["fin", "modal", "n_distinct", "tok_med", "lp_mean", "wait"] + (["modal_correct"] if gold is not None else [])
print("\n## own rows", D.groupby("model_id").y.agg(["count", "mean"]).to_string())
for m, g in D.groupby("model_id"):
    print(f"\n### {m}")
    print(g[["uid", "y", "max_drop"] + feats].sort_values("modal").round(3).to_string(index=False))
    for f in feats:
        if g.y.nunique() == 2 and g[f].notna().all():
            print(f"  AUC {f}: {roc_auc_score(g.y, g[f]):.3f}")
# peer view: same problem, labels of other models (problem-level)
P = lab.merge(F, on="uid")
P = P[P.model_id != P.model]
print("\n## peer rows (labels of OTHER configs on same problem)")
for m, g in P.groupby("model"):
    print(m, len(g), {f: round(roc_auc_score(g.y, g[f]), 3) for f in feats if g[f].notna().all()})
