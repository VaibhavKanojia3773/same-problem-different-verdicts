"""K16 analysis (local CPU): Qwen quick mode (thinking off) with cap 4096 instead of 2048 — does a longer quick attempt recover recall?
    python eda/k16_analyze.py
Per problem and cut c in {2048, 3072, 4096}: share of the K = 8 attempts that finished within c tokens. Candidate rules "≥ m of 8 finish
within c" are scored on Qwen's own train-main-v2 rows (labels) and their positive rate is reported on the K13 hard set (no labels).
No validation labels are used.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data"
L = pd.read_parquet(KIT / "labels_train_main_v2.parquet")
L = L[(L.model_id == "Qwen/Qwen3.5-4B") & L.label.notna()][["uid", "label"]]
P = pd.read_parquet(KIT / "problems.parquet")[["uid", "sources"]]

runs = {}
for f in glob.glob(str(ROOT / "logbook/raw/k16/**/samples.parquet"), recursive=True):
    d = pd.read_parquet(f, columns=["uid", "sample", "closed", "close_pos", "n_tokens"])
    runs["hard" if "hard" in f else "train"] = d
CUTS = [2048, 3072, 4096]


def table(d):
    out = {}
    for c in CUTS:
        fin = d.closed & (d.close_pos.fillna(1e9) <= c)
        out[c] = fin.groupby(d.uid).sum()
    return pd.DataFrame(out)


rows = []
for name, d in runs.items():
    T = table(d)
    if name == "train":
        T = T.join(L.set_index("uid"), how="inner")
        print(f"train own rows: {len(T)} ({int(T.label.sum())} robust)")
        print(T.sort_values("label").to_string())
        for c in CUTS:
            print(f"  AUC finish count @{c}: {roc_auc_score(T.label, T[c]):.3f}")
    for c in CUTS:
        for m in (1, 2, 3):
            r = {"set": name, "cut": c, "m": m, "pos_rate": round(float((T[c] >= m).mean()), 3)}
            if name == "train":
                r["acc"] = f"{int(((T[c] >= m).astype(int) == T.label).sum())}/{len(T)}"
            rows.append(r)
R = pd.DataFrame(rows)
print(R.pivot_table(index=["cut", "m"], columns="set", values="pos_rate").join(
    R[R.set == "train"].set_index(["cut", "m"])["acc"]).to_string())
