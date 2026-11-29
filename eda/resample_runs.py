"""Resampled deployed-size runs (camera-ready; supporting evidence only).    python eda/resample_runs.py

Draws K attempts per problem without replacement from an attempt POOL and applies the deployed rule (Qwen: >= 1 of 8 stop within
2,048 tokens; DeepSeek: readiness >= 25% of 24). The estimate is CONDITIONAL ON THE POOL: simulated runs add no independent seeds, no new
labelled problems and no evidence about unseen configurations. Reported: mean and 5-95th percentile of the frozen-rule accuracy and AUC.
Pools are labelled by their attempt sources:
  fresh          kaggle/K17 seeds 101 and 202 only (Qwen 16, DeepSeek 48 attempts per problem)               primary
  fresh + calib  adds the calibration run (Qwen K10 seed 1234: 24 attempts per problem)                       includes the optimistic run
No validation labels are used.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import attempt_events, auc, mdtable  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data"
RAW = ROOT / "logbook" / "raw"
OUT = ROOT / "logbook" / "eda_outputs" / "resample_runs"
OUT.mkdir(parents=True, exist_ok=True)
B = 2000
L = pd.read_parquet(KIT / "labels_train_main_v2.parquet")
L = L[L.label.notna()].copy()
L["y"] = L.label.astype(int)


def pool(files, cap, col):
    return pd.concat([attempt_events(f, cap)[["uid", col]].rename(columns={col: "ev"}) for f in files])


fresh_q = sorted(glob.glob(str(RAW / "k17/**/qwen35_4b_k8_c2048_s*/samples.parquet"), recursive=True))
fresh_d = sorted(glob.glob(str(RAW / "k17/**/dsr1_qwen3_8b_k24_c2048_s*/samples.parquet"), recursive=True))
k10 = [str(RAW / "k10/qwen35-4b/K10_out/qwen35_4b/samples.parquet")]
SPECS = [("Qwen3.5-4B", "Qwen/Qwen3.5-4B", "fresh", fresh_q, "fin", 8, lambda r: r >= 1 / 8 - 1e-9),
         ("Qwen3.5-4B", "Qwen/Qwen3.5-4B", "fresh + calib", fresh_q + k10, "fin", 8, lambda r: r >= 1 / 8 - 1e-9),
         ("DeepSeek-R1-0528-Qwen3-8B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "fresh", fresh_d, "valid", 24, lambda r: r >= 0.25 - 1e-9)]
rng = np.random.default_rng(0)
rows = []
for cfg, mid, src, files, col, K, rule in SPECS:
    X = pool(files, 2048, col)
    lab = L[L.model_id == mid].set_index("uid")
    g = {u: v.ev.values for u, v in X.groupby("uid") if u in lab.index}
    y = lab.loc[list(g)].y.values
    full = np.array([g[u].mean() for u in g])
    accs, aucs = [], []
    for _ in range(B):
        r = np.array([rng.choice(v, size=K, replace=False).mean() for v in g.values()])
        accs.append(int((rule(r).astype(int) == y).sum()))
        aucs.append(auc(y, r))
    a, u = np.array(accs), np.array([x for x in aucs if not np.isnan(x)])
    rows.append(dict(cfg=cfg, pool=src, attempts_per_problem=int(np.median([len(v) for v in g.values()])), K=K, n=len(y),
                     majority=int(max(y.sum(), len(y) - y.sum())), frozen_mean=round(a.mean(), 2),
                     frozen_p5_p95=f"{np.percentile(a, 5):.0f}-{np.percentile(a, 95):.0f}", auc_mean=round(u.mean(), 2),
                     auc_p5_p95=f"{np.percentile(u, 5):.2f}-{np.percentile(u, 95):.2f}", auc_whole_pool=round(auc(y, full), 3)))
R = pd.DataFrame(rows)
R.to_csv(OUT / "summary.csv", index=False)
txt = "# Resampled deployed-size runs (conditional on the attempt pool; supporting evidence only)\n\n" + mdtable(R)
(OUT / "report.md").write_text(txt, encoding="utf-8")
print(txt)
