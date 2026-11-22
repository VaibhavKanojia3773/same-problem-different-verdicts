"""Parse EconLearn's public-template server logs (MIT, (c) Jude Wallis; competitors/EconLearn_.../training/runs) into per-template readings
and evaluate gpt-oss rules on the PUBLIC labelled rows (train-main-v2 via their calib.json). No validation labels are used.
    python eda/econ_public_readings.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "competitors" / "EconLearn_aimo-interp-difficulty-vs-fragility"
# calib.json is not shipped; rebuild it exactly as their training/build_calib.py does, from the 82-row train file they used
P = pd.read_parquet(ROOT / "data" / "train-main-v2" / "old" / "train_2026-09-17.parquet")
stem = lambda t: re.sub(r"\s+", " ", re.sub(r"\d+", "#", t))[:60]  # noqa: E731
first = {}
for t in P.problem:
    first.setdefault(stem(t), t)
texts = list(dict.fromkeys(first[stem(t)] for t in P.problem))
C = P.assign(text=P.problem.map(lambda t: first[stem(t)]), effort=P.reasoning_effort)
C["T"] = C.text.map(lambda t: texts.index(t) + 1)
C = C[C.is_robust.notna()].copy()
C["y"] = C.is_robust.astype(int)  # 1 = robust
print("templates", len(texts), "| labelled rows", len(C))

LINE = re.compile(r"(?:\]\s+)?([a-z_0-9]+) T(\d\d) drop [^|]*\| pair_nat ([\d.]+) natural ([\d.]+)[^|]*\| (.*)$")
recs = []
for f in sorted((E / "training" / "runs").glob("*.log")):
    for ln in open(f, encoding="utf-8", errors="replace"):
        m = LINE.search(ln.strip())
        if m:
            toks = m.group(5).split()
            nat_len = [int(re.match(r"\d+", t).group()) for t in toks if re.match(r"\d+n", t)]
            recs.append(dict(read=m.group(1), T=int(m.group(2)), pair=float(m.group(3)), natural=float(m.group(4)),
                             k=len(toks), tok_med=float(np.median(nat_len)) if nat_len else np.nan, log=f.name))
R = pd.DataFrame(recs)
A = R.groupby(["read", "T"]).agg(pair=("pair", "mean"), natural=("natural", "mean"), tok_med=("tok_med", "mean"),
                                 n_reads=("pair", "size")).reset_index()
W = A.pivot_table(index="T", columns="read", values=["pair", "natural", "tok_med"])
W.columns = [f"{a}:{b}" for a, b in W.columns]
D = C.merge(W.reset_index(), on="T", how="left")
D.to_csv(ROOT / "logbook" / "eda_outputs" / "econ_public_readings.csv", index=False)
print("reads per type:", R.groupby("read").size().to_dict())
print("labelled rows:", D.groupby(["model_id", "effort"]).y.agg(["count", "mean"]).round(2).to_string())

cols = [c for c in W.columns]
out = []
for (m, e), g in D.groupby(["model_id", "effort"]):
    for c in cols:
        v = g[c]
        ok = v.notna()
        if ok.sum() >= 5 and g.y[ok].nunique() == 2:
            x = -v[ok] if c.startswith("tok_med") else v[ok]
            out.append(dict(cfg=f"{m.split('/')[1][:10]}|{e}", feat=c, n=int(ok.sum()), neg=int((g.y[ok] == 0).sum()), auc=roc_auc_score(g.y[ok], x)))
O = pd.DataFrame(out)
pd.set_option("display.width", 200)
print(O.sort_values(["cfg", "auc"], ascending=[True, False]).groupby("cfg").head(6).round(3).to_string(index=False))
def acc(g, c, t):
    p = (g[c] >= t).astype(int); return f"{(p == g.y).sum()}/{len(g)}"
for e, t in [("low", 0.734), ("medium", 0.516)]:
    g = D[(D.model_id == "openai/gpt-oss-120b") & (D.effort == e)]
    print(f"gpt-oss {e}: pair:oss_low_3000 >= {t}: {acc(g, 'pair:oss_low_3000', t)} | values R:", sorted(g[g.y==1]['pair:oss_low_3000'].round(2).tolist()), "S:", sorted(g[g.y==0]['pair:oss_low_3000'].round(2).tolist()))
# perturbation deltas: original low pair minus perturbed low pair
for p in ["oss_low_domain", "oss_low_nosol", "oss_low_renum"]:
    if f"pair:{p}" in D:
        D[f"dpair:{p}"] = D["pair:oss_low_3000"] - D[f"pair:{p}"]
        D[f"dnat:{p}"] = D["natural:oss_low_3000"] - D[f"natural:{p}"]
print("\nperturbation deltas (orig - perturbed), AUC for robust (higher delta = more fragile -> negate):")
for (m, e), g in D.groupby(["model_id", "effort"]):
    row = {}
    for c in [c for c in D.columns if c.startswith("d")]:
        ok = g[c].notna()
        if ok.sum() >= 5 and g.y[ok].nunique() == 2:
            row[c] = round(roc_auc_score(g.y[ok], -g[c][ok]), 3)
    print(f"{m.split('/')[1][:12]}|{e}", row)
