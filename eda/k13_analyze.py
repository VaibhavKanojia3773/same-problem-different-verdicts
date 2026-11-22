"""K13 (W4 shift check) analysis, local CPU: v6 quick-mode decisions on harder unseen problems vs train problems.
    python eda/k13_analyze.py
Qwen: v6 rule = >= 1 of 8 attempts finishes within 2048 (thinking off). DeepSeek: >= 2 of 8 attempts give a strict valid answer
(finished, or forced at the cut). K13 ran K = 16 per problem; v6 decisions use the first 8 and the second 8 (two replicates).
Reference: the same rule on train problems (K10/K11 quick runs; K12 forced answers). No validation labels are used.
"""
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def strict(raw):
    """First non-empty line; accept a signed integer (optionally boxed/bolded/$) or NaN; else invalid (None)."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    raw = str(raw).replace("Ġ", " ").replace("Ċ", "\n")  # undo byte-level BPE (vLLM detok glitch, DeepSeek)
    line = next((ln for ln in raw.splitlines() if ln.strip()), "").strip()
    line = re.sub(r"^\\boxed\{(.*)\}$", r"\1", line.strip("*$ ").strip())
    line = line.strip("*$ .").replace(",", "")
    if re.fullmatch(r"-?\d+", line):
        return str(int(line))
    if re.fullmatch(r"(?i)nan|none|no solution", line):
        return "NaN"
    return None


KIT = ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data"
P = pd.read_parquet(KIT / "problems.parquet")[["uid", "sources", "n_chars"]]
rows = []
for f in glob.glob(str(ROOT / "logbook/raw/k13/**/samples.parquet"), recursive=True):
    d = pd.read_parquet(f)
    d["valid"] = [strict(a) is not None if c else (strict(r) is not None if isinstance(r, str) else False)
                  for c, a, r in zip(d.closed, d.answer, d.get("forced_raw", pd.Series([None] * len(d))))]
    rows.append(d)
if not rows:
    sys.exit("no K13 outputs under logbook/raw/k13")
D = pd.concat(rows, ignore_index=True).merge(P, on="uid", how="left")
D["rep"] = (D["sample"] >= 8).astype(int)
D["set"] = np.where(D.sources.str.contains("aimo2025"), "aimo2025", "matharena")


def rule(g, model):
    if model.startswith("Qwen/"):
        return g.closed.sum() >= 1
    return g.valid.sum() >= 2


out = []
for (m, s), g in D.groupby(["model", "set"]):
    per = g.groupby(["uid", "rep"]).apply(lambda x: pd.Series({"pos": rule(x, m), "fin": x.closed.mean(), "valid": x.valid.mean()}))
    by_uid = g.groupby("uid").agg(fin16=("closed", "mean"), valid16=("valid", "mean"))
    out.append({"model": m.split("/")[1][:12], "set": s, "n_prob": g.uid.nunique(), "v6_pos_rate": per.pos.mean().round(3),
                "rep_agree": per.reset_index().pivot(index="uid", columns="rep", values="pos").pipe(lambda w: (w[0] == w[1]).mean()).round(3),
                "fin_mean": by_uid.fin16.mean().round(3), "frac_fin16_0": (by_uid.fin16 == 0).mean().round(3),
                "valid_mean": by_uid.valid16.mean().round(3)})
print(pd.DataFrame(out).to_string(index=False))
print("\nReference on train problems (all 41, K10/K11 quick + K12 forced): see logbook/20 (Qwen quick >= 1/8 positive share; DeepSeek >= 2/8 valid share 40%).")
