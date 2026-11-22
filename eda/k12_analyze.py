"""K12 forced-answer analysis (local CPU). Strict parser; pre-registered cuts: quick 2048, think 2048/4096.
    python eda/k12_analyze.py
Features per (model, uid, src, cut): valid = share of K samples with a strict valid answer; modal = modal valid count / K (all samples);
pair = collision prob. among valid (NaN if n_valid < 2); stab = share of samples whose answer is identical at both think cuts.
Evaluated on train-main-v2 own rows (and peer rows); NO validation labels are used.
"""
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data"
PRE = {"quick": [2048], "think": [2048, 4096]}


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


rows = []
for f in glob.glob(str(ROOT / "logbook/raw/k12/**/forced.parquet"), recursive=True):
    d = pd.read_parquet(f)
    d["model"] = Path(f).parent.name
    rows.append(d)
D = pd.concat(rows, ignore_index=True)
# forced == own answer when finished before the cut (no request); else strict-parse the raw forced text
D["ans"] = [strict(r) if isinstance(r, str) else (strict(o) if o is not None else None)
            for r, o in zip(D.forced_raw, D.forced)]
req = D[D.forced_raw.notna()]
print("forced requests:", len(req), "| empty raw:", f"{(req.forced_raw.str.strip() == '').mean():.3f}",
      "| strict-valid:", f"{req.ans.notna().mean():.3f}")
print(req.groupby(["model", "src"]).apply(lambda g: pd.Series({"n": len(g), "empty": (g.forced_raw.str.strip() == "").mean(),
                                                               "valid": g.ans.notna().mean()})).round(3))


MID = {"qwen35_4b": "Qwen/Qwen3.5-4B", "dsr1_qwen3_8b": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
       "skywork_7b": "Skywork/Skywork-OR1-Math-7B", "olmo3_7b_think": "allenai/Olmo-3-7B-Think"}


def feats(g):
    K = g["sample"].nunique()
    a = g.ans.dropna()
    vc = a.value_counts()
    nv = len(a)
    pair = float((vc * (vc - 1)).sum() / (nv * (nv - 1))) if nv >= 2 else np.nan
    return pd.Series({"K": K, "valid": nv / K, "modal": (vc.iloc[0] / K) if nv else 0.0, "pair": pair})


F = D.groupby(["model", "src", "cut", "uid"]).apply(feats).reset_index()
# cross-cut stability for think traces (2048 vs 4096, same sample)
T = D[(D.src == "think") & D.cut.isin([2048, 4096])].pivot_table(index=["model", "uid", "sample"], columns="cut", values="ans", aggfunc="first")
if len(T):
    T["same"] = (T[2048] == T[4096]) & T[2048].notna()
    S = T.groupby(["model", "uid"]).same.mean().rename("stab").reset_index()
    S["src"], S["cut"] = "think", 4096
    F = F.merge(S, on=["model", "uid", "src", "cut"], how="left")
F["model_id"] = F.model.map(MID)
F.to_csv(ROOT / "logbook/eda_outputs/k12_features.csv", index=False)

L = pd.read_parquet(KIT / "labels_train_main_v2.parquet")
L = L[L.label.notna()].copy()
L["y"] = L.label.astype(int)


def auc(y, x):
    ok = x.notna()
    return roc_auc_score(y[ok], x[ok]) if ok.sum() >= 5 and y[ok].nunique() == 2 else np.nan


out = []
for (m, src, cut), g in F.groupby(["model_id", "src", "cut"]):
    own = L[L.model_id == m].merge(g, on="uid")
    peer = L[L.model_id != m].merge(g, on="uid")
    r = {"model": m.split("/")[1][:14], "src": src, "cut": cut, "pre": cut in PRE[src], "n_own": len(own)}
    for f in ["valid", "modal", "pair"] + (["stab"] if "stab" in g and g["stab"].notna().any() else []):
        r[f"own_{f}"] = auc(own.y, own[f])
        r[f"peer_{f}"] = auc(peer.y, peer[f])
    if len(own):
        p = (own.modal >= 0.5).astype(int)  # pre-registered rule: modal mass >= 0.5 -> robust
        r["acc_modal.5"] = f"{(p == own.y).sum()}/{len(own)}"
    out.append(r)
R = pd.DataFrame(out)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
