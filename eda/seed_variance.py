"""Independent-seed reruns (kaggle/K17) of the deployed rules on the public problems (camera-ready; reviewers V7Tg, LknP, YYXT).
    python eda/seed_variance.py
For each run (model, K, cap, seed): the deployed rule's accuracy on the configuration's labelled public rows, its positive rate on all 41
public problems, and, between runs of the same configuration, how many problems change decision. Readiness = share of attempts with a
strictly valid answer (finished attempts: their own answer; unfinished: the forced continuation after "ANSWER:", 16 greedy tokens).
Also: readiness for Skywork and Qwen (a second and third model), scored with a threshold refit inside leave-one-template-out folds.
No validation labels are used. Earlier Qwen runs K10/K11/K16 shared vLLM seed 1234 and are shown for reference only.
"""
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data"
OUT = ROOT / "logbook" / "eda_outputs" / "seed_variance"
OUT.mkdir(parents=True, exist_ok=True)
L = pd.read_parquet(KIT / "labels_train_main_v2.parquet")
L = L[L.label.notna()].copy()
L["y"] = L.label.astype(int)
REP = []


def md(x=""):
    REP.append(str(x))
    print(x)


def strict(raw):
    """First non-empty line; accept a signed integer (optionally boxed/bolded/$) or NaN; else invalid (None)."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    raw = str(raw).replace("Ġ", " ").replace("Ċ", "\n")
    line = next((ln for ln in raw.splitlines() if ln.strip()), "").strip()
    line = re.sub(r"^\\boxed\{(.*)\}$", r"\1", line.strip("*$ ").strip())
    line = line.strip("*$ .").replace(",", "")
    if re.fullmatch(r"-?\d+", line):
        return str(int(line))
    if re.fullmatch(r"(?i)nan|none|no solution", line):
        return "NaN"
    return None


MODEL = {"qwen35_4b": "Qwen/Qwen3.5-4B", "dsr1_qwen3_8b": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "skywork_7b": "Skywork/Skywork-OR1-Math-7B"}
runs = []
for f in sorted(glob.glob(str(ROOT / "logbook/raw/k17/**/samples.parquet"), recursive=True)):
    tag = Path(f).parent.name
    m = re.match(r"(.+)_k(\d+)_c(\d+)_s(\d+)$", tag)
    short, k, cap, seed = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
    d = pd.read_parquet(f, columns=["uid", "sample", "closed", "close_pos", "answer", "forced_raw"])
    d["fin"] = d.closed & (d.close_pos.fillna(1e9) <= cap)
    d["valid"] = [strict(a) is not None if c else (strict(r) is not None if isinstance(r, str) else False)
                  for c, a, r in zip(d.closed, d.answer, d.forced_raw)]
    g = d.groupby("uid").agg(n=("fin", "size"), fin=("fin", "sum"), valid=("valid", "mean"))
    runs.append(dict(short=short, model=MODEL.get(short, short), k=k, cap=cap, seed=seed, per=g))
# reference Qwen runs with the shared seed (K10, K11 and K16 at the deployed cap)
for name, f in (("K10", "k10/qwen35-4b/K10_out/qwen35_4b"), ("K11", "k11/qwen35-4b/K10_out/qwen35_4b"), ("K16", "k16/train/K16_out/qwen35_4b")):
    d = pd.read_parquet(ROOT / "logbook/raw" / f / "samples.parquet", columns=["uid", "closed", "close_pos"])
    d["fin"] = d.closed & (d.close_pos.fillna(1e9) <= 2048)
    runs.append(dict(short="qwen35_4b", model=MODEL["qwen35_4b"], k=8, cap=2048, seed=f"1234 ({name})",
                     per=d.groupby("uid").agg(n=("fin", "size"), fin=("fin", "sum"))))


def decide(r):
    p = r["per"]
    if r["short"] == "qwen35_4b":
        return (p.fin >= 1).astype(int)
    return (p.valid >= 0.25).astype(int)  # readiness: >= 6 of 24 (deployed DeepSeek rate)


md("# Independent-seed reruns of the deployed rules (public problems; no validation labels)\n")
md("| configuration | rule | seed | public rows correct | positive rate (41 problems) | readiness AUC |")
md("|---|---|---|---|---|---|")
dec = {}
for r in runs:
    pr = decide(r)
    dec.setdefault(r["model"], {})[str(r["seed"])] = pr
    lab = L[L.model_id == r["model"]].set_index("uid")
    j = lab.join(pr.rename("p"), how="inner")
    aucv = ""
    if "valid" in r["per"]:
        jj = lab.join(r["per"].valid, how="inner")
        aucv = f"{roc_auc_score(jj.y, jj.valid):.2f}" if jj.y.nunique() == 2 else ""
    rule = ">= 1 of 8 stop within 2,048" if r["short"] == "qwen35_4b" else f"readiness >= 25% of {r['k']} at {r['cap']:,}"
    md(f"| {r['model'].split('/')[1]} | {rule} | {r['seed']} | {int((j.p == j.y).sum())}/{len(j)} | {pr.mean():.2f} | {aucv} |")

md("\n## Decision changes between runs of the same configuration (all 41 public problems)\n")
for m, dd in dec.items():
    keys = sorted(dd)
    for i in range(len(keys)):
        for k2 in keys[i + 1:]:
            a, b = dd[keys[i]], dd[k2]
            u = a.index.intersection(b.index)
            md(f"- {m.split('/')[1]}: seed {keys[i]} vs {k2}: {int((a[u] != b[u]).sum())} of {len(u)} problems change decision")

# readiness as a general signal: leave-one-template-out with the rate threshold refit inside each fold
md("\n## Readiness on other models (threshold refit inside leave-one-template-out folds)\n")
for r in runs:
    if "valid" not in r["per"] or r["short"] == "dsr1_qwen3_8b":
        continue
    lab = L[L.model_id == r["model"]].set_index("uid").join(r["per"].valid, how="inner").reset_index()
    pred = np.zeros(len(lab), int)
    for g in lab.template_key.unique():
        te, tr = lab.template_key == g, lab.template_key != g
        cands = np.unique(np.r_[lab.valid[tr], np.inf])
        accs = [((lab.valid[tr] >= t).astype(int) == lab.y[tr]).mean() for t in cands]
        t = cands[int(np.argmax(accs))]
        pred[te.values] = (lab.valid[te] >= t).astype(int)
    md(f"- {r['model'].split('/')[1]} (K {r['k']}, seed {r['seed']}): readiness AUC {roc_auc_score(lab.y, lab.valid):.2f}, "
       f"CV accuracy {int((pred == lab.y).sum())}/{len(lab)} (majority {int(max(lab.y.sum(), len(lab) - lab.y.sum()))})")
(OUT / "report.md").write_text("\n".join(REP), encoding="utf-8")
