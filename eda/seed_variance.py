"""Independent-seed reruns (kaggle/K17) of the deployed rules on the public problems (camera-ready; reviewers V7Tg, LknP, YYXT).
    python eda/seed_variance.py
Per run: frozen-rule accuracy on the configuration's labelled public rows, positive rate on all public problems of the run, AUC of the
underlying rate, and the number of problems whose decision changes between runs of the same configuration. Readiness on a second and third
model (Skywork, Qwen) tests whether the signal transfers. Thresholds refit inside folds use eda/protocol.py.
Backend note: K17 ran vLLM fp16 on Kaggle T4s (Qwen with vLLM 0.32.0, DeepSeek/Skywork 0.34.0); the grader uses HF transformers bf16.
Qwen runs K10/K11/K16 shared vLLM seed 1234 and are listed for reference only. No validation labels are used.
"""
import glob
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import attempt_events, auc, cv_threshold, mdtable  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data"
OUT = ROOT / "logbook" / "eda_outputs" / "seed_variance"
OUT.mkdir(parents=True, exist_ok=True)
L = pd.read_parquet(KIT / "labels_train_main_v2.parquet")
L = L[L.label.notna()].copy()
L["y"] = L.label.astype(int)
MODEL = {"qwen35_4b": "Qwen/Qwen3.5-4B", "dsr1_qwen3_8b": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "skywork_7b": "Skywork/Skywork-OR1-Math-7B"}

runs = []
for f in sorted(glob.glob(str(ROOT / "logbook/raw/k17/**/samples.parquet"), recursive=True)):
    m = re.match(r"(.+)_k(\d+)_c(\d+)_s(\d+)$", Path(f).parent.name)
    short, k, cap, seed = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    ev = attempt_events(f, cap)
    runs.append(dict(model=MODEL[short], short=short, k=k, seed=seed, fin=ev.groupby("uid").fin.sum(), ready=ev.groupby("uid").valid.mean()))
for name, f in (("K10", "k10/qwen35-4b/K10_out/qwen35_4b"), ("K11", "k11/qwen35-4b/K10_out/qwen35_4b"), ("K16", "k16/train/K16_out/qwen35_4b")):
    ev = attempt_events(ROOT / "logbook/raw" / f / "samples.parquet", 2048)
    runs.append(dict(model=MODEL["qwen35_4b"], short="qwen35_4b", k=8, seed=f"1234 ({name}, shared)", fin=ev.groupby("uid").fin.sum(), ready=None))

rows, dec = [], {}
for r in runs:
    deployed = r["short"] == "qwen35_4b"
    sig = r["fin"] if deployed else r["ready"]
    thr = 1 if deployed else 0.25
    pred = (sig >= thr - 1e-9).astype(int)
    dec.setdefault(r["model"], {})[r["seed"]] = pred
    lab = L[L.model_id == r["model"]].set_index("uid").join(sig.rename("s"), how="inner")
    rule = ">= 1 of 8 stop within 2,048 (deployed)" if deployed else f"readiness >= 25% of {r['k']}" + (" (deployed)" if r["short"] == "dsr1_qwen3_8b" else " (transfer test)")
    row = dict(model=r["model"].split("/")[1], rule=rule, seed=r["seed"], correct=f"{int(((lab.s >= thr - 1e-9).astype(int) == lab.y).sum())}/{len(lab)}",
               majority=int(max(lab.y.sum(), len(lab) - lab.y.sum())), auc=round(auc(lab.y, lab.s), 2), positive_rate=round(pred.mean(), 2))
    if r["ready"] is not None and r["short"] != "dsr1_qwen3_8b":
        lr = L[L.model_id == r["model"]].set_index("uid").join(r["ready"].rename("s"), how="inner")
        row["readiness_auc"] = round(auc(lr.y, lr.s), 2)
        row["readiness_refit"] = f"{int((cv_threshold(lr.s.values, lr.y.values, lr.template_key.values) == lr.y.values).sum())}/{len(lr)}"
    rows.append(row)
R = pd.DataFrame(rows)
R.to_csv(OUT / "summary.csv", index=False)
lines = ["# Independent-seed reruns (public problems; no validation labels)", "", mdtable(R.fillna("")), "",
         "## Decision changes between runs of the same configuration", ""]
for m, dd in dec.items():
    keys = list(dd)
    for i in range(len(keys)):
        for k2 in keys[i + 1:]:
            a, b = dd[keys[i]], dd[k2]
            u = a.index.intersection(b.index)
            lines.append(f"- {m.split('/')[1]}: {keys[i]} vs {k2}: {int((a[u] != b[u]).sum())} of {len(u)} problems change decision")
txt = "\n".join(lines)
(OUT / "report.md").write_text(txt, encoding="utf-8")
print(txt)
