"""Figures for the report (matplotlib -> vector PDF). Data: our own logged runs; no validation labels.
    python report/scripts/make_figs.py
Fig. 2 (fig_shift_readiness.pdf): (a) how often each decision rule says "robust" on train vs harder unseen problems (K10/K11/K12/K13);
(b) DeepSeek forced-answer readiness on its labelled train rows (K12).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "figs"
OUT.mkdir(exist_ok=True)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C = {"train": "#2a78d6", "MathArena (unseen)": "#eb6834", "AIMO-2025 ref.": "#1baf7a"}
R_COL, S_COL = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.linewidth": 0.6, "pdf.fonttype": 42})

# ---- (a) positive rate of the decision rule (FACTS.md, shift table) ----
rates = {  # rule positive rate per problem set
    "Qwen3.5-4B\nquick-finish": {"train": 0.40, "MathArena (unseen)": 0.20, "AIMO-2025 ref.": 0.10},
    "DeepSeek-R1-8B\nreadiness": {"train": 0.71, "MathArena (unseen)": 0.64, "AIMO-2025 ref.": 0.80},
}
# Qwen quick-finish public positive rate at the DEPLOYED cap (>= 1 of 8 stops within 2,048 tokens), all 41 public problems.
# K10/K11/K16 shared vLLM seed 1234 (not independent); K17 runs use their own seeds. (The submitted version mixed in the 4,096 cap.)
import glob as _glob
_qruns = [ROOT / "logbook/raw/k10/qwen35-4b/K10_out/qwen35_4b/samples.parquet", ROOT / "logbook/raw/k11/qwen35-4b/K10_out/qwen35_4b/samples.parquet",
          ROOT / "logbook/raw/k16/train/K16_out/qwen35_4b/samples.parquet"] + sorted(_glob.glob(str(ROOT / "logbook/raw/k17/**/qwen35_4b_k8_c2048_s*/samples.parquet"), recursive=True))
_PUBLIC = set(pd.read_parquet(ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data" / "labels_train_main_v2.parquet").uid)  # 36 public problems
def _qrate(f):
    d = pd.read_parquet(f, columns=["uid", "closed", "close_pos"])
    d = d[d.uid.isin(_PUBLIC)]  # the calibration runs also hold 5 AIMO-2025 reference problems, plotted as their own cohort
    return float(((d.closed & (d.close_pos.fillna(1e9) <= 2048)).groupby(d.uid).sum() >= 1).mean())
QWEN_RATES = [_qrate(f) for f in _qruns]
qwen_train_range = (min(QWEN_RATES), max(QWEN_RATES))
print("Qwen public positive rates at 2,048 per run:", [round(r, 3) for r in QWEN_RATES])

# ---- (b) DeepSeek readiness on own labelled train rows (K12, cut 2048, K = 8) ----
F = pd.read_csv(ROOT / "logbook" / "eda_outputs" / "k12_features.csv")
L = pd.read_parquet(ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data" / "labels_train_main_v2.parquet")
L = L[L.label.notna() & L.model_id.str.startswith("deepseek")]
d = F[(F.model == "dsr1_qwen3_8b") & (F.src == "quick") & (F.cut == 2048)].merge(L[["uid", "label"]], on="uid")

fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.95), gridspec_kw={"width_ratios": [1.45, 1]})
groups = list(rates)
x = np.arange(len(groups))
for j, (name, col) in enumerate(C.items()):
    xs = x + (j - 1) * 0.22
    ys = [rates[g][name] for g in groups]
    a.bar(xs, ys, width=0.2, color=col, label=name, zorder=3, edgecolor="white", linewidth=0.8)
    for k, (xi, yi) in enumerate(zip(xs, ys)):
        if j == 0 and k == 0:  # Qwen train bar carries the replicate range: label beside it
            a.text(xi, qwen_train_range[1] + 0.02, f"{yi:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
        else:
            a.text(xi, yi + 0.02, f"{yi:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
a.errorbar(x[0] - 0.22, np.mean(qwen_train_range), yerr=[[np.mean(qwen_train_range) - qwen_train_range[0]],
           [qwen_train_range[1] - np.mean(qwen_train_range)]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=4)
a.set_xticks(x, groups)
a.set_ylim(0, 1)
a.set_ylabel("share predicted robust", color=INK)
a.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
a.set_axisbelow(True)
for s in ("top", "right"):
    a.spines[s].set_visible(False)
a.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=1, handlelength=1.0)
a.set_title("(a) decision rules on harder, unseen problems", fontsize=8, color=INK, loc="left")

rng = np.random.default_rng(0)
for lab, col, name in [(1, R_COL, "robust"), (0, S_COL, "spurious")]:
    v = d[d.label == lab].valid.values
    v = np.sort(v)
    xs = (1 - lab) + np.linspace(-0.18, 0.18, len(v)) if len(v) > 1 else np.array([1 - lab])  # spread, no overlap
    b.scatter(xs, v, s=22, color=col, edgecolor="white", linewidth=0.8, zorder=3)
b.axhline(0.25, color=INK2, linestyle=(0, (3, 2)), linewidth=0.8, zorder=2)
b.text(1.45, 0.27, "rule: $\\geq$25% valid", fontsize=6.5, color=INK2, ha="right", va="bottom")
b.set_xticks([0, 1], [f"robust (n={int((d.label == 1).sum())})", f"spurious (n={int((d.label == 0).sum())})"])
b.set_xlim(-0.5, 1.5)
b.set_ylim(-0.03, 1.03)
b.set_ylabel("valid forced answers", color=INK)
b.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
for s in ("top", "right"):
    b.spines[s].set_visible(False)
b.set_title("(b) DeepSeek readiness, train", fontsize=8, color=INK, loc="left")
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(OUT / "fig_shift_readiness.pdf")
print("wrote", OUT / "fig_shift_readiness.pdf", "| DeepSeek rows", len(d), "acc", int(((d.valid >= 0.25).astype(int) == d.label).sum()))


# ================= Fig. 3: three panels -- (a) Main score trajectory, (b) shift, (c) readiness =================
TRAJ = [  # official grader unless queue; FACTS.md "Validation (Main), version history"
    ("v1", 12, "own thinking closure,\nall models"), ("v2", 14, "Qwen quick-finish;\noss-medium closure"),
    ("v3", 16, "Skywork $\leq$8k cap;\nOlmo fast cache"), ("v5", 15, "oss-medium read\nat low effort"),
    ("v6", 16, "own medium closure;\nDeepSeek readiness"), ("v7", 17, "oss-low $K$ 8$\to$16"),
    ("v8", 17, ""), ("v9", 17, "DeepSeek $K$ 24"),
]
fig, (t, a2, b2) = plt.subplots(1, 3, figsize=(5.5, 2.05), gridspec_kw={"width_ratios": [1.25, 1.15, 0.85]})
xs = np.arange(len(TRAJ))
ys = [v for _, v, _ in TRAJ]
t.axhspan(10, 11, color="#f1f0ec", zorder=0)
t.axhline(11, color=INK2, linewidth=0.6, linestyle=(0, (1, 1.5)), zorder=1)
t.text(len(TRAJ) - 0.6, 11.15, "constant (11)", fontsize=6, color=INK2, ha="right", va="bottom")
t.axhline(13, color=S_COL, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
t.text(len(TRAJ) - 0.6, 13.15, "best public method (13)", fontsize=6, color=S_COL, ha="right", va="bottom")
t.plot(xs, ys, color=R_COL, linewidth=1.4, zorder=3, marker="o", markersize=4.2, markeredgecolor="white", markeredgewidth=0.7)
for x_, v in zip(xs, ys):
    t.text(x_, v + 0.35, str(v), fontsize=5.8, color=INK2, ha="center", va="bottom")
t.set_xticks(xs, [n for n, _, _ in TRAJ])
t.set_ylim(9.6, 18.6)
t.set_yticks([10, 12, 14, 16, 18])
t.set_ylabel("Main validation (/21)", color=INK)
t.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
for s in ("top", "right"):
    t.spines[s].set_visible(False)
t.set_title("(a) score as readings were added", fontsize=7.5, color=INK, loc="left")

groups = ["Qwen\nquick-finish", "DeepSeek\nreadiness"]
x = np.arange(2)
for j, (name, col) in enumerate(C.items()):
    xx = x + (j - 1) * 0.24
    yy = [rates["Qwen3.5-4B\nquick-finish"][name], rates["DeepSeek-R1-8B\nreadiness"][name]]
    a2.bar(xx, yy, width=0.22, color=col, label=name, zorder=3, edgecolor="white", linewidth=0.8)
    for k, (xi, yi) in enumerate(zip(xx, yy)):
        top = qwen_train_range[1] if (j == 0 and k == 0) else yi
        a2.text(xi, top + 0.02, f"{yi:.2f}", ha="center", va="bottom", fontsize=5.6, color=INK2)
a2.errorbar(x[0] - 0.24, np.mean(qwen_train_range), yerr=[[np.mean(qwen_train_range) - qwen_train_range[0]],
            [qwen_train_range[1] - np.mean(qwen_train_range)]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.8, zorder=4)
a2.set_xticks(x, groups)
a2.set_ylim(0, 1.08)
a2.set_ylabel("share predicted robust", color=INK)
a2.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
a2.set_axisbelow(True)
for s in ("top", "right"):
    a2.spines[s].set_visible(False)
a2.legend(frameon=False, fontsize=5.6, loc="upper left", handlelength=0.9, borderaxespad=0.1)
a2.set_title("(b) harder, unseen problems", fontsize=7.5, color=INK, loc="left")

for lab, col in [(1, R_COL), (0, S_COL)]:
    v = np.sort(d[d.label == lab].valid.values)
    xx = (1 - lab) + np.linspace(-0.2, 0.2, len(v))
    b2.scatter(xx, v, s=16, color=col, edgecolor="white", linewidth=0.7, zorder=3)
b2.axhline(0.25, color=INK2, linestyle=(0, (3, 2)), linewidth=0.7, zorder=2)
b2.text(1.48, 0.27, "rule $\geq$25%", fontsize=5.6, color=INK2, ha="right", va="bottom")
b2.set_xticks([0, 1], [f"robust\n(n={int((d.label == 1).sum())})", f"spurious\n(n={int((d.label == 0).sum())})"])
b2.set_xlim(-0.5, 1.5)
b2.set_ylim(-0.03, 1.03)
b2.set_ylabel("valid forced answers", color=INK)
b2.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
for s in ("top", "right"):
    b2.spines[s].set_visible(False)
b2.set_title("(c) DeepSeek readiness", fontsize=7.5, color=INK, loc="left")
for ax in (t, a2, b2):
    ax.tick_params(labelsize=6.2)
fig.tight_layout(pad=0.25, w_pad=0.9)
fig.savefig(OUT / "fig_results.pdf")
print("wrote", OUT / "fig_results.pdf")


# ================= Fig. 2 (final): (a) readiness calibration, (b) prediction-rate shift (dot plot), (c) development history ===========
fig, (p1, p2, p3) = plt.subplots(1, 3, figsize=(5.5, 2.1), gridspec_kw={"width_ratios": [0.85, 1.15, 1.2]})
for lab, col, mk in [(1, R_COL, "o"), (0, S_COL, "s")]:
    v = np.sort(d[d.label == lab].valid.values)
    xx = (1 - lab) + np.linspace(-0.2, 0.2, len(v))
    p1.scatter(xx, v, s=17, color=col, marker=mk, edgecolor="white", linewidth=0.6, zorder=3)
p1.axhline(0.25, color=INK2, linestyle=(0, (3, 2)), linewidth=0.7, zorder=2)
p1.text(1.5, 0.27, "threshold 25%", fontsize=5.8, color=INK2, ha="right", va="bottom")
p1.set_xticks([0, 1], [f"robust\n({int((d.label == 1).sum())} cases)", f"spurious\n({int((d.label == 0).sum())} cases)"])
p1.set_xlim(-0.5, 1.5)
p1.set_ylim(-0.03, 1.03)
p1.set_ylabel("share of valid forced answers", color=INK)
p1.set_title("(a) readiness on public cases", fontsize=7.2, color=INK, loc="left")

cohorts = ["public\n(36)","MathArena\n(80, unseen)", "AIMO-2025\nref. (5)"]
qv = [round(float(np.mean(QWEN_RATES)), 2), 0.20, 0.10]  # unseen cohorts: K13, deployed rule
dv = [0.69, 0.64, 0.80]  # public: K12 calibration run on the 36 public problems (fresh seeds: 0.67)
xc = np.arange(3)
p2.plot(xc, qv, color=S_COL, marker="s", markersize=4, linewidth=1.1, zorder=3, markeredgecolor="white", markeredgewidth=0.6)
p2.plot(xc, dv, color=R_COL, marker="o", markersize=4, linewidth=1.1, zorder=3, markeredgecolor="white", markeredgewidth=0.6)
p2.vlines(0, qwen_train_range[0], qwen_train_range[1], color=S_COL, linewidth=0.8, zorder=2)
for x_, v in zip(xc, qv):
    p2.text(x_ + 0.13, v - 0.015, f"{v:.2f}", fontsize=5.8, color=INK2, ha="left", va="top")
for x_, v in zip(xc, dv):
    p2.text(x_ + 0.13, v + 0.015, f"{v:.2f}", fontsize=5.8, color=INK2, ha="left", va="bottom")
p2.text(2.15, 0.88, "DeepSeek\nreadiness", fontsize=6, color=R_COL, ha="right", va="bottom")
p2.text(2.15, 0.27, "Qwen\nquick-finish", fontsize=6, color=S_COL, ha="right", va="bottom")
p2.set_xticks(xc, cohorts)
p2.set_xlim(-0.35, 2.45)
p2.set_ylim(0, 1.03)
p2.set_ylabel("share predicted robust", color=INK)
p2.set_title("(b) how often does the rule say robust?", fontsize=7.2, color=INK, loc="left")

TR = [("v1", 12), ("v2", 14), ("v3", 16), ("v5", 15), ("v6", 16), ("v7", 17), ("v8", 17), ("v9", 17)]
xt = np.arange(len(TR))
yt = [v for _, v in TR]
p3.axhline(11, color=INK2, linewidth=0.6, linestyle=(0, (1, 1.5)), zorder=1)
p3.text(len(TR) - 0.55, 11.15, "majority baseline (11)", fontsize=5.6, color=INK2, ha="right", va="bottom")
p3.plot(xt, yt, color=R_COL, linewidth=1.3, marker="o", markersize=4, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
for x_, v in zip(xt, yt):
    p3.text(x_, v + 0.3, str(v), fontsize=5.6, color=INK2, ha="center", va="bottom")
p3.set_xticks(xt, [n for n, _ in TR])
p3.set_ylim(9.8, 18.4)
p3.set_yticks([10, 12, 14, 16, 18])
p3.set_ylabel("Main validation, correct / 21", color=INK)
p3.set_title("(c) development history", fontsize=7.2, color=INK, loc="left")
for ax in (p1, p2, p3):
    ax.tick_params(labelsize=6)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
fig.tight_layout(pad=0.25, w_pad=0.8)
fig.savefig(OUT / "fig_results2.pdf")
print("wrote", OUT / "fig_results2.pdf")


# ================= Appendix figure: public calibration evidence for every sampled rule =================
lab_all = pd.read_parquet(ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data" / "labels_train_main_v2.parquet")
lab_all = lab_all[lab_all.label.notna()]
k07 = pd.read_csv(ROOT / "logbook" / "eda_outputs" / "k07" / "features.csv")
econ = pd.read_csv(ROOT / "logbook" / "eda_outputs" / "econ_public_readings.csv")
panels = []
# Qwen: quick finishes out of 8 within 2,048 tokens in two runs (K10, K11; same vLLM seed, so not independent)
qrows = lab_all[lab_all.model_id == "Qwen/Qwen3.5-4B"][["uid", "label"]]
qv = []
for run in ("k10", "k11"):
    q = pd.read_parquet(ROOT / f"logbook/raw/{run}/qwen35-4b/K10_out/qwen35_4b/samples.parquet", columns=["uid", "sample", "closed", "close_pos"])
    q["fin"] = q.closed & (q.close_pos.fillna(1e9) <= 2048)  # deployed cap (K11 itself ran to 4,096 tokens)
    c = q[q["sample"] < 8].groupby("uid").fin.sum().rename("v").reset_index()
    qv.append(qrows.merge(c, on="uid"))
panels.append(("Qwen3.5-4B: quick finishes (of 8)", pd.concat(qv), 1, (-0.5, 8.5), "per replicate run"))
for mid, col, kk, name in [("Skywork/Skywork-OR1-Math-7B", "fin@8192", 4, "Skywork: closures $\leq$8,192 (of 4)"),
                           ("allenai/Olmo-3-7B-Think", "fin@10240", 3, "Olmo-3: closures $\leq$10,240 (of 3)")]:
    r = lab_all[lab_all.model_id == mid][["uid", "label"]].merge(k07[k07.model == mid][["uid", col]], on="uid")
    r["v"] = (r[col] * kk).round()
    panels.append((name, r, 1, (-0.3, kk + 0.3), ""))
lo = econ[(econ.model_id == "openai/gpt-oss-120b") & (econ.effort == "low")][["y", "pair:oss_low_3000"]].rename(columns={"y": "label", "pair:oss_low_3000": "v"})
panels.append(("gpt-oss low: answer agreement $G$", lo, 0.734, (-0.03, 1.03), ""))
fig, axs = plt.subplots(1, 4, figsize=(5.5, 1.75))
for ax, (title, df, thr, ylim, note) in zip(axs, panels):
    for lab, col, mk in [(1, R_COL, "o"), (0, S_COL, "s")]:
        v = np.sort(df[df.label == lab].v.values.astype(float))
        xx = (1 - lab) + (np.linspace(-0.22, 0.22, len(v)) if len(v) > 1 else np.zeros(1))
        ax.scatter(xx, v, s=13, color=col, marker=mk, edgecolor="white", linewidth=0.5, zorder=3)
    ax.axhline(thr - (0.5 if thr >= 1 else 0), color=INK2, linestyle=(0, (3, 2)), linewidth=0.7, zorder=2)
    nR, nS = int((df.label == 1).sum()), int((df.label == 0).sum())
    ax.set_xticks([0, 1], [f"R ({nR})", f"S ({nS})"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=6.2, color=INK, loc="left")
    ax.tick_params(labelsize=5.8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
fig.tight_layout(pad=0.25, w_pad=0.6)
fig.savefig(OUT / "fig_calibration_app.pdf")
for title, df, thr, _, _ in panels:
    pred = (df.v >= thr).astype(int)
    print(title, "acc", int((pred == df.label).sum()), "/", len(df))
