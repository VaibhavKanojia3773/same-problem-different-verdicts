"""Figures for the repository README (PNG, light surface).    python eda/make_readme_figs.py   (after eda/cv_unified.py)
Palette: validated categorical slots blue / orange / aqua (aqua is below 3:1 on the surface, so every chart is backed by a table in the README).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF})


def clean(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# 1 · cross-validated accuracy per configuration (same rows, same folds)
S = pd.read_csv(ROOT / "logbook" / "eda_outputs" / "cv_unified" / "summary.csv")
names = {"Qwen3.5-4B": "Qwen3.5-4B", "DeepSeek-R1-0528-Qwen3-8B": "DeepSeek-R1-8B", "Skywork-OR1-Math-7B": "Skywork-OR1-7B",
         "Olmo-3-7B-Think": "Olmo-3-7B-Think", "gpt-oss-120b|low": "gpt-oss · low", "gpt-oss-120b|medium": "gpt-oss · medium",
         "gpt-oss-120b|high": "gpt-oss · high (prior)"}
S = S.iloc[::-1].reset_index(drop=True)
y = np.arange(len(S))
h = 0.24
fig, ax = plt.subplots(figsize=(7.6, 4.6))
series = [("rule_cv", "Behavioural rule (threshold refit per fold)", BLUE), ("text3_cv", "Text control (3 features, logistic)", ORANGE),
          ("majority_cv", "Majority label of the training fold", AQUA)]
for i, (col, lab, c) in enumerate(series):
    v = S[col] / S.n * 100
    ax.barh(y + (1 - i) * (h + 0.04), v, height=h, color=c, label=lab, edgecolor=SURF, linewidth=2)
    if col == "rule_cv":
        for yy, vv, k, n in zip(y, v, S[col], S.n):
            ax.text(vv + 1.2, yy + (h + 0.04), f"{k}/{n}", va="center", fontsize=8.5, color=INK2)
ax.set_yticks(y)
ax.set_yticklabels([names[c] for c in S.cfg])
ax.set_xlim(0, 108)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Leave-one-template-out accuracy on labelled public rows")
clean(ax)
ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=1, frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "cv_by_configuration.png", dpi=200)
plt.close(fig)

# 2 · DeepSeek forced-answer readiness on its labelled public cases
k12 = pd.read_csv(ROOT / "logbook" / "eda_outputs" / "k12_features.csv")
k12 = k12[(k12.model == "dsr1_qwen3_8b") & (k12.src == "quick") & (k12.cut == 2048)]
lab = pd.read_parquet(ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data" / "labels_train_main_v2.parquet")
lab = lab[(lab.model_id == "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B") & lab.label.notna()]
d = lab.merge(k12, on="uid")
fig, ax = plt.subplots(figsize=(6.4, 2.3))
rng = np.random.default_rng(3)
for lv, name, c, row in ((1, "robust", BLUE, 1), (0, "spurious", ORANGE, 0)):
    v = np.sort(d[d.label == lv].valid.values)
    off = np.zeros(len(v))  # stack identical values vertically so no case is hidden
    for val in np.unique(v):
        j = np.where(v == val)[0]
        off[j] = (np.arange(len(j)) - (len(j) - 1) / 2) * 0.16
    ax.scatter(v, row + off, s=70, color=c, edgecolor=SURF, linewidth=2, zorder=3,
               label=f"{name} ({len(v)})")
ax.axvline(0.25, color=INK2, lw=1.2, ls=(0, (4, 3)))
ax.text(0.255, 1.42, "predict robust if ≥ 25% of attempts give a valid answer", fontsize=8.5, color=INK2, va="center")
ax.set_yticks([0, 1])
ax.set_yticklabels(["spurious", "robust"])
ax.set_ylim(-0.5, 1.6)
ax.set_xlim(-0.03, 1.03)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Share of 8 interrupted attempts that state a valid answer")
clean(ax)
ax.legend(loc="lower right", frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "readiness_deepseek.png", dpi=200)
plt.close(fig)

# 3 · development history (Main validation, seen during development)
V = [("v1", 12), ("v2", 14), ("v3", 16), ("v5", 15), ("v6", 16), ("v7", 17), ("v8", 17), ("v9", 17)]
fig, ax = plt.subplots(figsize=(6.4, 2.6))
x = np.arange(len(V))
ax.axhline(11, color=AQUA, lw=2, ls=(0, (4, 3)))
ax.text(len(V) - 0.6, 11.25, "majority rule 11", color=INK2, fontsize=8.5, ha="right")
ax.plot(x, [s for _, s in V], color=BLUE, lw=2, marker="o", ms=8, markeredgecolor=SURF, markeredgewidth=2, zorder=3)
for i, (v, s) in enumerate(V):
    if v in ("v1", "v3", "v5", "v9"):
        ax.text(i, s + 0.45, str(s), ha="center", fontsize=8.5, color=INK2)
ax.set_xticks(x)
ax.set_xticklabels([v for v, _ in V])
ax.set_ylim(9, 19)
ax.set_yticks([10, 12, 14, 16, 18])
ax.set_ylabel("correct of 21")
clean(ax, "y")
ax.set_title("Main-track validation by version (a development score, not held-out)", fontsize=9.5, color=INK2, loc="left")
fig.tight_layout()
fig.savefig(OUT / "development_history.png", dpi=200)
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
