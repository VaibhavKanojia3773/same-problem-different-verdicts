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


# 1 · the seed audit: calibration run vs fresh seeds vs majority label (frozen deployed rule, public rows)
CV = ROOT / "logbook" / "eda_outputs" / "cv_unified"
S = pd.read_csv(CV / "summary.csv")
fig, ax = plt.subplots(figsize=(7.6, 2.7))
rows_ = [("DeepSeek-R1-0528-Qwen3-8B", "DeepSeek readiness"), ("Qwen3.5-4B", "Qwen quick-finish")]
for yy, (cfg, name) in enumerate(rows_):
    d = S[S.cfg == cfg]
    n = int(d.n.iloc[0])
    maj = int(d.majority.iloc[0]) / n * 100
    cal = d[d.source == "calibration run"].frozen.iloc[0] / n * 100
    fr = (d[d.source.str.startswith("fresh")].frozen / n * 100).tolist()
    ax.plot([min(fr + [maj]), cal], [yy, yy], color=GRID, lw=2, zorder=1)
    ax.scatter([maj], [yy], marker="|", s=420, color=AQUA, linewidths=3, zorder=2, label="majority label" if yy == 0 else None)
    ax.scatter(fr, [yy + 0.0] * len(fr), s=90, color=BLUE, edgecolor=SURF, linewidth=2, zorder=3, label="fresh seeds 101 and 202" if yy == 0 else None)
    ax.scatter([cal], [yy], s=90, color=ORANGE, edgecolor=SURF, linewidth=2, zorder=3, label="calibration run (threshold chosen here)" if yy == 0 else None)
    ax.text(cal + 1.5, yy + 0.18, f"{int(d[d.source == 'calibration run'].frozen.iloc[0])}/{n}", fontsize=8.5, color=INK2)
    ax.text(fr[0] - 1.5, yy + 0.18, f"{int(d[d.source.str.startswith('fresh')].frozen.iloc[0])}/{n}", fontsize=8.5, color=INK2, ha="right")
ax.set_yticks(range(len(rows_)))
ax.set_yticklabels([n for _, n in rows_])
ax.set_ylim(-0.6, 1.5)
ax.set_xlim(55, 100)
ax.set_xticks([60, 70, 80, 90, 100])
ax.set_xticklabels(["60%", "70%", "80%", "90%", "100%"])
ax.set_xlabel("Deployed rule, accuracy on the configuration's labelled public rows")
clean(ax)
ax.legend(loc="lower center", frameon=False, fontsize=8.5, ncol=3, bbox_to_anchor=(0.45, 1.0))
fig.tight_layout()
fig.savefig(OUT / "seed_audit.png", dpi=200)
plt.close(fig)
old = OUT / "cv_by_configuration.png"
if old.exists():
    old.unlink()

# 1b · every method under one protocol (80 public rows, leave-one-template-out, nothing fitted on the test fold)
PO = pd.read_csv(CV / "pooled.csv")
C = pd.read_csv(CV / "controls.csv")
fresh = PO[PO.evidence.str.startswith("fresh")].refit
items = [("Behavioural rules · fresh seeds", float(fresh.mean()), (int(fresh.min()), int(fresh.max())), BLUE),
         ("Behavioural rules · calibration runs", float(PO[PO.evidence.str.startswith("calibration")].refit.iloc[0]), None, ORANGE)]
lab_ = {"text control (3 counts, logistic) (nested)": "Text control (3 counts)", "majority label of the training fold": "Majority label",
        "difficulty direction, DeepSeek states": "Difficulty direction · DeepSeek states", "problem length": "Problem length",
        "robustness probe, DeepSeek states (nested)": "Robustness probe · DeepSeek states", "robustness probe, Skywork states (nested)": "Robustness probe · Skywork states",
        "difficulty direction, Skywork states": "Difficulty direction · Skywork states"}
for m, c in zip(C.method, C.correct):
    items.append((lab_.get(m, m), float(c), None, INK2 if "Majority" in lab_.get(m, m) else "#9a9893"))
items = sorted(items, key=lambda t: t[1])
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for yy, (name, v, rng_, col) in enumerate(items):
    if rng_:
        ax.plot(list(rng_), [yy, yy], color=col, lw=2, zorder=2)
        ax.scatter(list(rng_), [yy, yy], s=70, color=col, edgecolor=SURF, linewidth=2, zorder=3)
    else:
        ax.scatter([v], [yy], s=70, color=col, edgecolor=SURF, linewidth=2, zorder=3)
    txt = f"{rng_[0]}–{rng_[1]}" if rng_ else f"{int(v)}"
    ax.text((rng_[1] if rng_ else v) + 0.6, yy, txt, va="center", fontsize=8.5, color=INK2)
ax.set_yticks(range(len(items)))
ax.set_yticklabels([t[0] for t in items])
ax.axvline(59, color=AQUA, lw=1.5, ls=(0, (4, 3)))
ax.set_xlim(45, 68)
ax.set_xlabel("Correct of 80 public rows (refit inside folds)")
clean(ax, "x")
ax.text(59.3, len(items) - 0.45, "majority 59", fontsize=8, color=INK2)
clean(ax)
fig.tight_layout()
fig.savefig(OUT / "one_protocol.png", dpi=200)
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
