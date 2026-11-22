# =============================================================================
# K03 (v2) · Probe / feature analysis on K02 outputs      (CPU only; Kaggle or local)
# -----------------------------------------------------------------------------
# v2 (2026-10-02):
#   * finds encoders in ANY attached K02_out folders (merge runs from several
#     accounts/sessions: just attach all of them)
#   * E1 uses a closed-form weighted ridge probe in dual form (seconds, not 20 min)
#   * SELECTION-AWARE null: shuffled labels -> max AUC over all layers/views
#     (the v1 single-layer null ignored the layer search)
#   * every metric is reported on ALL rows and on SMALL-track rows (4 small models)
#   * E3 difficulty direction fit on the larger MathArena set (kit v2)
#   * E5 stacks text + memorisation + label-free difficulty scores
# Experiments
#   E1  pooled probe: hidden state of the problem under encoder M -> is_robust
#       (all 71 labelled rows), leave-one-TEMPLATE-out, layer sweep
#   E2  own-model vs peer-encoder representation on the small-model rows
#   E3  LABEL-FREE difficulty direction (ridge on MathArena multi-model accuracy)
#   E4  memorisation / familiarity features (univariate AUC + replication count)
#   E5  combined low-capacity models
# Input   : kit + K02 output(s)          Output: /kaggle/working/K03_out/
# Runtime : ~2-6 min CPU
# =============================================================================
import os
import re
import sys
import json
import time
import warnings
from pathlib import Path

# tiny (70x70) linear solves are ~20x faster single-threaded than with a contended BLAS pool
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SCRIPT_ID = "K03"
OUT = Path(os.environ.get("AIMO_OUT_ROOT", "/kaggle/working")) / f"{SCRIPT_ID}_out"
OUT.mkdir(parents=True, exist_ok=True)
N_NULL = int(os.environ.get("AIMO_N_NULL", "100"))
SMALL = {"qwen35_4b", "skywork_7b", "olmo3_7b_think", "dsr1_qwen3_8b"}


def _find_kit():
    if os.environ.get("AIMO_KIT_DIR"):
        return Path(os.environ["AIMO_KIT_DIR"])
    for base in [Path("/kaggle/input"), Path.cwd()]:
        if base.exists():
            for m in base.rglob("KIT_MARKER.txt"):
                return m.parent
    raise FileNotFoundError("KIT_MARKER.txt")


def _find_encoder_dirs():
    """All <model_short> folders (meta.json + hs files) under any attached K02 output."""
    roots = [Path(p) for p in os.environ.get("AIMO_K02_DIR", "").split(",") if p] or \
            [Path("/kaggle/input"), Path("/kaggle/working")]
    found = {}
    for root in roots:
        if not root.exists():
            continue
        for meta in root.rglob("meta.json"):
            d = meta.parent
            if (d / "hs_last_sys_solve.npy").exists() and (d / "feats.csv").exists():
                found.setdefault(d.name, d)  # first occurrence wins
    return found


KIT = _find_kit()
ENC_DIRS = _find_encoder_dirs()
print("kit:", KIT)
print("encoders:", {k: str(v) for k, v in ENC_DIRS.items()})

from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

REPORT = []


def md(x=""):
    REPORT.append(str(x))
    print(x)


def table(df, fmt=".3f"):
    try:
        s = df.to_markdown(floatfmt=fmt)
    except Exception:
        s = df.to_string()
    REPORT.append(s + "\n")
    print(s)


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
problems = pd.read_parquet(KIT / "data" / "problems.parquet")
lab_all = pd.read_parquet(KIT / "data" / "labels_train_main_v2.parquet")
ma = pd.read_parquet(KIT / "data" / "matharena_difficulty.parquet")
math_agg = pd.read_parquet(KIT / "data" / "legacy_math_agg.parquet")
SHORT = {"Qwen/Qwen3.5-4B": "qwen35_4b", "Skywork/Skywork-OR1-Math-7B": "skywork_7b", "allenai/Olmo-3-7B-Think": "olmo3_7b_think",
         "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "dsr1_qwen3_8b", "openai/gpt-oss-120b": "gptoss_120b"}
lab = lab_all[lab_all.label.notna()].reset_index(drop=True)
lab["y"] = lab.label.astype(int)
lab["short"] = lab.model_id.map(SHORT)
lab["config"] = lab.short + "|" + lab.reasoning_effort
y = lab.y.values
groups = lab.template_key.values
is_small = lab.short.isin(SMALL).values
md(f"# K03 v2 report\n\nlabelled rows {len(lab)} (robust {y.mean():.3f}); small-track rows {is_small.sum()} "
   f"(robust {y[is_small].mean():.3f}); templates {len(np.unique(groups))}")

encoders = sorted(ENC_DIRS)
md(f"encoders: {encoders}")
REPS, FEATS, NORM = {}, {}, {}
VIEWS = ["hs_last_sys_solve", "hs_last_user_only", "hs_mean_sys_solve"]
for e in encoders:
    d = ENC_DIRS[e]
    order = pd.read_csv(d / "order.csv").uid.tolist()
    REPS[e] = {"idx": {u: i for i, u in enumerate(order)}, "uids": order}
    for name in VIEWS:
        if (d / f"{name}.npy").exists():
            REPS[e][name] = np.load(d / f"{name}.npy", mmap_mode="r")
    FEATS[e] = pd.read_csv(d / "feats.csv").set_index("uid")
    meta = json.loads((d / "meta.json").read_text())
    md(f"- {e}: {meta.get('n_hidden_states')} hidden states, dim {meta.get('hidden')}, dtype {meta.get('dtype')}, "
       f"n_problems {meta.get('n_problems')}, kit {meta.get('kit', 'v1')}")
missing = [u for u in lab.uid.unique() if any(u not in REPS[e]["idx"] for e in encoders)]
if missing:
    md(f"WARNING: {len(missing)} labelled problems missing from some encoder outputs")


def rep_matrix(enc, name, layer, uids):
    arr = REPS[enc][name]
    ii = [REPS[enc]["idx"][u] for u in uids]
    return np.asarray(arr[ii, layer, :], dtype=np.float32)


def layer_norm_stats(enc, name, layer):
    """Unsupervised per-dimension mean/std over ALL problems (no labels) -> transductive standardisation."""
    key = (enc, name, layer)
    if key not in NORM:
        Z = np.asarray(REPS[enc][name][:, layer, :], dtype=np.float32)
        NORM[key] = (Z.mean(0), Z.std(0) + 1e-3)
    return NORM[key]


def std_rep(enc, name, layer, uids):
    mu, sd = layer_norm_stats(enc, name, layer)
    return (rep_matrix(enc, name, layer, uids) - mu) / sd


# ----------------------------------------------------------------------------
# fast weighted ridge probe (dual form), leave-one-group-out
# ----------------------------------------------------------------------------
GROUP_IDX = [np.where(groups == g)[0] for g in np.unique(groups)]


def make_folds(grp):
    idx = np.arange(len(grp))
    return [(np.where(grp == g)[0], np.where(grp != g)[0]) for g in np.unique(grp)]


FOLDS = make_folds(groups)


def ridge_loto_scores(K, yv, rho=1.0, folds=None):
    """K: n x n linear kernel of standardised features (+1 for intercept). Balanced class weights.
    Returns out-of-group decision scores (weighted kernel ridge, closed form per fold)."""
    folds = folds or FOLDS
    n = len(yv)
    t = np.where(yv == 1, 1.0, -1.0)
    w = np.where(yv == 1, 0.5 / max(1, yv.sum()), 0.5 / max(1, (1 - yv).sum())) * n
    lam = rho * np.trace(K) / n
    s = np.zeros(n)
    for te, tr in folds:
        W = w[tr]
        A = W[:, None] * K[np.ix_(tr, tr)]
        A[np.diag_indices_from(A)] += lam
        s[te] = K[np.ix_(te, tr)] @ np.linalg.solve(A, W * t[tr])
    return s


def m_all_small(yv, s):
    out = {}
    for tag, mask in [("all", np.ones(len(yv), bool)), ("small", is_small)]:
        yy, ss = yv[mask], s[mask]
        out[f"auc_{tag}"] = roc_auc_score(yy, ss) if len(np.unique(yy)) > 1 else np.nan
        out[f"balacc_{tag}"] = balanced_accuracy_score(yy, ss >= np.median(s))
    return out


# ----------------------------------------------------------------------------
# E1
# ----------------------------------------------------------------------------
md("\n## E1 pooled probe: weighted ridge (dual), leave-one-template-out\n")
t0 = time.time()
KERNELS = {}
rows = []
for e in encoders:
    for name in VIEWS:
        if name not in REPS[e]:
            continue
        L = REPS[e][name].shape[1]
        for layer in range(1, L):
            X = std_rep(e, name, layer, lab.uid)
            K = X @ X.T / X.shape[1] + 1.0
            KERNELS[(e, name, layer)] = K
            s = ridge_loto_scores(K, y)
            rows.append({"encoder": e, "rep": name, "layer": layer, "rel_depth": layer / (L - 1), **m_all_small(y, s)})
e1 = pd.DataFrame(rows)
e1.to_csv(OUT / "E1_layer_sweep.csv", index=False)
md(f"(E1: {len(e1)} configs in {time.time() - t0:.0f}s)")
summ = e1.groupby(["encoder", "rep"]).agg(
    auc_all_max=("auc_all", "max"), auc_all_mean=("auc_all", "mean"),
    auc_all_mid=("auc_all", lambda s: s[(e1.loc[s.index, "rel_depth"] >= 0.33) & (e1.loc[s.index, "rel_depth"] <= 0.67)].mean()),
    auc_small_mean=("auc_small", "mean"), balacc_all_mean=("balacc_all", "mean"))
table(summ.sort_values("auc_all_mid", ascending=False))

# selection-aware null: shuffle labels (keeping groups), recompute the WHOLE sweep, take the max AUC
md(f"\nSelection-aware null ({N_NULL} label shuffles; for each, max AUC over every encoder/view/layer, and the mean over all configs):")
rng = np.random.default_rng(0)
null_max, null_mean = [], []
keys = list(KERNELS)
t0 = time.time()
for b in range(N_NULL):
    ys = rng.permutation(y)
    aucs = [roc_auc_score(ys, ridge_loto_scores(KERNELS[k], ys)) for k in keys]
    null_max.append(max(aucs))
    null_mean.append(np.mean(aucs))
null_max, null_mean = np.array(null_max), np.array(null_mean)
obs_max, obs_mean = e1.auc_all.max(), e1.auc_all.mean()
md(f"- observed max AUC {obs_max:.3f}; null max: mean {null_max.mean():.3f}, 95th pct {np.percentile(null_max, 95):.3f}; "
   f"p = {(null_max >= obs_max).mean():.3f}")
md(f"- observed mean AUC over all configs {obs_mean:.3f}; null mean-of-configs: mean {null_mean.mean():.3f}, "
   f"95th pct {np.percentile(null_mean, 95):.3f}; p = {(null_mean >= obs_mean).mean():.3f}")
md(f"(null took {time.time() - t0:.0f}s)")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5), sharey=True)
    for ax, name in zip(axes, VIEWS):
        for e in encoders:
            s_ = e1[(e1.encoder == e) & (e1.rep == name)]
            ax.plot(s_.rel_depth, s_.auc_all, label=e)
        ax.axhline(0.5, c="k", lw=0.6, ls="--")
        ax.axhline(np.percentile(null_max, 95), c="r", lw=0.6, ls=":", label="null max 95%")
        ax.set_title(name)
        ax.set_xlabel("relative depth")
    axes[0].set_ylabel("LOTO AUC (all rows)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "E1_layer_curves.png", dpi=110)
    md("![E1](E1_layer_curves.png)")
except Exception as ex:
    md(f"(plot failed: {ex})")

# ----------------------------------------------------------------------------
# E2 own vs peer
# ----------------------------------------------------------------------------
md("\n## E2 own-model vs peer-encoder (small-model rows; tiny n -> indicative only)\n")
small = lab[lab.short.isin(encoders)].reset_index(drop=True)
if len(small) >= 15 and small.y.nunique() == 2 and small.short.nunique() >= 2:
    rows = []
    ys_ = small.y.values
    sfolds = make_folds(small.template_key.values)
    for rel in [0.25, 0.5, 0.75]:
        def lay(e):
            return int(round(rel * (REPS[e]["hs_last_sys_solve"].shape[1] - 1)))
        # each encoder: kernel over the small rows
        Ks = {e: (lambda X: X @ X.T / X.shape[1] + 1.0)(std_rep(e, "hs_last_sys_solve", lay(e), small.uid)) for e in encoders}
        # OWN: kernel entry (i,j) uses row i's model if both rows share it, else the mean of the two models' kernels
        Kown = np.zeros((len(small), len(small)))
        for i in range(len(small)):
            for j in range(len(small)):
                ei, ej = small.short[i], small.short[j]
                Kown[i, j] = Ks[ei][i, j] if ei == ej else 0.5 * (Ks[ei][i, j] + Ks[ej][i, j])
        rows.append({"rel_depth": rel, "encoder": "OWN", "auc": roc_auc_score(ys_, ridge_loto_scores(Kown, ys_, folds=sfolds))})
        for e in encoders:
            rows.append({"rel_depth": rel, "encoder": e, "auc": roc_auc_score(ys_, ridge_loto_scores(Ks[e], ys_, folds=sfolds))})
    e2 = pd.DataFrame(rows).pivot(index="rel_depth", columns="encoder", values="auc")
    e2.to_csv(OUT / "E2_own_vs_peer.csv")
    md(f"rows {len(small)} (robust {small.y.mean():.2f})")
    table(e2)
else:
    md("not enough small-model rows with available encoders")

# ----------------------------------------------------------------------------
# E3 label-free difficulty directions
# ----------------------------------------------------------------------------
md("\n## E3 label-free difficulty direction (ridge on MathArena problems, scored on train-main-v2)\n")
train_templates = set(lab_all.template_key)
ma2 = ma.merge(problems[["uid", "template_key"]], on="uid", how="left")
ma2 = ma2[~ma2.template_key.isin(train_templates) & ma2.uid.isin(problems.uid)]
targets = {"all_models_acc": ma2.all_models_acc}
for c in ma2.columns:
    if c.startswith("acc__") and ma2[c].notna().sum() >= 40:
        targets[c] = ma2[c]
if "irt_easiness" in ma2.columns:
    targets["irt_easiness"] = ma2.irt_easiness
md(f"fit set {len(ma2)} problems; targets: {list(targets)}")


def logit(p):
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1 - p))


rows = []
DIFF_SCORES = {}
for e in encoders:
    for name in ["hs_last_sys_solve", "hs_mean_sys_solve"]:
        L = REPS[e][name].shape[1]
        for layer in range(2, L, 2):
            for tname, tv in targets.items():
                m = tv.notna().values
                tgt = tv[m].values if tname == "irt_easiness" else logit(tv[m].values)
                reg = make_pipeline(StandardScaler(), PCA(n_components=32, random_state=0), Ridge(alpha=10.0))
                reg.fit(rep_matrix(e, name, layer, ma2.uid[m]), tgt)
                s = reg.predict(rep_matrix(e, name, layer, lab.uid))
                DIFF_SCORES[(e, name, layer, tname)] = s
                rows.append({"encoder": e, "rep": name, "layer": layer, "rel_depth": layer / (L - 1), "target": tname,
                             **m_all_small(y, s)})
e3 = pd.DataFrame(rows)
e3.to_csv(OUT / "E3_difficulty_transfer.csv", index=False)
if len(e3):
    mid = e3[(e3.rel_depth >= 0.33) & (e3.rel_depth <= 0.67)]
    agg = mid.groupby(["encoder", "rep", "target"])[["auc_all", "auc_small"]].mean()
    table(agg.sort_values("auc_all", ascending=False).head(25))
    md("Replication summary (mean over middle-third layers, per target, averaged over encoders x reps):")
    table(mid.groupby("target")[["auc_all", "auc_small"]].mean().sort_values("auc_all", ascending=False))

md("\nLegacy MATH (qwen3-8b:low) robustness probe -> train-main-v2 (expected weak):")
mg = math_agg.drop_duplicates("uid")
mg = mg[mg.uid.isin(problems.uid)]
rows = []
for e in encoders:
    L = REPS[e]["hs_last_sys_solve"].shape[1]
    for layer in range(4, L, 4):
        clf = make_pipeline(StandardScaler(), PCA(n_components=16, random_state=0),
                            LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
        clf.fit(rep_matrix(e, "hs_last_sys_solve", layer, mg.uid), mg.model_is_robust.astype(int).values)
        s = clf.predict_proba(rep_matrix(e, "hs_last_sys_solve", layer, lab.uid))[:, 1]
        rows.append({"encoder": e, "layer": layer, **m_all_small(y, s)})
if rows:
    table(pd.DataFrame(rows).groupby("encoder")[["auc_all", "auc_small"]].agg(["mean", "max"]))

# ----------------------------------------------------------------------------
# E4 memorisation features
# ----------------------------------------------------------------------------
md("\n## E4 memorisation / familiarity features (univariate AUC for 'robust'; <0.5 = higher value -> spurious)\n")
fcols = ["lp_mean", "lp_min10", "lp_min20", "lp_std", "minkpp20", "zpp_mean", "top1_frac", "span_entropy_mean",
         "lp_mean_second_half", "recall_pos_acc", "recall_prefix_frac", "sys_solve_next_entropy", "sys_solve_next_top1_p",
         "user_only_next_entropy", "user_only_next_top1_p", "span_n_tok"]
rows = []
for e in encoders:
    F = FEATS[e]
    for c in fcols:
        if c not in F.columns:
            continue
        v = lab.uid.map(F[c]).astype(float).values
        ok = ~np.isnan(v)
        if ok.sum() > 10:
            r = {"encoder": e, "feature": c, "auc_all": roc_auc_score(y[ok], v[ok])}
            oks = ok & is_small
            r["auc_small"] = roc_auc_score(y[oks], v[oks]) if len(np.unique(y[oks])) > 1 else np.nan
            rows.append(r)
e4 = pd.DataFrame(rows)
e4.to_csv(OUT / "E4_memorisation_auc.csv", index=False)
if len(e4):
    piv = e4.pivot(index="feature", columns="encoder", values="auc_all")
    piv["same_sign_all_encoders"] = ((piv > 0.5).all(1) | (piv < 0.5).all(1))
    piv["mean"] = piv[encoders].mean(1)
    table(piv.sort_values("mean"))

# ----------------------------------------------------------------------------
# E5 combined models
# ----------------------------------------------------------------------------
md("\n## E5 combined low-capacity models (logistic, LOTO)\n")


def text_feats(texts):
    s = pd.Series(texts)
    return pd.DataFrame({
        "n_chars": s.str.len(), "n_numbers": s.str.count(r"\d+"),
        "max_num_len": s.map(lambda x: max([len(z) for z in re.findall(r"\d+", x)] or [0])),
        "n_latex_cmd": s.str.count(r"\\[a-zA-Z]+"), "n_digits": s.str.count(r"\d"),
    })


def loto_logit(X, C=0.3):
    X = np.asarray(X, float)
    p = np.zeros(len(y))
    for te, tr in FOLDS:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
        clf.fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


ptext = problems.set_index("uid").text
TF = text_feats(lab.uid.map(ptext).values).reset_index(drop=True)
rows = []


def run(name, X):
    rows.append({"model": name, **m_all_small(y, loto_logit(X))})


run("text3", TF[["n_chars", "n_numbers", "max_num_len"]])
run("text5", TF)
# best-replicated label-free difficulty score: mean over encoders of the all_models_acc direction at mid depth
diff_cols = {}
for e in encoders:
    L = REPS[e]["hs_last_sys_solve"].shape[1]
    lay = [l_ for l_ in range(2, L, 2) if 0.33 <= l_ / (L - 1) <= 0.67]
    if lay and ("all_models_acc" in targets):
        diff_cols[f"diff_{e}"] = np.mean([DIFF_SCORES[(e, "hs_last_sys_solve", l_, "all_models_acc")] for l_ in lay], axis=0)
D_ = pd.DataFrame(diff_cols)
if len(D_.columns):
    D_["diff_mean"] = D_.mean(1)
    md(f"label-free difficulty score (mean of encoders, all_models_acc, mid layers): AUC all "
       f"{roc_auc_score(y, D_.diff_mean):.3f}, small {roc_auc_score(y[is_small], D_.diff_mean[is_small]):.3f}")
    run("diff_mean (1 feature)", D_[["diff_mean"]])
    run("text3 + diff_mean", pd.concat([TF[["n_chars", "n_numbers", "max_num_len"]], D_[["diff_mean"]]], axis=1))
for e in encoders:
    F = FEATS[e]
    mem = pd.DataFrame({c: lab.uid.map(F[c]).astype(float).values for c in ["lp_mean", "span_entropy_mean", "recall_pos_acc"]
                        if c in F.columns}).fillna(0)
    run(f"mem3[{e}]", mem)
    run(f"text3+mem3[{e}]", pd.concat([TF[["n_chars", "n_numbers", "max_num_len"]], mem], axis=1))
    if len(D_.columns):
        run(f"text3+mem3+diff[{e}]", pd.concat([TF[["n_chars", "n_numbers", "max_num_len"]], mem, D_[["diff_mean"]]], axis=1))
e5 = pd.DataFrame(rows).set_index("model")
e5.to_csv(OUT / "E5_combined.csv")
table(e5)

md("\n---\nRead with O10 in mind: problem-level null AUC 95% interval on these rows is about [0.26, 0.73]. "
   "Trust only effects that (i) beat the selection-aware null and (ii) replicate across encoders and views.")
(OUT / "K03_report.md").write_text("\n".join(REPORT), encoding="utf-8")
print("written", OUT / "K03_report.md")
