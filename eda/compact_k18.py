"""Shrink the K18 prompt states to what the analyses use (repository-sized).    python eda/compact_k18.py
Keeps the last-prompt-token state at relative depths 0.25 / 0.5 / 0.75 for the labelled public problems and the MathArena problems outside
the labelled templates (the fit set of the label-free difficulty direction). The full download is moved to logbook/raw/k18_full/.
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kaggle_dataset" / "aimo-interp-kit" / "data"
SRC, FULL = ROOT / "logbook" / "raw" / "k18", ROOT / "logbook" / "raw" / "k18_full"
P = pd.read_parquet(KIT / "problems.parquet")
L = pd.read_parquet(KIT / "labels_train_main_v2.parquet")
MA = pd.read_parquet(KIT / "matharena_difficulty.parquet")
tk = P.set_index("uid").template_key
keep = set(L[L.label.notna()].uid) | set(MA[MA.uid.isin(P.uid) & ~MA.uid.map(tk).isin(set(L.template_key))].uid)
for f in sorted(SRC.glob("K18_out/*/hs_last_sys_solve.npz")):
    z = np.load(f, allow_pickle=True)
    uids, hs = list(z["uids"]), z["hs"]
    if hs.ndim != 3 or "layers" in z.files:
        continue  # already compact
    n_layers = hs.shape[1]
    layers = sorted({int(round(r * (n_layers - 1))) for r in (0.25, 0.5, 0.75)})
    sel = [i for i, u in enumerate(uids) if u in keep]
    dst = FULL / f.relative_to(SRC)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, dst)
    np.savez_compressed(f, uids=np.array([uids[i] for i in sel]), hs=hs[sel][:, layers].astype(np.float16),
                        layers=np.array(layers), n_layers=n_layers)
    print(f.parent.name, "kept", len(sel), "problems, layers", layers, "of", n_layers, f"-> {f.stat().st_size / 1e6:.1f} MB")
