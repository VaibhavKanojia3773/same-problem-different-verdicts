"""Balanced accuracy of the seven rules on the 80 public rows (paper table "From calibration to the hidden test").
python eda/balanced_accuracy.py      CPU, seconds. Reuses the signals, thresholds and folds of eda/cv_unified.py, without its model fits.
"""
import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np

F = Path(__file__).resolve().parent / "cv_unified.py"
src = F.read_text(encoding="utf-8").split("# ------------------------------------------------------------------ problem-level controls")[0]
old = 'OUT = ROOT / "logbook" / "eda_outputs" / "cv_unified"'
assert src.count(old) == 1
g = {"__file__": str(F), "__name__": "signals"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src.replace(old, f"OUT = Path({tempfile.mkdtemp()!r})"), str(F), "exec"), g)
A = g["L"].reset_index(drop=True)
Y, K = A.y.values, A.template_key.values


def predict(seed, refit):
    out = np.full(len(A), -1)
    for c in g["CFGS"]:
        m = (A.cfg == c).values
        v = A.uid[m].map(g["FRESH"].get((c, seed), g["SIG"][c])).values.astype(float)
        assert not np.isnan(v).any(), c
        out[m] = g["cv_threshold"](v, Y[m], K[m]) if refit else (v >= g["DEPLOYED"][c] - 1e-9).astype(int)
    return out


for seed in [None] + g["SEEDS"]:
    for refit in (False, True):
        p = predict(seed, refit)
        r, s = (p[Y == 1] == 1).mean(), (p[Y == 0] == 0).mean()
        print(f"{'calibration' if seed is None else 'fresh ' + str(seed):12s} {'refit ' if refit else 'frozen'} "
              f"{(p == Y).sum()}/{len(Y)}  recall robust {r:.3f} spurious {s:.3f}  balanced {(r + s) / 2:.3f}")
