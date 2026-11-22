# =============================================================================
# K18 · Prompt-state features for the camera-ready white-box comparison (reviewer V7Tg: one data setup for every method).
#                                                 (Kaggle: GPU T4 x2, Internet ON, kit v4)
# -----------------------------------------------------------------------------
# Runs the unchanged K02 extractor (kit/kaggle_scripts/K02_prompt_features.py) for the two encoders used in Table 3
# (DeepSeek-R1-0528-Qwen3-8B, Skywork-OR1-Math-7B), without the recall features, then keeps a compact copy:
#   K18_out/<model>/hs_last_sys_solve.npz  (uids, every layer, last prompt token, float16)
#   K18_out/<model>/feats.csv, meta.json   (memorisation / log-prob features from K02)
# The large K02 .npy files are deleted so the notebook output stays small enough to download.
# =============================================================================
import glob
import os
import runpy
import shutil
from pathlib import Path

os.environ.setdefault("AIMO_MODELS", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B,Skywork/Skywork-OR1-Math-7B")
os.environ.setdefault("AIMO_RECALL", "0")
WORK = Path(os.environ.get("AIMO_OUT_ROOT", "/kaggle/working"))

hits = sorted(glob.glob("/kaggle/input/**/kaggle_scripts/K02_prompt_features.py", recursive=True))
if not hits:  # kit uploaded as an unextracted zip
    import zipfile
    for z in sorted(glob.glob("/kaggle/input/**/*.zip", recursive=True)):
        with zipfile.ZipFile(z) as zf:
            if "KIT_MARKER.txt" in zf.namelist():
                zf.extractall("/tmp/kit")
    os.environ["AIMO_KIT_DIR"] = "/tmp/kit"
    hits = ["/tmp/kit/kaggle_scripts/K02_prompt_features.py"]
runpy.run_path(hits[-1], run_name="__main__")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

for mdir in sorted((WORK / "K02_out").glob("*")):
    if not (mdir / "hs_last_sys_solve.npy").exists():
        continue
    out = WORK / "K18_out" / mdir.name
    out.mkdir(parents=True, exist_ok=True)
    uids = pd.read_csv(mdir / "order.csv").uid.to_numpy()
    hs = np.load(mdir / "hs_last_sys_solve.npy")
    np.savez_compressed(out / "hs_last_sys_solve.npz", uids=uids, hs=hs)
    for f in ("feats.csv", "meta.json"):
        if (mdir / f).exists():
            shutil.copy(mdir / f, out / f)
    print("saved", out, hs.shape, flush=True)
shutil.rmtree(WORK / "K02_out", ignore_errors=True)
