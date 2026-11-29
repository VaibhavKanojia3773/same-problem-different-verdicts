"""Threshold check for submission/params.json against the public calibration readings.
    python eda/build_params.py            (run eda/k12_analyze.py first; it writes logbook/eda_outputs/k12_features.csv)

What this does and does not show. For each configuration it computes the deployed signal on that configuration's labelled public rows
(the calibration run of each rule), lists every threshold interval that maximises in-sample accuracy, and checks that the threshold in
params.json lies inside one of them. It is a COMPATIBILITY check: it does not uniquely regenerate the historical choices (caps, attempt
counts and the choice of signal were made during development, some while validation scores were visible; see the paper's appendix), and
gpt-oss low uses a third-party decision boundary that cannot be refitted from the shipped logs. It also prints every documented difference
between calibration and deployment. eda/cv_unified.py evaluates the same rules with thresholds refit inside folds and on fresh seeds.
"""
import json
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ns = runpy.run_path(str(ROOT / "eda" / "cv_unified.py"), run_name="cv_unified_lib")  # signals and rows, one definition
A, SIG = ns["A"], ns["SIG"]
PJ = ROOT / "submission" / "params.json"
if not PJ.exists():  # development layout
    PJ = ROOT / "submissions" / "S03_k" / "params.json"
params = json.loads(PJ.read_text())["specs"]

KEY = {"Qwen3.5-4B": "Qwen/Qwen3.5-4B", "DeepSeek-R1-0528-Qwen3-8B": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
       "Skywork-OR1-Math-7B": "Skywork/Skywork-OR1-Math-7B", "Olmo-3-7B-Think": "allenai/Olmo-3-7B-Think",
       "gpt-oss-120b|low": "openai/gpt-oss-120b|low", "gpt-oss-120b|medium": "openai/gpt-oss-120b|medium",
       "gpt-oss-120b|high": "openai/gpt-oss-120b|high"}
CAL_K = {"Qwen3.5-4B": 8, "DeepSeek-R1-0528-Qwen3-8B": 8, "Skywork-OR1-Math-7B": 4, "Olmo-3-7B-Think": 3, "gpt-oss-120b|medium": 8}
DIFF = {
    "Qwen3.5-4B": "calibrated and deployed with K 8, cap 2,048 (vLLM fp16 on T4 vs HF + CUDA graphs on the grader)",
    "DeepSeek-R1-0528-Qwen3-8B": "calibrated with K 8 and greedy forcing of 40 tokens in vLLM fp16; deployed with K 24 (same 0.25 rate) and "
                                 "16 forced tokens in HF transformers",
    "Skywork-OR1-Math-7B": "cap 8,192 chosen during v3, when reconstructed validation labels were in use (see the paper's limitations)",
    "Olmo-3-7B-Think": "deployed cap 10,240, but the 150 s budget ends at about 7.4k tokens on the grader (8/9 at 7,000 tokens)",
    "gpt-oss-120b|low": "threshold from EconLearn's public fit on 8 attempts; deployed with 16 attempts",
    "gpt-oss-120b|medium": "calibrated on natural finishing within 3,072 tokens in EconLearn's logs; deployed on entering the final channel",
    "gpt-oss-120b|high": "constant prior (13/15 public rows robust)",
}

DEPLOYED = {"Qwen3.5-4B": 1, "DeepSeek-R1-0528-Qwen3-8B": params[KEY["DeepSeek-R1-0528-Qwen3-8B"]]["k_valid"] / params[KEY["DeepSeek-R1-0528-Qwen3-8B"]]["k"],
            "Skywork-OR1-Math-7B": params[KEY["Skywork-OR1-Math-7B"]]["k_min"], "Olmo-3-7B-Think": params[KEY["Olmo-3-7B-Think"]]["k_min"],
            "gpt-oss-120b|low": params[KEY["gpt-oss-120b|low"]]["pair_thr"],
            "gpt-oss-120b|medium": params[KEY["gpt-oss-120b|medium"]]["k_min"] / params[KEY["gpt-oss-120b|medium"]]["k"]}
UNIT = {"Qwen3.5-4B": "attempts of 8 stop", "DeepSeek-R1-0528-Qwen3-8B": "share valid", "Skywork-OR1-Math-7B": "attempts of 4 close",
        "Olmo-3-7B-Think": "attempts of 3 close", "gpt-oss-120b|low": "pair agreement", "gpt-oss-120b|medium": "share finished"}
print(f"{'configuration':28s} {'n':>3s}  {'best-accuracy threshold interval':36s} {'acc':>6s}  {'deployed':>8s} {'in interval':>11s}  calibration vs deployment")
ok_all = True
for cfg, key in KEY.items():
    df = A[A.cfg == cfg].copy()
    df["sig"] = df.uid.map(SIG[cfg])
    df = df[df.sig.notna()]
    y = df.y.values
    if params[key]["mode"] == "prior":
        print(f"{cfg:28s} {len(df):3d}  {'prior: always robust':36s} {int((y == 1).sum()):>3d}/{len(df):<2d}  {'prior':>8s} {'-':>11s}  {DIFF[cfg]}")
        continue
    v = np.unique(df.sig.values)
    # a rule "robust iff s >= t" only changes at observed values: t in (v[i-1], v[i]] behaves like t = v[i]
    accs = np.array([((df.sig >= t).astype(int) == y).sum() for t in v])
    best = accs.max()
    lo_hi = [(v[i - 1] if i > 0 else -np.inf, v[i]) for i in np.where(accs == best)[0]]
    dep = DEPLOYED[cfg]
    inside = any(lo < dep <= hi for lo, hi in lo_hi)
    ok_all &= inside or cfg == "gpt-oss-120b|low"
    iv = ", ".join(f"({lo:.3g}, {hi:.3g}]" for lo, hi in lo_hi)
    dep_acc = int(((df.sig >= dep).astype(int) == y).sum())
    print(f"{cfg:28s} {len(df):3d}  {UNIT[cfg] + ' ' + iv:36s} {best:>3d}/{len(df):<2d}  {dep:>8.3g} {('yes' if inside else f'no ({dep_acc}/{len(df)})'):>11s}  {DIFF[cfg]}")
print("\nall data-calibrated thresholds lie in a best-accuracy interval (a compatibility check, not unique regeneration):", ok_all,
      "(gpt-oss low uses the third-party fit; it reaches", end=" ")
g = A[A.cfg == "gpt-oss-120b|low"].copy()
g["sig"] = g.uid.map(SIG["gpt-oss-120b|low"])
print(f"{int(((g.sig >= 0.734).astype(int) == g.y).sum())}/{len(g)} on the public rows)")
