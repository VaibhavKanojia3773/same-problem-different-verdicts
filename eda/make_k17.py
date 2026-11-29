"""Derive kaggle/K17_seeded_readings.py from K13 (camera-ready reruns requested by reviewers V7Tg / LknP / YYXT).

K17 = K13 quick-mode readings + inline forced answers, on the PUBLIC labelled problems, with an explicit sampling seed and several runs per
kernel (AIMO_RUNS="model|K|cap|seed;..."). Earlier Qwen "replicates" (K10/K11/K16) all used vLLM seed 1234, so they were not independent.
    python eda/make_k17.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "kaggle" / "K13_shift_quick.py").read_text(encoding="utf-8")


def sub(old, new, count=1):
    global src
    assert src.count(old) == count, (old, src.count(old))
    src = src.replace(old, new)


sub("# K13 · Shift check (W4): v6 quick-mode readings + inline forced answers on harder unseen problems.\n# (derived from K10 by eda/make_k13.py)",
    "# K17 · Seeded reruns for the camera-ready: quick-mode readings + inline forced answers on the PUBLIC labelled problems,\n"
    "#       with an explicit sampling seed and several runs per kernel (AIMO_RUNS=\"model|K|cap|seed;...\").\n"
    "# (derived from K13 by eda/make_k17.py; K13 was derived from K10 by eda/make_k13.py)")
sub('EXTRA = os.environ.get("AIMO_EXTRA", "aimo2025")', 'EXTRA = os.environ.get("AIMO_EXTRA", "")\nSEED = int(os.environ.get("AIMO_SEED", "1234"))')
sub('OUT = WORK / "K13_out" / SHORT', 'OUT = WORK / "K17_out" / f"{SHORT}_k{K}_c{CAP}_s{SEED}"')
sub('PSET = os.environ.get("AIMO_SET", "hard:80")', 'PSET = os.environ.get("AIMO_SET", "public")')
sub("max_model_len=maxp + CAP + 16, seed=0,", "max_model_len=maxp + CAP + 16, seed=SEED,")
sub("max_tokens=CAP, seed=1234, logprobs=0)", "max_tokens=CAP, seed=SEED, logprobs=0)")
sub('meta = {"model": MODEL, "K": K, "cap": CAP,', 'meta = {"model": MODEL, "K": K, "cap": CAP, "seed": SEED, "set": PSET,')

# vLLM version: AIMO_VLLM (e.g. vllm==0.32.0; Qwen3.5 fails to build a flashinfer kernel on T4 under vllm 0.34)
sub('"--python", str(py), "vllm", "pandas"', '"--python", str(py), os.environ.get("AIMO_VLLM", "vllm"), "pandas"')

# orchestrator: run several (model, K, cap, seed) specs sequentially in one kernel, one worker process each
sub('''    env = dict(os.environ, AIMO_MODEL=MODEL, VLLM_WORKER_MULTIPROC_METHOD="spawn", PYTHONUNBUFFERED="1",
               HF_HUB_DISABLE_PROGRESS_BARS="1", TQDM_DISABLE="1")
    rc = subprocess.call([str(py), "-u", os.path.abspath(__file__), "--worker"], env=env)
    log("worker rc", rc)
    # make the output folder self-describing even on failure
    (OUT / "status.json").write_text(json.dumps({"worker_rc": rc, "elapsed_h": round((time.time() - T0) / 3600, 2)}))''',
    '''    runs = [r.split("|") for r in os.environ.get("AIMO_RUNS", f"{MODEL}|{K}|{CAP}|{SEED}").split(";") if r.strip()]
    status = []
    for m, k, cap, seed in runs:
        env = dict(os.environ, AIMO_MODEL=m, AIMO_K=k, AIMO_CAP=cap, AIMO_SEED=seed, VLLM_WORKER_MULTIPROC_METHOD="spawn",
                   PYTHONUNBUFFERED="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TQDM_DISABLE="1")
        log(f"run {m} K={k} cap={cap} seed={seed}")
        rc = subprocess.call([str(py), "-u", os.path.abspath(__file__), "--worker"], env=env)
        log("worker rc", rc)
        status.append({"model": m, "K": k, "cap": cap, "seed": seed, "worker_rc": rc, "elapsed_h": round((time.time() - T0) / 3600, 2)})
        # make the output folder self-describing even on failure
        (WORK / "K17_out" / "status.json").write_text(json.dumps(status, indent=1))''')
sub('log(f"K07 orchestrator: model={MODEL} K={K} cap={CAP}")', 'log(f"K17 orchestrator: runs={os.environ.get(\'AIMO_RUNS\', MODEL)}")')

out = ROOT / "kaggle" / "K17_seeded_readings.py"
out.write_text(src, encoding="utf-8")
print("wrote", out)
