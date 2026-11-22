# =============================================================================
# K12 · Forced-answer readings on saved traces: cut each saved sample (K07 thinking traces, K10/K11 quick-finish
#       traces) at c tokens, append the answer line ('ANSWER:'; thinking traces get '</think>' first), greedy-decode
#       the answer. Agreement of forced answers across samples at cut c = convergence without waiting for closure.
#                                   (Kaggle: GPU T4 x2, Internet ON, kit v4 + K07/K11 kernel outputs)
# =============================================================================
import glob
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

MODEL = os.environ.get("AIMO_MODEL", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
DEADLINE_H = float(os.environ.get("AIMO_DEADLINE_H", "3.0"))
Q_CUTS = [256, 512, 1024, 1536, 2048, 3072, 4096]  # quick-finish traces (K10/K11)
T_CUTS = [1024, 2048, 3072, 4096, 6144, 8192]  # thinking traces (K07)  # Kaggle max 12 h; leave time to save outputs
T0 = time.time()
WORK = Path(os.environ.get("AIMO_OUT_ROOT", "/kaggle/working"))
SHORT = {"Qwen/Qwen3.5-4B": "qwen35_4b", "Skywork/Skywork-OR1-Math-7B": "skywork_7b", "allenai/Olmo-3-7B-Think": "olmo3_7b_think",
         "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "dsr1_qwen3_8b"}.get(MODEL, re.sub(r"\W+", "_", MODEL))
OUT = WORK / "K12_out" / SHORT
OUT.mkdir(parents=True, exist_ok=True)
LOGF = open(OUT / "log.txt", "a", encoding="utf-8")


def log(*a):
    msg = f"[{time.time() - T0:7.0f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOGF.write(msg + "\n")
    LOGF.flush()


def find_kit():
    hits = sorted(glob.glob("/kaggle/input/**/KIT_MARKER.txt", recursive=True))
    if hits:
        return Path(hits[-1]).parent
    for z in sorted(glob.glob("/kaggle/input/**/*.zip", recursive=True)):  # dataset uploaded as an unextracted zip
        with zipfile.ZipFile(z) as zf:
            if "KIT_MARKER.txt" in zf.namelist():
                zf.extractall("/tmp/kit")
                return Path("/tmp/kit")
    raise FileNotFoundError("aimo-interp-kit not attached")


# ------------------------------------------------------------------ answer parsing (no deps)
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    d = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            d += 1
        elif s[k] == "}":
            d -= 1
            if d == 0:
                return s[j + 1:k]
    return None


def norm_answer(a):
    if a is None:
        return None
    a = a.strip().strip("$").strip().rstrip(".").replace("\\,", "").replace(",", "").replace("\\!", "")
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a).strip()
    if re.search(r"\bnan\b|no solution|does not exist|undefined", a, re.I):
        return "NaN"
    fr = re.fullmatch(r"-?\\d?frac\{(-?\d+)\}\{(\d+)\}", a)
    if fr:
        return f"{fr.group(1)}/{fr.group(2)}"
    m = NUM.search(a)
    if m:
        try:
            f = float(m.group(0))
            return str(int(f)) if f == int(f) else m.group(0)
        except ValueError:
            return m.group(0)
    return a[:40] or None


def extract_answer(text):
    """(answer, closed): answer after </think> (ANSWER: / boxed / last number); closed = reasoning ended on its own."""
    closed = "</think>" in text
    final = text.split("</think>")[-1] if closed else None
    if final is None:
        return None, False
    m = re.findall(r"ANSWER\s*[:：]\s*\**\s*([^\n]+)", final)
    if m:
        return norm_answer(m[-1]), True
    b = _last_boxed(final)
    if b is not None:
        return norm_answer(b), True
    nums = NUM.findall(final[-300:])
    return (norm_answer(nums[-1]) if nums else None), True



# ------------------------------------------------------------------ worker (inside the vLLM venv)
SUFFIX_Q = "\n\nANSWER:"            # quick traces: the reasoning is already in the answer channel
SUFFIX_T = "\n</think>\n\nANSWER:"  # thinking traces: close the reasoning, then force the answer line


def worker():
    import numpy as np
    import pandas as pd
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    kit = find_kit()
    problems = pd.read_parquet(kit / "data" / "problems.parquet").set_index("uid")
    sysp = (kit / "prompts" / "solve.txt").read_text(encoding="utf-8").strip()
    srcs = [("think", f) for f in sorted(glob.glob(f"/kaggle/input/**/K07_out/{SHORT}/samples.parquet", recursive=True))]
    srcs += [("quick", f) for f in sorted(glob.glob(f"/kaggle/input/**/K10_out/{SHORT}/samples.parquet", recursive=True))]
    log("sources", srcs)
    path = snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py", "tokenizer*"])
    probe = "Find the remainder when 2024 is divided by 7. Let $x^2+1=0$."
    tok = AutoTokenizer.from_pretrained(path)
    if tok.decode(tok(probe, add_special_tokens=False)["input_ids"]) != probe:
        tok = PreTrainedTokenizerFast.from_pretrained(path)

    def prompt_of(text, thinking):
        kw = {"tokenize": False, "add_generation_prompt": True}
        if "Qwen3.5" in MODEL:
            kw["enable_thinking"] = thinking
        msgs = [{"role": "system", "content": sysp}, {"role": "user", "content": text.strip()}]
        try:
            p = tok.apply_chat_template(msgs, **kw)
        except Exception:
            p = tok.apply_chat_template([{"role": "user", "content": sysp + "\n\n" + text.strip()}], **kw)
        if not thinking and "Qwen3.5" not in MODEL and "</think>" not in p[-40:]:
            p = p + ("\n</think>\n\n" if p.rstrip("\n").endswith("<think>") else "<think>\n\n</think>\n\n")
        return p

    reqs, rows = [], []
    for kind, f in srcs:
        S = pd.read_parquet(f, columns=["uid", "sample", "n_tokens", "closed", "answer", "token_ids"])
        cuts = Q_CUTS if kind == "quick" else T_CUTS
        suf = tok(SUFFIX_Q if kind == "quick" else SUFFIX_T, add_special_tokens=False)["input_ids"]
        pc = {}
        for r in S.sort_values(["uid", "sample"]).itertuples():
            if r.uid not in problems.index:
                continue
            if r.uid not in pc:
                pc[r.uid] = tok(prompt_of(problems.loc[r.uid, "text"], kind == "think"), add_special_tokens=False)["input_ids"]
            ids = [int(t) for t in r.token_ids]
            for c in cuts:
                row = dict(src=kind, uid=r.uid, sample=int(r.sample),
                           cut=c, reached=len(ids) >= c, closed=bool(r.closed), own=r.answer, forced=None, forced_raw=None, lp=None)
                if not row["reached"] and r.closed:  # finished before the cut: its own answer stands
                    row["forced"] = r.answer
                    rows.append(row)
                    continue
                if kind == "think" and r.closed and "</think>" in tok.decode(ids[:c]):
                    row["forced"] = r.answer       # reasoning already closed within the cut
                    rows.append(row)
                    continue
                reqs.append([int(t) for t in pc[r.uid]] + ids[:c] + [int(t) for t in suf])
                row["_req"] = len(reqs) - 1
                rows.append(row)
    log(f"{len(reqs)} forced-answer requests, {len(rows)} rows; max len {max(map(len, reqs)) if reqs else 0}")
    from vllm import LLM, SamplingParams
    import vllm
    kw = dict(model=path, tokenizer=path, dtype="half", tensor_parallel_size=2, gpu_memory_utilization=0.92,
              max_model_len=max(map(len, reqs)) + 40, seed=0, enable_prefix_caching=("Qwen3.5" not in MODEL))
    if "Qwen3.5" in MODEL:
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    try:
        llm = LLM(**kw)
    except Exception as e:
        log("LLM init retry minimal:", repr(e)[:300])
        kw.pop("limit_mm_per_prompt", None)
        kw["enable_prefix_caching"] = False
        llm = LLM(**kw)
    log(f"vllm {vllm.__version__} ready")
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=40, logprobs=0)  # no newline stop: leading newlines allowed (review 3.6)
    texts, lps = [None] * len(reqs), [None] * len(reqs)
    B = 256
    for s in range(0, len(reqs), B):
        if (time.time() - T0) / 3600 > DEADLINE_H:
            log("deadline")
            break
        outs = llm.generate([{"prompt_token_ids": q} for q in reqs[s:s + B]], sp, use_tqdm=False)
        for j, o in enumerate(outs):
            c = o.outputs[0]
            texts[s + j] = c.text
            lp = [list(d.values())[0].logprob for d in (c.logprobs or []) if d]
            lps[s + j] = float(np.mean(lp)) if lp else None
        log(f"{min(s + B, len(reqs))}/{len(reqs)} done")
        (OUT / "partial_texts.json").write_text(json.dumps(texts[:s + B]))  # progress survives a later crash
    for row in rows:
        i = row.pop("_req", None)
        if i is not None and texts[i] is not None:
            first = next((ln for ln in texts[i].splitlines() if ln.strip()), "")  # first non-empty line
            row["forced"] = norm_answer(first.strip().strip("*").strip()) if first.strip() else None
            row["forced_raw"] = texts[i][:60]
            row["lp"] = lps[i]
    pd.DataFrame(rows).to_parquet(OUT / "forced.parquet", index=False)
    (OUT / "meta.json").write_text(json.dumps({"model": MODEL, "n_req": len(reqs), "sources": srcs,
                                               "elapsed_h": round((time.time() - T0) / 3600, 2)}, indent=1))
    log("worker done")


# ------------------------------------------------------------------ orchestrator
def main():
    log(f"K12 orchestrator: model={MODEL}")
    log(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout)
    venv = Path("/tmp/vllm_venv")
    py = venv / "bin" / "python"
    if not py.exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        subprocess.run([sys.executable, "-m", "uv", "venv", str(venv), "--python", sys.executable, "--seed"], check=True)
        r = subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--python", str(py), "vllm", "pandas", "pyarrow", "wrapt"],
                           capture_output=True, text=True)
        log("uv pip rc", r.returncode, r.stderr[-800:])
    env = dict(os.environ, AIMO_MODEL=MODEL, VLLM_WORKER_MULTIPROC_METHOD="spawn", PYTHONUNBUFFERED="1",
               HF_HUB_DISABLE_PROGRESS_BARS="1", TQDM_DISABLE="1")
    rc = subprocess.call([str(py), "-u", os.path.abspath(__file__), "--worker"], env=env)
    log("worker rc", rc)
    # make the output folder self-describing even on failure
    (OUT / "status.json").write_text(json.dumps({"worker_rc": rc, "elapsed_h": round((time.time() - T0) / 3600, 2)}))


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        main()
