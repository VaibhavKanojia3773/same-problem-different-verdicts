# =============================================================================
# K17 · Seeded reruns for the camera-ready: quick-mode readings + inline forced answers on the PUBLIC labelled problems,
#       with an explicit sampling seed and several runs per kernel (AIMO_RUNS="model|K|cap|seed;...").
# (derived from K13 by eda/make_k17.py; K13 was derived from K10 by eda/make_k13.py)
# K10 · Quick-finish readings: THINKING OFF (Qwen enable_thinking=False; R1-style models get an empty think block
#       prefill), K short attempts: does the model write a complete answer within the cap, and do answers agree?
#       (derived from K07 by eda/make_k10.py; idea credited to EconLearn's 'quick finish')
#                                   (Kaggle: GPU T4 x2, Internet ON, kit v4)
# -----------------------------------------------------------------------------
# For ONE judged model (MODEL below), sample its reasoning on the public problems
# with the ORGANISERS' decoding (T=1.0, top_k=40, top_p=0.95, solve prompt as
# system message, thinking on), K samples per problem, cap CAP new tokens.
# Saves every sample (full token ids, finish reason, parsed answer, token
# logprobs summary) so that offline we can compute, for ANY smaller cap c:
#   finish@c, agreement among finished answers@c, tokens-to-finish, etc.,
# and later extract white-box hidden states on the saved traces.
# vLLM runs in an isolated venv; HF transformers fallback if vLLM fails.
# Output: /kaggle/working/K07_out/<model>/{samples.parquet, meta.json, log}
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

MODEL = os.environ.get("AIMO_MODEL", "__MODEL__")
K = int(os.environ.get("AIMO_K", "16"))
CAP = int(os.environ.get("AIMO_CAP", "2048"))
DEADLINE_H = float(os.environ.get("AIMO_DEADLINE_H", "10.8"))  # Kaggle max 12 h; leave time to save outputs
CHUNK = int(os.environ.get("AIMO_CHUNK", "6"))  # problems per vLLM call
EXTRA = os.environ.get("AIMO_EXTRA", "")
SEED = int(os.environ.get("AIMO_SEED", "1234"))  # also run AIMO-2025 reference problems
T0 = time.time()
WORK = Path(os.environ.get("AIMO_OUT_ROOT", "/kaggle/working"))
SHORT = {"Qwen/Qwen3.5-4B": "qwen35_4b", "Skywork/Skywork-OR1-Math-7B": "skywork_7b", "allenai/Olmo-3-7B-Think": "olmo3_7b_think",
         "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "dsr1_qwen3_8b"}.get(MODEL, re.sub(r"\W+", "_", MODEL))
OUT = WORK / "K17_out" / f"{SHORT}_k{K}_c{CAP}_s{SEED}"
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
def worker():
    import numpy as np
    import pandas as pd
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    kit = find_kit()
    problems = pd.read_parquet(kit / "data" / "problems.parquet")
    labels = pd.read_parquet(kit / "data" / "labels_train_main_v2.parquet")
    sysp = (kit / "prompts" / "solve.txt").read_text(encoding="utf-8").strip()
    mine = set(labels.uid[labels.model_id == MODEL])
    PSET = os.environ.get("AIMO_SET", "public")
    if PSET.startswith("hard"):  # unseen MathArena problems + unlabelled AIMO-2025 reference problems (test-like)
        n = int(PSET.split(":")[1]) if ":" in PSET else 80
        pool = problems[problems.sources.str.contains("matharena") & ~problems.uid.isin(labels.uid)
                        & ~problems.template_key.isin(set(labels.template_key))]
        aimo = problems[problems.sources.str.contains("aimo2025") & ~problems.uid.isin(labels.uid)]
        sel = pd.concat([aimo, pool.sample(frac=1.0, random_state=7).head(n)]).drop_duplicates("uid").copy()
    elif PSET.startswith("matharena"):  # label-free closure data on unseen MathArena problems (not train templates)
        n = int(PSET.split(":")[1]) if ":" in PSET else 100
        pool = problems[problems.sources.str.contains("matharena") & ~problems.uid.isin(labels.uid)
                        & ~problems.template_key.isin(set(labels.template_key))]
        order = pool.sample(frac=1.0, random_state=7)  # one fixed shuffle; "-rev" takes problems from the other end
        sel = (order.iloc[::-1] if "-rev" in PSET else order).head(n).copy()
    else:
        sel = problems[problems.uid.isin(labels.uid) | (problems.sources.str.contains(EXTRA) if EXTRA else False)].copy()
    sel["prio"] = [0 if u in mine else 1 for u in sel.uid]  # own labelled problems first
    sel = sel.sort_values(["prio", "n_chars"]).reset_index(drop=True)
    done = set()
    sp_file = OUT / "samples.parquet"
    if sp_file.exists():
        done = set(pd.read_parquet(sp_file).uid)
    log(f"{SHORT}: {len(sel)} problems ({len(mine)} labelled for this model), already done {len(done)}; K={K} cap={CAP}")

    path = snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py", "tokenizer*"])
    probe = "Find the remainder when 2024 is divided by 7. Let $x^2+1=0$."
    tok = AutoTokenizer.from_pretrained(path)
    if tok.decode(tok(probe, add_special_tokens=False)["input_ids"]) != probe:
        tok = PreTrainedTokenizerFast.from_pretrained(path)

    def prompt_of(text):
        kw = {"tokenize": False, "add_generation_prompt": True}
        if "Qwen3.5" in MODEL:
            kw["enable_thinking"] = False
        msgs = [{"role": "system", "content": sysp}, {"role": "user", "content": text.strip()}]
        try:
            p = tok.apply_chat_template(msgs, **kw)
        except Exception:
            p = tok.apply_chat_template([{"role": "user", "content": sysp + "\n\n" + text.strip()}], **kw)
        if "Qwen3.5" not in MODEL and "</think>" not in p[-40:]:  # R1-style: prefill an empty reasoning block
            p = p + ("\n</think>\n\n" if p.rstrip("\n").endswith("<think>") else "<think>\n\n</think>\n\n")
        return p

    prompts = {r.uid: tok(prompt_of(r.text), add_special_tokens=False)["input_ids"] for _, r in sel.iterrows()}
    maxp = max(len(v) for v in prompts.values())
    # the template may already open <think> (Qwen3.5, Olmo, Skywork); record it to rebuild full text offline
    prefix_open = {u: False for u in sel.uid}  # thinking is closed in the prompt itself

    from vllm import LLM, SamplingParams
    import vllm
    kw = dict(model=path, tokenizer=path, dtype="half", tensor_parallel_size=2, gpu_memory_utilization=0.92,
              max_model_len=maxp + CAP + 16, seed=SEED, enable_prefix_caching=("Qwen3.5" not in MODEL))
    if "Qwen3.5" in MODEL:
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    t = time.time()
    try:
        llm = LLM(**kw)
    except Exception as e:
        log("LLM init failed with mm limits / prefix cache:", repr(e)[:300], "-> retry minimal")
        kw.pop("limit_mm_per_prompt", None)
        kw["enable_prefix_caching"] = False
        llm = LLM(**kw)
    log(f"vllm {vllm.__version__} engine ready in {time.time() - t:.0f}s")
    sp = SamplingParams(n=K, temperature=1.0, top_k=40, top_p=0.95, max_tokens=CAP, seed=SEED, logprobs=0)

    recs = pd.read_parquet(sp_file).to_dict("records") if sp_file.exists() else []
    todo = [u for u in sel.uid if u not in done]
    gen_tok, tg = 0, time.time()
    for s in range(0, len(todo), CHUNK):
        if (time.time() - T0) / 3600 > DEADLINE_H:
            log("deadline reached; stopping")
            break
        batch = todo[s:s + CHUNK]
        outs = llm.generate([{"prompt_token_ids": prompts[u]} for u in batch], sp, use_tqdm=False)
        for u, o in zip(batch, outs):
            for k, c in enumerate(o.outputs):
                ids = list(c.token_ids)
                text = ("<think>\n" if prefix_open[u] else "") + tok.decode(ids, skip_special_tokens=False)
                closed = c.finish_reason == "stop"  # wrote a complete answer within the cap
                ans = extract_answer("</think>" + text)[0] if closed else None
                close_pos = len(ids) if closed else None
                lps = [list(d.values())[0].logprob for d in (c.logprobs or []) if d]
                lps = np.array(lps, dtype=np.float32) if lps else np.zeros(1, np.float32)
                q = len(lps) // 4 or 1
                recs.append({"model": MODEL, "uid": u, "sample": k, "n_tokens": len(ids), "finish": c.finish_reason,
                             "closed": closed, "close_pos": close_pos, "answer": ans,
                             "lp_mean": float(lps.mean()), "lp_q1": float(lps[:q].mean()), "lp_q4": float(lps[-q:].mean()),
                             "lp_min_frac": float((lps < -2.3).mean()),
                             "n_wait": text.count("Wait"), "tail": text[-400:], "token_ids": ids})
                gen_tok += len(ids)
        # K12 protocol inline: unfinished attempts are cut, "\n\nANSWER:" appended, greedy 16 tokens (strict parse offline)
        sfx = tok("\n\nANSWER:", add_special_tokens=False)["input_ids"]
        new = [r for r in recs if r["uid"] in batch and not r["closed"] and "forced_raw" not in r]
        if new:
            fo = llm.generate([{"prompt_token_ids": prompts[r["uid"]] + list(r["token_ids"]) + sfx} for r in new],
                              SamplingParams(n=1, temperature=0.0, max_tokens=16), use_tqdm=False)
            for r, o in zip(new, fo):
                r["forced_raw"] = tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True)
        pd.DataFrame(recs).to_parquet(sp_file, index=False)
        el = time.time() - tg
        dfr = pd.DataFrame(recs)
        log(f"{SHORT}: {dfr.uid.nunique()}/{len(sel)} problems | {gen_tok / 1e6:.2f}M new tokens in {el / 60:.1f} min = "
            f"{gen_tok / max(el, 1):.0f} tok/s | closed {dfr.closed.mean():.2f} | median tokens {dfr.n_tokens.median():.0f}")
    meta = {"model": MODEL, "K": K, "cap": CAP, "seed": SEED, "set": PSET, "vllm": vllm.__version__, "n_problems": int(pd.DataFrame(recs).uid.nunique()),
            "elapsed_h": round((time.time() - T0) / 3600, 2), "tok_per_s": round(gen_tok / max(time.time() - tg, 1), 1),
            "decoding": "T=1.0 top_k=40 top_p=0.95 solve.txt system prompt, thinking on"}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    log("worker done", meta)


# ------------------------------------------------------------------ orchestrator
def main():
    log(f"K17 orchestrator: runs={os.environ.get('AIMO_RUNS', MODEL)}")
    log(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout)
    venv = Path("/tmp/vllm_venv")
    py = venv / "bin" / "python"
    if not py.exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        subprocess.run([sys.executable, "-m", "uv", "venv", str(venv), "--python", sys.executable, "--seed"], check=True)
        r = subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--python", str(py), os.environ.get("AIMO_VLLM", "vllm"), "pandas", "pyarrow", "wrapt"],
                           capture_output=True, text=True)
        log("uv pip rc", r.returncode, r.stderr[-800:])
    runs = [r.split("|") for r in os.environ.get("AIMO_RUNS", f"{MODEL}|{K}|{CAP}|{SEED}").split(";") if r.strip()]
    status = []
    for m, k, cap, seed in runs:
        env = dict(os.environ, AIMO_MODEL=m, AIMO_K=k, AIMO_CAP=cap, AIMO_SEED=seed, VLLM_WORKER_MULTIPROC_METHOD="spawn",
                   PYTHONUNBUFFERED="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TQDM_DISABLE="1")
        log(f"run {m} K={k} cap={cap} seed={seed}")
        rc = subprocess.call([str(py), "-u", os.path.abspath(__file__), "--worker"], env=env)
        log("worker rc", rc)
        status.append({"model": m, "K": k, "cap": cap, "seed": seed, "worker_rc": rc, "elapsed_h": round((time.time() - T0) / 3600, 2)})
        # make the output folder self-describing even on failure
        (WORK / "K17_out" / "status.json").write_text(json.dumps(status, indent=1))


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        main()
