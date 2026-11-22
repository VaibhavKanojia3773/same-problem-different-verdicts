# =============================================================================
# K08 · White-box: hidden states along the saved K07 traces (no generation)
#                       (Kaggle: GPU T4 x2; inputs: aimo-interp-kit + K07 kernel outputs)
# -----------------------------------------------------------------------------
# For every saved K07 sample (model, problem, sample) rebuild prompt + generated
# tokens, run ONE forward pass over prompt + first MAXGEN generated tokens and keep
# the hidden state at positions: end of prompt, +128, +256, +512, +1024, +2048
# generated tokens, at every 2nd layer in the middle 20-80% of depth.
# Offline we train a probe: early-trace hidden state -> "reasoning closes within c"
# (label-free target available for every sample) and -> robustness label.
# Output: /kaggle/working/K08_out/<model>.npz + meta.csv per model (saved per model).
# =============================================================================
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
OUT = Path("/kaggle/working/K08_out")
OUT.mkdir(parents=True, exist_ok=True)
MAXGEN = 2048
OFFS = [0, 128, 256, 512, 1024, 2048]
BUDGET_S = float(os.environ.get("AIMO_BUDGET_S", "3000"))


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.13.0", "accelerate==1.13.0"], capture_output=True, text=True)
log("pip rc", r.returncode)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast  # noqa: E402

kit = Path(sorted(glob.glob("/kaggle/input/**/KIT_MARKER.txt", recursive=True))[-1]).parent
problems = pd.read_parquet(kit / "data" / "problems.parquet").set_index("uid")
sysp = (kit / "prompts" / "solve.txt").read_text(encoding="utf-8").strip()
_prio = {"skywork_7b": 0, "dsr1_qwen3_8b": 1, "qwen35_4b": 2}
sample_files = sorted(glob.glob("/kaggle/input/**/K07_out/*/samples.parquet", recursive=True), key=lambda f: _prio.get(Path(f).parent.name, 9))
log("kit", kit, "| sample files", sample_files)


def build_prompt(tok, mid, text):
    kw = {"tokenize": False, "add_generation_prompt": True}
    if "Qwen3.5" in mid:
        kw["enable_thinking"] = True
    msgs = [{"role": "system", "content": sysp}, {"role": "user", "content": text.strip()}]
    try:
        return tok.apply_chat_template(msgs, **kw)
    except Exception:
        return tok.apply_chat_template([{"role": "user", "content": sysp + "\n\n" + text.strip()}], **kw)


for f in sample_files:
    S = pd.read_parquet(f)
    mid = S.model.iloc[0]
    short = Path(f).parent.name
    if (OUT / f"{short}.npz").exists():
        continue
    if time.time() - T0 > BUDGET_S:
        log("budget reached, stop")
        break
    t = time.time()
    path = snapshot_download(mid, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py", "tokenizer*"])
    tok = AutoTokenizer.from_pretrained(path)
    probe = "Find the remainder when 2024 is divided by 7. Let $x^2+1=0$."
    if tok.decode(tok(probe, add_special_tokens=False)["input_ids"]) != probe:
        tok = PreTrainedTokenizerFast.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, device_map="auto",
                                                 max_memory={0: "14GiB", 1: "14GiB"})
    model.eval()
    dev = model.get_input_embeddings().weight.device
    L = model.config.get_text_config().num_hidden_layers + 1
    layers = [l for l in range(2, L, 2) if 0.2 <= l / (L - 1) <= 0.8]
    log(f"{short}: loaded in {time.time() - t:.0f}s, L={L}, layers={layers}, samples={len(S)}")
    H, meta = [], []
    with torch.inference_mode():
        for i, r in S.iterrows():
            pids = tok(build_prompt(tok, mid, problems.text[r.uid]), add_special_tokens=False)["input_ids"]
            gen = list(r.token_ids)[:MAXGEN]
            ids = torch.tensor([pids + gen], device=dev)
            o = model(input_ids=ids, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            pos = [min(len(pids) - 1 + k, len(pids) + len(gen) - 1) for k in OFFS]
            H.append(np.stack([np.stack([o.hidden_states[l][0, p].float().cpu().numpy() for l in layers]) for p in pos]).astype(np.float16))
            meta.append({"model": mid, "uid": r.uid, "sample": int(r["sample"]), "n_tokens": int(r.n_tokens), "closed": bool(r.closed),
                         "close_pos": r.close_pos, "answer": r.answer, "n_gen_used": len(gen), "prompt_len": len(pids)})
            o = None
    np.savez_compressed(OUT / f"{short}.npz", H=np.stack(H), offs=np.array(OFFS), layers=np.array(layers))
    pd.DataFrame(meta).to_csv(OUT / f"{short}_meta.csv", index=False)
    log(f"{short}: saved {np.stack(H).shape} in {time.time() - t:.0f}s")
    model = None
    torch.cuda.empty_cache()
(OUT / "done.json").write_text(json.dumps({"elapsed_s": round(time.time() - T0)}))
log("done")
