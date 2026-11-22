# =============================================================================
# K02 (v2) · Prompt-level internals for every problem x 4 small models
#                                                 (Kaggle: GPU T4 x2, Internet ON)
# -----------------------------------------------------------------------------
# v2 (2026-10-02): fixes the v1 GPU-memory leak (models were never freed ->
#   Qwen3.5 / Olmo OOM), OOM-safe per-problem forward with logits only where
#   needed, fp16->bf16 fallback, kit v2 problem set (~450 problems).
#   RUN IN A FRESH SESSION (Run -> Restart) - do not reuse a kernel that already
#   ran K01/K02.
# -----------------------------------------------------------------------------
# Purpose : one forward pass per (problem, prompt-view) -> cheap white-box signals
#           that are also cheap at evaluation time (no generation):
#   * hidden states of the LAST prompt token, every layer       (2 prompt views)
#   * hidden states MEAN-pooled over the problem tokens, every layer (sys view)
#   * memorisation / familiarity of the problem text: mean token log-prob,
#     Min-K% (10/20%), Min-K%++ (20%), span entropy, top-1 fraction
#   * next-token distribution at the end of the prompt (entropy, top-1 prob)
#   * partial-completion recall: first 50% of the raw problem -> greedy decode,
#     overlap with the true continuation
# Input   : dataset `aimo-interp-kit` (v2)
# Output  : /kaggle/working/K02_out/<model_short>/{hs_last_sys_solve.npy,
#           hs_last_user_only.npy, hs_mean_sys_solve.npy, feats.csv, order.csv, meta.json}
# Runtime : ~15-20 min per model; all 4 models ~70-80 min
# Env vars: AIMO_MODELS (comma list) | AIMO_SKIP_INSTALL=1 | AIMO_RECALL=0 to skip
#           recall | AIMO_RECALL_TOKENS=24 | AIMO_DTYPE=float16|bfloat16
# =============================================================================
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

SCRIPT_ID = "K02"
OUT = Path(os.environ.get("AIMO_OUT_ROOT", "/kaggle/working")) / f"{SCRIPT_ID}_out"
CACHE = Path(os.environ.get("AIMO_CACHE", "/tmp/hf_models"))
OUT.mkdir(parents=True, exist_ok=True)
VIEWS = ["sys_solve", "user_only"]
DO_RECALL = os.environ.get("AIMO_RECALL", "1") != "0"
RECALL_TOKENS = int(os.environ.get("AIMO_RECALL_TOKENS", "24"))
DTYPE = os.environ.get("AIMO_DTYPE", "float16")


def _find_kit():
    if os.environ.get("AIMO_KIT_DIR"):
        return Path(os.environ["AIMO_KIT_DIR"])
    for base in [Path("/kaggle/input"), Path.cwd()]:
        for m in base.rglob("KIT_MARKER.txt") if base.exists() else []:
            return m.parent
    raise FileNotFoundError("attach the aimo-interp-kit dataset")


KIT = _find_kit()
sys.path.insert(0, str(KIT))
from aimo_kit import common as C  # noqa: E402  (sets PYTORCH_ALLOC_CONF before torch import)

C.init_log(OUT, SCRIPT_ID)
C.log("kit:", KIT, (KIT / "KIT_MARKER.txt").read_text().strip())
if not os.environ.get("AIMO_SKIP_INSTALL"):
    inst = C.install_runtime()
    C.log("pip rc:", inst.get("pip_returncode"))
C.log("versions:", C.lib_versions())

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

tables = C.load_kit_tables(KIT)
problems = tables["problems"].sort_values("n_chars").reset_index(drop=True)
if int(os.environ.get("AIMO_MAX_PROBLEMS", "0")) > 0:  # smoke tests only
    problems = problems.head(int(os.environ["AIMO_MAX_PROBLEMS"])).reset_index(drop=True)
sys_prompt = C.solve_system_prompt(KIT)
N = len(problems)
PROBLEMS_SIG = __import__("hashlib").sha1("|".join(problems.uid).encode()).hexdigest()[:16]
C.log(f"{N} problems; sources: {problems.sources.value_counts().to_dict()}")


def span_logprob_feats(logits_span: torch.Tensor, target: torch.Tensor, chunk: int = 128) -> dict:
    """logits_span[t] predicts target[t]. Chunked to bound memory (vocab up to 248k)."""
    lps, zpps, tops, ents = [], [], [], []
    for s in range(0, logits_span.shape[0], chunk):
        logp = F.log_softmax(logits_span[s:s + chunk].float(), dim=-1)
        tg = target[s:s + chunk]
        lp = logp.gather(1, tg[:, None])[:, 0]
        p = logp.exp()
        mu = (p * logp).sum(-1)
        var = (p * logp.pow(2)).sum(-1) - mu.pow(2)
        lps.append(lp)
        zpps.append((lp - mu) / var.clamp_min(1e-6).sqrt())
        tops.append((logp.argmax(-1) == tg).float())
        ents.append(-mu)
        del logp, p
    lp_np = torch.cat(lps).cpu().numpy()
    zpp_np = torch.cat(zpps).cpu().numpy()
    n = len(lp_np)

    def low_mean(x, frac):
        k = max(1, int(round(frac * len(x))))
        return float(np.sort(x)[:k].mean())

    return {
        "span_n_tok": n,
        "lp_mean": float(lp_np.mean()),
        "lp_min10": low_mean(lp_np, 0.10),
        "lp_min20": low_mean(lp_np, 0.20),
        "lp_std": float(lp_np.std()),
        "minkpp20": low_mean(zpp_np, 0.20),
        "zpp_mean": float(zpp_np.mean()),
        "top1_frac": float(torch.cat(tops).mean()),
        "span_entropy_mean": float(torch.cat(ents).mean()),
        "lp_mean_second_half": float(lp_np[n // 2:].mean()) if n >= 4 else float(lp_np.mean()),
    }


def final_pos_feats(logits_last: torch.Tensor, tok, prefix: str) -> dict:
    logp = F.log_softmax(logits_last.float(), dim=-1)
    p = logp.exp()
    top = torch.topk(p, 2)
    return {
        f"{prefix}_next_entropy": float(-(p * logp).sum()),
        f"{prefix}_next_top1_p": float(top.values[0]),
        f"{prefix}_next_top2_margin": float(top.values[0] - top.values[1]),
        f"{prefix}_next_top1_tok": tok.convert_ids_to_tokens(int(top.indices[0])),
    }


def forward(model, ids, dev, keep: int):
    """Forward with hidden states; keep only the last `keep` logits positions if supported."""
    x = torch.tensor([ids], device=dev)
    try:
        return model(input_ids=x, output_hidden_states=True, use_cache=False, logits_to_keep=keep)
    except TypeError:
        return model(input_ids=x, output_hidden_states=True, use_cache=False)


@torch.inference_mode()
def encode_problem(model, tok, hf_id, text, dev):
    feat, last, mean = {}, {}, None
    for view in VIEWS:
        pr = C.build_prompt(tok, hf_id, text, view, sys_prompt)
        ids, a, b = C.problem_token_span(tok, pr, text)
        T = len(ids)
        if view == "sys_solve":
            if a is None or b is None or b - a < 2:
                a, b = max(1, T - 64), T
                feat["span_fallback"] = 1
            keep = T - (a - 1)  # logits for positions a-1 .. T-1
        else:
            keep = 1
        out = forward(model, ids, dev, keep)
        hs = out.hidden_states
        last[view] = torch.stack([h[0, -1].float().cpu() for h in hs]).numpy().astype(np.float16)
        logits = out.logits[0]
        off = T - logits.shape[0]  # absolute position of logits[0]
        feat[f"{view}_n_prompt_tok"] = T
        feat.update(final_pos_feats(logits[-1], tok, view))
        if view == "sys_solve":
            mean = torch.stack([h[0, a:b].float().mean(0).cpu() for h in hs]).numpy().astype(np.float16)
            tgt = torch.tensor(ids[a:b], device=logits.device)
            feat.update(span_logprob_feats(logits[a - 1 - off: b - 1 - off], tgt))
        out = hs = logits = None
    return feat, last, mean


@torch.inference_mode()
def recall_feats(model, tok, text: str, dev) -> dict:
    ids = tok(text.strip(), add_special_tokens=True)["input_ids"]
    n = len(ids)
    if n < 16:
        return {"recall_n_target": 0}
    cut = n // 2
    tgt = ids[cut: cut + RECALL_TOKENS]
    inp = torch.tensor([ids[:cut]], device=dev)
    gen = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=len(tgt), do_sample=False,
                         pad_token_id=tok.pad_token_id)
    g = gen[0, cut:].tolist()
    m = min(len(g), len(tgt))
    pos_acc = sum(int(a == b) for a, b in zip(g[:m], tgt[:m])) / max(1, len(tgt))
    pref = 0
    for a, b in zip(g, tgt):
        if a != b:
            break
        pref += 1
    return {"recall_n_target": len(tgt), "recall_pos_acc": pos_acc, "recall_prefix_frac": pref / max(1, len(tgt)),
            "recall_text": tok.decode(g)[:200]}


def load_checked(path, hf_id, tok):
    """Load (retry once on OOM), check numerics on the longest problem, fall back to bf16."""
    dtype_used = DTYPE
    model = None
    for attempt in range(2):
        try:
            model = C.load_model(path, dtype_used)
            break
        except torch.cuda.OutOfMemoryError:
            C.log(f"OOM while loading (attempt {attempt}); cleaning up and retrying")
            model = None
            C.cleanup()
    if model is None:
        raise RuntimeError("could not load model")
    dev = C.input_device(model)
    feat, last, _ = encode_problem(model, tok, hf_id, problems.text.iloc[-1], dev)
    finite = bool(np.isfinite(last["sys_solve"].astype(np.float32)).all()) and np.isfinite(feat["lp_mean"])
    if not finite and dtype_used == "float16":
        C.log("non-finite activations in fp16 -> reloading in bf16")
        model = None
        C.cleanup()
        dtype_used = "bfloat16"
        model = C.load_model(path, dtype_used)
        dev = C.input_device(model)
        feat, last, _ = encode_problem(model, tok, hf_id, problems.text.iloc[-1], dev)
    L, D = last["sys_solve"].shape
    return model, dev, dtype_used, L, D


models = os.environ.get("AIMO_MODELS")
models = [m.strip() for m in models.split(",")] if models else C.SMALL_MODELS

for hf_id in models:
    short = C.short_name(hf_id)
    mdir = OUT / short
    if (mdir / "meta.json").exists():
        old = json.loads((mdir / "meta.json").read_text())
        if old.get("n_problems") == N and old.get("problems_sig", PROBLEMS_SIG) == PROBLEMS_SIG:
            C.log(f"skip {short}: already done for this problem set")
            continue
        C.log(f"{short}: existing output is from another kit/problem set ({old.get('kit', 'v1')}, n={old.get('n_problems')}) -> recomputing")
        shutil.rmtree(mdir, ignore_errors=True)
    mdir.mkdir(parents=True, exist_ok=True)
    path = model = tok = None
    t_model = time.time()
    try:
        path = C.download_model(hf_id, CACHE)
        tok = C.load_tokenizer(path, hf_id)
        model, dev, dtype_used, L, D = load_checked(path, hf_id, tok)
        C.log(f"{short}: L={L} D={D} dtype={dtype_used} mem={C.gpu_mem()}")

        hs_last = {v: np.zeros((N, L, D), dtype=np.float16) for v in VIEWS}
        hs_mean = np.zeros((N, L, D), dtype=np.float16)
        rows = []
        n_err = 0
        t_fw = time.time()
        for i, r in problems.iterrows():
            feat = {"uid": r.uid}
            for attempt in range(2):
                try:
                    f_, last, mean = encode_problem(model, tok, hf_id, r.text, dev)
                    feat.update(f_)
                    for v in VIEWS:
                        hs_last[v][i] = last[v]
                    hs_mean[i] = mean
                    break
                except torch.cuda.OutOfMemoryError:
                    C.cleanup()
                    if attempt == 1:
                        feat["fw_error"] = "OOM"
                        n_err += 1
                        C.log(f"{short}: OOM on problem {i} ({r.n_chars} chars) - recorded as missing")
            rows.append(feat)
            if i % 50 == 0:
                C.log(f"{short}: fw {i}/{N} ({time.time() - t_fw:.0f}s) mem={C.gpu_mem()}")
        t_fw = time.time() - t_fw

        t_rc = time.time()
        if DO_RECALL:
            for i, r in problems.iterrows():
                try:
                    rows[i].update(recall_feats(model, tok, r.text, dev))
                except Exception as e:  # keep going
                    rows[i]["recall_error"] = str(e)[:200]
                    C.cleanup()
                if i % 100 == 0:
                    C.log(f"{short}: recall {i}/{N} ({time.time() - t_rc:.0f}s)")
        t_rc = time.time() - t_rc

        for v in VIEWS:
            np.save(mdir / f"hs_last_{v}.npy", hs_last[v])
        np.save(mdir / "hs_mean_sys_solve.npy", hs_mean)
        pd.DataFrame(rows).to_csv(mdir / "feats.csv", index=False)
        problems[["uid"]].to_csv(mdir / "order.csv", index=False)
        C.save_json({"hf_id": hf_id, "short": short, "n_problems": N, "n_hidden_states": L, "hidden": D, "dtype": dtype_used,
                     "views": VIEWS, "recall": DO_RECALL, "recall_tokens": RECALL_TOKENS, "n_forward_errors": n_err,
                     "forward_s": round(t_fw, 1), "recall_s": round(t_rc, 1), "total_s": round(time.time() - t_model, 1),
                     "tokenizer": type(tok).__name__, "kit": (KIT / "KIT_MARKER.txt").read_text().strip(), "problems_sig": PROBLEMS_SIG,
                     "versions": C.lib_versions()}, mdir / "meta.json")
        C.log(f"{short}: DONE fw={t_fw:.0f}s recall={t_rc:.0f}s errors={n_err} total={time.time() - t_model:.0f}s")
        hs_last = hs_mean = None
    except Exception as e:
        C.log(f"{short} FAILED: {type(e).__name__}: {e}")
        C.save_json({"error": str(e), "traceback": traceback.format_exc()}, mdir / "error.json")
    finally:
        model = tok = None  # drop references BEFORE cleanup (the v1 bug)
        C.cleanup()
        if path is not None:
            shutil.rmtree(path, ignore_errors=True)

(OUT / "K02_DONE.txt").write_text("ok\n")
C.log("ALL DONE ->", OUT)
