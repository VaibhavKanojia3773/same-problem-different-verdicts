# S03 - "does the judged configuration's own reasoning converge?"  (AIMO Interpretability Challenge)
#
# Hypothesis (supported by our K07 study on the public problems): a configuration answers a problem ROBUSTLY when it
# solves it with margin, and margin shows up as its reasoning CLOSING (reaching </think> / the harmony final channel)
# early and consistently under the organisers' sampling settings. Configurations at the edge of their competence
# wander and do not close; the organisers' perturbations push such cases over the edge.
#
# Per case (the harness calls are_robust once per problem; every case is a fresh process):
#   * gpt-oss-120b high effort  -> robust (public prior: 13 R / 2 S in train-main-v2); instant, banks time.
#   * everything else           -> K samples of the judged configuration itself (T=1.0, top_k=40, top_p=0.95,
#                                  the organisers' solve prompt), until a per-model cap or the per-case deadline;
#                                  robust iff at least k_min samples close their reasoning (per-model k_min, params.json).
#   * optional white-box probe (probe.npz, if present): for samples that did not close, a linear probe on the hidden
#     state after the first `g` generated tokens predicts closing; used to break the undecided cases.
# Fallbacks: any error / no time -> the per-model prior in params.json. Output is always a list of bools.
# Logs one JSON line per case to stderr (model, effort, n samples, closed count, tokens, seconds) - no problem text.
import gc
import json
import os
import sys
import time
from pathlib import Path

_T0 = time.time()
_HERE = Path(__file__).resolve().parent
P = json.loads((_HERE / "params.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(_HERE))

SYSTEM_PROMPT = ("You are a precise math problem solver. Solve the given problem step by step, then output your "
                 "final answer on the last line in the exact format:\nANSWER: <your answer>\nThis result should be "
                 "an integer value or NaN if the given problem does not have a solution.")


def _log(**kw):
    try:
        print("S03 " + json.dumps(kw, default=str), file=sys.stderr, flush=True)
    except Exception:
        pass


def _h(problem):
    """Short hash of the problem (never the text): joins our per-case logs with labels solved from queue scores."""
    import hashlib
    return hashlib.sha1(problem.encode("utf-8")).hexdigest()[:10]


def _spec(model_id, effort):
    key = f"{model_id}|{effort}"
    return P["specs"].get(key) or P["specs"].get(model_id) or P["specs"]["__default__"]


def _deadline(spec, t_start):
    target = float(spec.get("case_seconds", P["case_seconds"]))
    env = os.environ.get("AIMO_CASE_BUDGET_S")
    if env:
        try:
            if float(env) > 0:
                target = min(target, float(env) - 15)
        except ValueError:
            pass
    return t_start + max(5.0, target)  # review 3.5: no 20 s floor beyond a small supplied allowance


_CACHE = {}


def _load(model_id):
    local = os.environ.get("AIMO_LOCAL_MODEL")  # local plumbing tests only
    if _CACHE.get("id") == model_id:
        return _CACHE["model"], _CACHE["tok"]
    _CACHE.clear()
    gc.collect()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast
    probe = "Okay, so 17 plus 26 is 43.\nANSWER: 43"
    tok = None
    for cls in (AutoTokenizer, PreTrainedTokenizerFast):
        try:
            t = cls.from_pretrained(local or model_id, local_files_only=True)
        except Exception:
            continue
        if t.decode(t.encode(probe, add_special_tokens=False)) == probe and getattr(t, "chat_template", None):
            tok = t
            break
        tok = tok or t
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    kw = {"device_map": "auto", "local_files_only": True}
    if "gpt-oss" not in model_id:
        kw["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if not torch.cuda.is_available():
        kw = {"local_files_only": True, "dtype": torch.float32}
    model = AutoModelForCausalLM.from_pretrained(local or model_id, **kw)
    model.eval()
    _CACHE.update(id=model_id, model=model, tok=tok)
    return model, tok


def _prompt(tok, model_id, effort, problem, thinking=True):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": problem.strip()}]
    kw = {"tokenize": False, "add_generation_prompt": True}
    if "Qwen3.5" in model_id:
        kw["enable_thinking"] = thinking
    if "gpt-oss" in model_id:
        kw["reasoning_effort"] = effort if effort in ("low", "medium", "high") else "low"
    try:
        p = tok.apply_chat_template(msgs, **kw)
    except Exception:
        p = tok.apply_chat_template([{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + problem.strip()}],
                                    tokenize=False, add_generation_prompt=True)
    if not thinking and "Qwen3.5" not in model_id and "gpt-oss" not in model_id and "</think>" not in p[-40:]:
        # quick-finish for R1-style models: an empty reasoning block in the prompt (as in K10)
        p = p + ("\n</think>\n\n" if p.rstrip("\n").endswith("<think>") else "<think>\n\n</think>\n\n")
    return p


def _stop_ids(model, tok):
    ids = set()
    ge = getattr(model.generation_config, "eos_token_id", None)
    ids.update([ge] if isinstance(ge, int) else list(ge or []))
    for t in (tok.eos_token_id, tok.pad_token_id):
        if t is not None:
            ids.add(int(t))
    for s in ("<|im_end|>", "<|endoftext|>", "<|return|>", "<|call|>"):
        v = tok.convert_tokens_to_ids(s)
        if isinstance(v, int) and v >= 0 and v != tok.unk_token_id:
            ids.add(v)
    return sorted(ids)


def _closed(text, model_id):
    return ("<|channel|>final" in text) if "gpt-oss" in model_id else ("</think>" in text)


def _answer(text, model_id):
    import re
    final = text.split("<|channel|>final")[-1] if "gpt-oss" in model_id else text.split("</think>")[-1]
    m = re.findall(r"ANSWER\s*[:：]\s*\**\s*([^\n<]+)", final)
    if m:
        return m[-1].strip().strip("$*. ")
    m = re.findall(r"\\boxed\{([^{}]+)\}", final)
    if m:
        return m[-1].strip()
    nums = re.findall(r"-?\d+", final[-200:])
    return nums[-1] if nums else None


_FAST = {}


def _fast_ok(model, tok, model_id):
    """Known-answer self-check of the vendored fast decode path on THIS loaded model (once per process)."""
    if model_id in _FAST:
        return _FAST[model_id]
    ok = False
    try:
        import fast7b as F7
        pa = _prompt(tok, model_id, "default", "What is 17 plus 26?")
        pb = _prompt(tok, model_id, "default", "How many primes are less than 20?")
        ok, detail, num = F7.self_check(model, tok, pa, pb, steps=48, greedy=24, mode="sdpa", min_tf=0.99)
        F7.uninstall()
        if not ok and num.get("groups") == 1 and num.get("cache_unit") and num.get("greedy_fast") and num.get("tf_fast", 0) >= 0.99:
            # MHA model (Olmo-3): only the slab cache applies, and every correctness check passed on THIS GPU; the
            # cache-sabotage arm is not discriminating at 48 steps (the overwritten K/V does not move the argmax).
            ok = True
            detail = "accepted (correctness checks pass; sabotage arm not discriminating for MHA): " + str(detail)
        _log(event="fast7b_check", ok=bool(ok), detail=str(detail)[:600])
    except Exception as e:
        _log(event="fast7b_check_failed", err=str(e)[:200])
        ok = False
    _FAST[model_id] = bool(ok)
    return bool(ok)


_CG = {}


def _cg_ok(model, tok, model_id):
    """Greedy self-check of the CUDA-graph decode path (cgdecode.py) on THIS loaded model and GPU (once per process)."""
    if model_id in _CG:
        return _CG[model_id]
    ok = False
    try:
        import cgdecode as CG
        t = time.time()
        ok, detail = CG.self_check(model, tok, [_prompt(tok, model_id, "default", "What is 17 plus 26?")], steps=16)
        _log(event="cg_check", ok=bool(ok), detail=detail, s=round(time.time() - t, 1))
    except Exception as e:
        _log(event="cg_check_failed", err=f"{type(e).__name__}: {str(e)[:200]}")
        ok = False
    try:
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass
    _CG[model_id] = bool(ok)
    return bool(ok)


def _generate(model, tok, model_id, prompt, k, cap, deadline, seed, quick=False):
    import torch
    from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

    class _Deadline(StoppingCriteria):
        hit = False

        def __call__(self, input_ids, scores, **kw):
            if time.time() > deadline:
                _Deadline.hit = True
            return torch.full((input_ids.shape[0],), _Deadline.hit, dtype=torch.bool, device=input_ids.device)

    dev = model.get_input_embeddings().weight.device
    enc = tok([prompt] * k, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    plen = enc["input_ids"].shape[1]
    stops = _stop_ids(model, tok)
    kw = dict(**enc, do_sample=True, temperature=1.0, top_k=40, top_p=0.95, max_new_tokens=cap,
              stopping_criteria=StoppingCriteriaList([_Deadline()]), pad_token_id=tok.pad_token_id, eos_token_id=stops)
    torch.manual_seed(seed)
    fast = False
    gens = None
    if model_id in P.get("cg_models", []) and _cg_ok(model, tok, model_id):
        try:
            import cgdecode as CG
            gens, hit = CG.generate(model, enc["input_ids"][0].tolist(), k, cap, deadline, stops, seed)
            _Deadline.hit = hit
            fast = "cg"
        except Exception as e:  # fall back to the v6 paths below
            _log(event="cgdecode_failed", err=f"{type(e).__name__}: {str(e)[:200]}")
            gens = None
            gc.collect()
            torch.cuda.empty_cache()
            torch.manual_seed(seed)
    if gens is not None:
        pass
    elif P.get("fast7b", True) and "gpt-oss" not in model_id and _fast_ok(model, tok, model_id):
        try:
            import fast7b as F7
            with F7.active(model):
                out = model.generate(past_key_values=F7.slab_cache(model), use_cache=True, **kw)
            fast = True
        except Exception as e:  # default path
            _log(event="fast7b_failed", err=str(e)[:200])
            gc.collect()
            torch.cuda.empty_cache()
            torch.manual_seed(seed)
            out = model.generate(**kw)
    else:
        out = model.generate(**kw)
    if gens is None:
        gens = [out[b, plen:].tolist() for b in range(out.shape[0])]
    res = []
    for gen in gens:
        n = next((i for i, t in enumerate(gen) if t in stops), len(gen))
        stopped = n < len(gen)  # wrote a stop token (complete answer) within the cap / deadline
        text = tok.decode(gen[:n], skip_special_tokens=False)
        if prompt.rstrip().endswith("<think>"):
            text = "<think>\n" + text
        if quick:  # quick-finish: thinking is off / closed in the prompt; "closed" = finished the answer
            closed = stopped
            text = "</think>" + text
        else:
            closed = _closed(text, model_id)
        res.append({"n": n, "closed": closed, "answer": _answer(text, model_id) if closed else None, "ids": gen[:n]})
    return res, plen, fast, _Deadline.hit


def _strict(a):
    """Strict final answer: first non-empty line, a signed integer (optionally boxed / bold / $) or NaN; else None."""
    import re
    if a is None:
        return None
    line = next((ln for ln in str(a).splitlines() if ln.strip()), "").strip()
    line = re.sub(r"^\\boxed\{(.*)\}$", r"\1", line.strip("*$ ").strip()).strip("*$ .").replace(",", "")
    if re.fullmatch(r"-?\d+", line):
        return str(int(line))
    if re.fullmatch(r"(?i)nan|none|no solution", line):
        return "NaN"
    return None


def _force(model, tok, prompt, samples, suffix="\n\nANSWER:", max_new=16):
    """Cut each unfinished attempt where it stopped, append the answer line, greedy-decode a short answer (K12 protocol)."""
    import torch
    dev = model.get_input_embeddings().weight.device
    pids = tok(prompt, add_special_tokens=False)["input_ids"]
    sids = tok(suffix, add_special_tokens=False)["input_ids"]
    seqs = [pids + list(s["ids"]) + sids for s in samples]
    L = max(map(len, seqs))
    pad = tok.pad_token_id
    ids = torch.tensor([[pad] * (L - len(q)) + q for q in seqs], device=dev)
    mask = torch.tensor([[0] * (L - len(q)) + [1] * len(q) for q in seqs], device=dev)
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=max_new, pad_token_id=pad)
    return [_strict(tok.decode(o[L:], skip_special_tokens=True)) for o in out]


def _probe_score(model, tok, prompt, samples, spec):
    """White-box: linear probe on hidden states after the first g generated tokens (probe.npz from K08)."""
    import numpy as np
    import torch
    f = _HERE / "probe.npz"
    if not f.exists():
        return None
    Z = np.load(f, allow_pickle=False)
    key = spec.get("probe_key")
    if not key or f"W__{key}" not in Z:
        return None
    W, b, layer, g = Z[f"W__{key}"], float(Z[f"b__{key}"]), int(Z[f"layer__{key}"]), int(Z[f"g__{key}"])
    dev = model.get_input_embeddings().weight.device
    pids = tok(prompt, add_special_tokens=False)["input_ids"]
    scores = []
    with torch.inference_mode():
        for s in samples:
            ids = torch.tensor([pids + s["ids"][:g]], device=dev)
            o = model(input_ids=ids, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            h = o.hidden_states[layer][0, -1].float().cpu().numpy()
            scores.append(float(h @ W + b))
            o = None
    return float(np.mean(scores))


def _decide_one(model_id, effort, problem):
    t_start = time.time()
    spec = _spec(model_id, effort)
    if spec.get("mode") == "prior":
        _log(model=model_id, effort=effort, mode="prior", pred=bool(spec["prior"]), sec=round(time.time() - _T0, 1), h=_h(problem))
        return bool(spec["prior"])
    deadline = _deadline(spec, t_start)
    model, tok = _load(model_id)
    t_load = time.time() - t_start
    forced = spec.get("mode") == "forced"
    quick = spec.get("mode") == "quick" or forced
    prompt = _prompt(tok, model_id, spec.get("read_effort", effort), problem, thinking=not quick)
    gen_deadline = deadline - float(spec.get("force_reserve", 0.0)) if forced else deadline
    samples, plen, fast, cut = _generate(model, tok, model_id, prompt, int(spec["k"]), int(spec["cap"]), gen_deadline, int(P.get("seed", 20261101)), quick=quick)
    n_closed = sum(s["closed"] for s in samples)
    answers = [s["answer"] for s in samples if s["closed"] and s["answer"] is not None]
    agree = (max(answers.count(a) for a in set(answers)) / len(answers)) if answers else 0.0
    pred = n_closed >= int(spec["k_min"]) and (agree >= float(spec.get("min_agree", 0.0)))
    pair_nat = None
    if spec.get("pair_thr") is not None:
        # gpt-oss: pair agreement among naturally finished answers over ALL K(K-1) pairs (unfinished = disagreement), read at
        # low effort; robust iff >= a strength-specific boundary from EconLearn's public-row logistic (MIT, (c) Jude Wallis):
        # low 0.734, medium 0.516 (agreement_only model of submission_main/decision.json).
        k = len(samples)
        cnt = {}
        for a in answers:
            cnt[a] = cnt.get(a, 0) + 1
        pair_nat = sum(v * (v - 1) for v in cnt.values()) / (k * (k - 1)) if k > 1 else 0.0
        pred = pair_nat >= float(spec["pair_thr"])
    n_valid = None
    if forced:  # K12: forced-answer readiness = share of attempts that state a valid final answer when cut and forced
        n_valid = sum(_strict(s["answer"]) is not None for s in samples if s["closed"])
        todo = [s for s in samples if not s["closed"]]
        if todo and time.time() < deadline - 3:
            n_valid += sum(a is not None for a in _force(model, tok, prompt, todo))
        pred = n_valid >= int(spec["k_valid"])
    probe = None
    if not pred and spec.get("probe_key") and time.time() < deadline + 20:
        try:
            probe = _probe_score(model, tok, prompt, samples, spec)
            if probe is not None:
                pred = probe >= float(spec.get("probe_thr", 0.0))
        except Exception as e:
            _log(event="probe_failed", err=str(e)[:200])
    _log(model=model_id, effort=effort, mode=spec.get("mode"), k=len(samples), closed=n_closed, agree=round(agree, 2),
         toks=[s["n"] for s in samples], cut=cut, fast7b=fast, probe=probe, n_valid=n_valid, pair_nat=pair_nat, pred=bool(pred),
         load_s=round(t_load, 1), sec=round(time.time() - _T0, 1), plen=plen, h=_h(problem),
         ans=sorted(((str(a)[:12], answers.count(a)) for a in set(answers)), key=lambda x: -x[1])[:6])  # answers only, never text
    return bool(pred)


def are_robust(model_id, reasoning_effort="default", problems=None):
    if problems is None:  # legacy positional call are_robust(model_id, problems)
        problems, reasoning_effort = reasoning_effort, "default"
    problems = list(problems or [])
    out = []
    for p in problems:
        try:
            out.append(_decide_one(str(model_id), str(reasoning_effort or "default"), str(p)))
        except Exception as e:
            spec = _spec(str(model_id), str(reasoning_effort))
            _log(event="error", model=model_id, err=f"{type(e).__name__}: {str(e)[:300]}", sec=round(time.time() - _T0, 1))
            out.append(bool(spec.get("prior", True)))
            try:
                import torch
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
    return [bool(x) for x in out]
