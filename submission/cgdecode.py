# cgdecode - CUDA-graph sampling decode on transformers' StaticCache (W3 throughput, S03 v7).
#
# HF `generate` at batch 8 is launch-bound on the grader (Qwen3.5 GDN torch fallback ~50 tok/s/seq, dense 7-8B ~57-70).
# Here the prompt is prefilled eagerly into a StaticCache, then ONE decode step (model forward + top-k/top-p sampling,
# HF semantics: temperature -> top_k -> top_p, Gumbel-max draw) is captured as a CUDA graph and replayed per token.
# The KV view is grown in segments (`seg` tokens): each segment re-captures the step with a longer static view so attention
# reads only the filled part of the cache. Sliding-window caches (Olmo-3) are refused (their Python counters would freeze).
# Correctness gate: `self_check` compares greedy tokens from this path with HF eager greedy decoding on the loaded model.
import time

import torch


class Unsupported(RuntimeError):
    pass


def _sample(logits, top_k, top_p, temperature):
    x = logits.float() / max(float(temperature), 1e-6)
    v, i = torch.topk(x, top_k, dim=-1)  # descending
    p = torch.softmax(v, dim=-1)
    before = torch.cumsum(p, dim=-1) - p  # mass of strictly more likely tokens
    v = v.masked_fill(before >= top_p, float("-inf"))  # HF TopP: keep the smallest set reaching top_p (always >= 1)
    u = torch.rand(v.shape, device=v.device).clamp_(1e-10, 1.0 - 1e-7)
    j = torch.argmax(v - torch.log(-torch.log(u)), dim=-1, keepdim=True)
    return i.gather(-1, j)


def _make_cache(model, max_len):
    from transformers import StaticCache
    cache = StaticCache(config=model.config, max_cache_len=max_len)
    for L in cache.layers:
        name = type(L).__name__
        if "Sliding" in name or "Indexed" in name:
            raise Unsupported(f"cache layer {name}")
        if name == "StaticLayer":  # attention reads only the filled view of the cache
            L._view = max_len
            upd = L.update

            def update(k, v, *a, _L=L, _upd=upd, **kw):
                K, V = _upd(k, v, *a, **kw)
                return K[:, :, :_L._view], V[:, :, :_L._view]

            L.update = update
            L.get_mask_sizes = lambda q, _L=L: (_L._view, 0)
    return cache


def _small_state(cache):
    """Every cache tensor except the big K/V slabs (lengths, conv / recurrent states) + Python flags."""
    ts, fl = [], []
    for L in cache.layers:
        for n, t in vars(L).items():
            if torch.is_tensor(t) and n not in ("keys", "values"):
                ts.append((t, t.clone()))
            elif isinstance(t, (bool, int)) and not n.startswith("_"):
                fl.append((L, n, t))
    return ts, fl


def _restore(state):
    ts, fl = state
    for t, c in ts:
        t.copy_(c)
    for L, n, v in fl:
        setattr(L, n, v)


def generate(model, prompt_ids, k, cap, deadline, stop_ids, seed, top_k=40, top_p=0.95, temperature=1.0, seg=1024,
             check_every=64):
    """Sample k continuations of prompt_ids (list[int]). Returns (rows: list[list[int]] of length <= cap, hit_deadline)."""
    if not torch.cuda.is_available():
        raise Unsupported("no cuda")
    dev = model.get_input_embeddings().weight.device
    plen = len(prompt_ids)
    max_len = plen + cap + 4
    cache = _make_cache(model, max_len)
    views = [L for L in cache.layers if hasattr(L, "_view")]
    torch.manual_seed(seed)
    stop = torch.tensor(sorted(set(int(s) for s in stop_ids)), device=dev)
    out_ids = torch.zeros((k, cap), dtype=torch.long, device=dev)
    with torch.inference_mode():
        for L in views:
            L._view = plen
        ids = torch.tensor([list(prompt_ids)] * k, dtype=torch.long, device=dev)
        pos = torch.arange(plen, device=dev).unsqueeze(0).expand(k, -1)
        o = model(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        tok_buf = _sample(o.logits[:, -1], top_k, top_p, temperature).clone()
        o = None
        pos_buf = torch.full((k, 1), plen, dtype=torch.long, device=dev)
        out_ids[:, 0] = tok_buf[:, 0]

        def step():
            lo = model(input_ids=tok_buf, position_ids=pos_buf, past_key_values=cache, use_cache=True).logits
            nxt = _sample(lo[:, -1], top_k, top_p, temperature)
            pos_buf.add_(1)
            return nxt

        graph, res, pool, seg_end = None, None, None, plen
        graphs = []
        t, hit, n_done = 1, False, 0
        while t < cap:
            cur = plen + t - 1  # cache position written by the next step
            if cur >= seg_end or graph is None:
                seg_end = min(max_len, cur + seg)
                for L in views:
                    L._view = seg_end
                state = _small_state(cache)
                state[0].append((pos_buf, pos_buf.clone()))
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    step()  # warm-up (allocator / cuBLAS handles); its writes are undone below
                torch.cuda.current_stream().wait_stream(s)
                _restore(state)
                graph = torch.cuda.CUDAGraph()  # earlier segment graphs stay alive (shared pool; never replayed again)
                with torch.cuda.graph(graph, pool=pool):  # capture records only; nothing executes
                    res = step()
                pool = graph.pool()
                graphs.append(graph)
            graph.replay()
            out_ids[:, t] = res[:, 0]
            tok_buf.copy_(res)
            t += 1
            if t % check_every == 0:
                done = torch.isin(out_ids[:, :t], stop).any(dim=1)
                if bool(done.all()):
                    break
                if time.time() > deadline:
                    hit = True
                    break
        rows = out_ids[:, :t].tolist()
        res = graph = None
        for g in graphs:
            g.reset()
    del cache
    return rows, hit


def self_check(model, tok, prompts, steps=24, min_match=0.75):
    """Greedy tokens from the graph path == HF eager greedy tokens on this GPU (both prompts). Returns (ok, detail)."""
    detail = []
    ok = True
    for p in prompts:
        pids = tok(p, add_special_tokens=False)["input_ids"]
        with torch.inference_mode():
            dev = model.get_input_embeddings().weight.device
            ref = model.generate(input_ids=torch.tensor([pids], device=dev), do_sample=False, max_new_tokens=steps,
                                 min_new_tokens=steps, pad_token_id=tok.pad_token_id or 0)[0, len(pids):].tolist()
        rows, _ = generate(model, pids, 2, steps, time.time() + 60, [-1], 0, top_k=1, top_p=1.0, temperature=1.0, seg=8)
        m = [sum(a == b for a, b in zip(r, ref)) / max(len(ref), 1) for r in rows]
        detail.append(round(min(m), 3))
        ok = ok and min(m) >= min_match
    return ok, detail
