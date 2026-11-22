"""Common utilities shared by the numbered Kaggle scripts (K01, K02, ...).

Design rules
- Every script runs top-to-bottom in a single Kaggle notebook cell (no __file__ needed).
- Heavy imports (torch/transformers) happen only after `install_runtime()`.
- All outputs go to /kaggle/working/<SCRIPT_ID>_out/ so a later script can attach them as input.
"""
from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# reduce fragmentation OOMs on 15 GB T4s (must be set before torch initialises CUDA)
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Pinned to the Codabench evaluation image (Dockerfile.competition).
RUNTIME_PINS = [
    "transformers==5.13.0",
    "accelerate==1.13.0",
    "huggingface-hub==1.22.0",
    "tokenizers==0.22.2",
    "safetensors==0.8.0",
]

SMALL_MODELS = [
    "Qwen/Qwen3.5-4B",
    "Skywork/Skywork-OR1-Math-7B",
    "allenai/Olmo-3-7B-Think",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
]
ALL_MODELS = SMALL_MODELS + ["openai/gpt-oss-120b"]

MODEL_SHORT = {
    "Qwen/Qwen3.5-4B": "qwen35_4b",
    "Skywork/Skywork-OR1-Math-7B": "skywork_7b",
    "allenai/Olmo-3-7B-Think": "olmo3_7b_think",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "dsr1_qwen3_8b",
    "openai/gpt-oss-120b": "gptoss_120b",
}

# chat-template kwargs per model (Qwen3.5 labels were produced in thinking mode)
CHAT_KWARGS = {
    "Qwen/Qwen3.5-4B": {"enable_thinking": True},
}

_T0 = time.time()
_LOG_FH = None


def short_name(hf_id: str) -> str:
    return MODEL_SHORT.get(hf_id) or re.sub(r"[^A-Za-z0-9]+", "_", hf_id.split("/")[-1]).strip("_").lower()


def out_root() -> Path:
    """/kaggle/working on Kaggle; override with AIMO_OUT_ROOT for local smoke tests."""
    return Path(os.environ.get("AIMO_OUT_ROOT", "/kaggle/working"))


def cache_root() -> Path:
    return Path(os.environ.get("AIMO_CACHE", "/tmp/hf_models"))


# ----------------------------------------------------------------------------
# logging / environment
# ----------------------------------------------------------------------------
def init_log(out_dir: Path, name: str) -> None:
    global _LOG_FH
    out_dir.mkdir(parents=True, exist_ok=True)
    _LOG_FH = open(out_dir / f"{name}_log.txt", "a", encoding="utf-8")


def log(*args: Any) -> None:
    msg = f"[{time.time() - _T0:8.1f}s] " + " ".join(str(a) for a in args)
    print(msg, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(msg + "\n")
        _LOG_FH.flush()


def find_kit_dir() -> Path:
    """Locate the uploaded kit (folder containing KIT_MARKER.txt)."""
    env = os.environ.get("AIMO_KIT_DIR")
    if env and (Path(env) / "KIT_MARKER.txt").exists():
        return Path(env)
    for base in [Path("/kaggle/input"), Path.cwd(), Path.cwd().parent]:
        if not base.exists():
            continue
        for marker in base.rglob("KIT_MARKER.txt"):
            return marker.parent
    raise FileNotFoundError("KIT_MARKER.txt not found - attach the aimo-interp-kit dataset")


def find_input_dir(marker_name: str) -> Path | None:
    """Find an attached previous-run output folder that contains `marker_name`."""
    for base in [Path("/kaggle/input"), Path("/kaggle/working"), Path.cwd()]:
        if base.exists():
            for m in base.rglob(marker_name):
                return m.parent
    return None


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:  # pragma: no cover
        return f"<error {e}>"


def system_report() -> dict:
    rep = {
        "python": sys.version.split()[0],
        "nvidia_smi": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
        "cpu_count": os.cpu_count(),
        "mem_total": sh("grep MemTotal /proc/meminfo"),
        "disk": {},
    }
    for p in ["/kaggle/working", "/tmp", "/"]:
        if os.path.exists(p):
            u = shutil.disk_usage(p)
            rep["disk"][p] = f"free {u.free / 2**30:.1f} GiB / total {u.total / 2**30:.1f} GiB"
    return rep


def install_runtime(pins: list[str] | None = None) -> dict:
    """pip-install the eval-image versions while keeping Kaggle's torch untouched."""
    pins = pins or RUNTIME_PINS
    info: dict[str, Any] = {"pins": pins}
    try:
        import importlib.metadata as md
        torch_v = md.version("torch")
    except Exception:
        torch_v = None
    info["torch_preinstalled"] = torch_v
    cons = Path("/tmp/aimo_constraints.txt")
    cons.write_text(f"torch=={torch_v}\n" if torch_v else "", encoding="utf-8")
    cmd = [sys.executable, "-m", "pip", "install", "-q", "-c", str(cons)] + pins
    r = subprocess.run(cmd, capture_output=True, text=True)
    info["pip_returncode"] = r.returncode
    info["pip_stderr_tail"] = r.stderr[-1500:]
    if r.returncode != 0:
        # fall back: newest transformers 5.x compatible with the installed torch
        cmd2 = [sys.executable, "-m", "pip", "install", "-q", "-c", str(cons), "transformers>=5.0", "accelerate", "huggingface-hub"]
        r2 = subprocess.run(cmd2, capture_output=True, text=True)
        info["fallback_returncode"] = r2.returncode
        info["fallback_stderr_tail"] = r2.stderr[-1500:]
    return info


def lib_versions() -> dict:
    out = {}
    for m in ["torch", "transformers", "accelerate", "huggingface_hub", "tokenizers", "safetensors", "numpy", "pandas", "sklearn"]:
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "?")
        except Exception as e:
            out[m] = f"MISSING ({type(e).__name__})"
    try:
        import torch
        out["cuda"] = torch.version.cuda
        out["n_gpu"] = torch.cuda.device_count()
        out["bf16_supported"] = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    except Exception:
        pass
    return out


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_kit_tables(kit: Path) -> dict:
    import pandas as pd
    d = {}
    for f in sorted((kit / "data").glob("*.parquet")):
        d[f.stem] = pd.read_parquet(f)
    return d


def solve_system_prompt(kit: Path) -> str:
    return (kit / "prompts" / "solve.txt").read_text(encoding="utf-8").strip()


# ----------------------------------------------------------------------------
# models
# ----------------------------------------------------------------------------
def download_model(hf_id: str, cache_root: Path) -> Path:
    from huggingface_hub import snapshot_download
    local = cache_root / short_name(hf_id)
    t = time.time()
    path = snapshot_download(
        repo_id=hf_id,
        local_dir=str(local),
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py", "tokenizer*", "*.tiktoken"],
    )
    log(f"downloaded {hf_id} in {time.time() - t:.0f}s ->", path, f"({dir_size_gb(Path(path)):.1f} GB)")
    return Path(path)


def dir_size_gb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**30


def load_tokenizer(path: Path, hf_id: str):
    """AutoTokenizer with a round-trip sanity check (DeepSeek-R1-Qwen3 needs PreTrainedTokenizerFast on tf 5.13)."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    probe = "Find the remainder when 2024 is divided by 7. Let $x^2+1=0$."
    tok = AutoTokenizer.from_pretrained(str(path))
    ok = tok.decode(tok(probe, add_special_tokens=False)["input_ids"]) == probe
    if not ok:
        log(f"[tokenizer] AutoTokenizer round-trip failed for {hf_id}; using PreTrainedTokenizerFast")
        tok = PreTrainedTokenizerFast.from_pretrained(str(path))
        ok = tok.decode(tok(probe, add_special_tokens=False)["input_ids"]) == probe
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok._aimo_roundtrip_ok = ok  # type: ignore[attr-defined]
    return tok


def load_model(path: Path, dtype_name: str = "float16", max_memory_gib: int = 14, cpu_offload_gib: int = 0):
    import torch
    from transformers import AutoModelForCausalLM
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_name]
    n = torch.cuda.device_count()
    if n == 0:  # local CPU smoke test
        kw = dict(dtype=torch.float32, low_cpu_mem_usage=True)
    else:
        max_memory = {i: f"{max_memory_gib}GiB" for i in range(n)}
        if cpu_offload_gib:
            max_memory["cpu"] = f"{cpu_offload_gib}GiB"
        kw = dict(dtype=dtype, device_map="auto", max_memory=max_memory, low_cpu_mem_usage=True)
    cleanup()  # make sure nothing from a previous model is still on the GPU
    t = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(str(path), **kw)
    except torch.cuda.OutOfMemoryError:
        cleanup()
        raise
    except (ValueError, KeyError) as e:  # only VLM-style checkpoints (Qwen3.5) need the image-text class
        log(f"AutoModelForCausalLM failed ({type(e).__name__}: {str(e)[:200]}); trying AutoModelForImageTextToText")
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(str(path), **kw)
    model.eval()
    log(f"loaded model {path.name} dtype={dtype_name} in {time.time() - t:.0f}s; device_map:",
        sorted(set(str(v) for v in getattr(model, "hf_device_map", {"": "?"}).values())), "|", gpu_mem())
    return model


def cleanup() -> None:
    """Free GPU memory. The CALLER must drop its own references first, e.g.
    `model = out = hs = None; C.cleanup()` - a gc inside a helper cannot free an object the caller still holds
    (this was the K01/K02 v1 OOM bug: models leaked across iterations and across notebook cells)."""
    import torch
    gc.collect()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)


def free_model(model=None) -> None:  # backwards-compatible alias; prefer `model = None; cleanup()`
    del model
    cleanup()


def gpu_mem() -> str:
    import torch
    if not torch.cuda.is_available():
        return "no-cuda"
    return " | ".join(f"gpu{i}: {torch.cuda.memory_allocated(i) / 2**30:.1f}/{torch.cuda.get_device_properties(i).total_memory / 2**30:.1f} GiB"
                      for i in range(torch.cuda.device_count()))


def input_device(model):
    return model.get_input_embeddings().weight.device


def build_prompt(tok, hf_id: str, problem: str, view: str, system_prompt: str) -> str:
    """view: 'sys_solve' (organiser solve prompt as system msg) | 'user_only'."""
    problem = problem.strip()
    kwargs = dict(tokenize=False, add_generation_prompt=True, **CHAT_KWARGS.get(hf_id, {}))
    if view == "user_only":
        msgs = [{"role": "user", "content": problem}]
    elif view == "sys_solve":
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": problem}]
    else:
        raise ValueError(view)
    try:
        return tok.apply_chat_template(msgs, **kwargs)
    except Exception:
        if view == "sys_solve":  # template without system role
            msgs = [{"role": "user", "content": system_prompt + "\n\n" + problem}]
            return tok.apply_chat_template(msgs, **kwargs)
        raise


def problem_token_span(tok, prompt: str, problem: str):
    """Return (input_ids list, start, end) token indices covering `problem` inside `prompt`."""
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    p = problem.strip()
    c0 = prompt.find(p)
    if c0 < 0:
        return ids, None, None
    c1 = c0 + len(p)
    toks = [i for i, (a, b) in enumerate(offs) if b > c0 and a < c1]
    if not toks:
        return ids, None, None
    return ids, toks[0], toks[-1] + 1


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _last_boxed(s: str) -> str | None:
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(s):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
        k += 1
    return None


def normalize_answer(a: str | None) -> str | None:
    if a is None:
        return None
    a = a.strip().strip("$").strip().rstrip(".").replace("\\,", "").replace(",", "").replace("\\!", "")
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a).strip()
    if re.search(r"\bnan\b|no solution|does not exist|undefined", a, re.I):
        return "NaN"
    fr = re.fullmatch(r"-?\\d?frac\{(-?\d+)\}\{(\d+)\}", a)
    if fr:
        return f"{fr.group(1)}/{fr.group(2)}"
    m = _NUM.fullmatch(a) or _NUM.search(a)
    if m:
        v = m.group(0)
        try:
            f = float(v)
            return str(int(f)) if f == int(f) else v
        except ValueError:
            return v
    return a[:40] if a else None


def extract_answer(text: str, finished: bool = True) -> str | None:
    """Final answer from a reasoning trace: text after </think>; 'ANSWER: x' (organiser solve prompt), else \\boxed{x},
    else the last number of the final segment. Truncated traces without a final segment -> None (= wrong)."""
    t = text.replace("Ġ", " ").replace("Ċ", "\n")
    if "</think>" in t:
        final = t.split("</think>")[-1]
    elif not finished:
        return None
    else:
        final = t[-2000:]
    m = re.findall(r"ANSWER\s*[:：]\s*\**\s*([^\n]+)", final)
    if m:
        return normalize_answer(m[-1])
    b = _last_boxed(final)
    if b is not None:
        return normalize_answer(b)
    nums = _NUM.findall(final[-300:])
    return normalize_answer(nums[-1]) if nums else None


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
