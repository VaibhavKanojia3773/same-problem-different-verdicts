"""Derive kaggle/K12_forced_answer.py (+ per-model push folders) from the K11 script: forced-answer readings on saved traces."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "kaggle" / "push_k11" / "dsr1-8b" / "k11_dsr1-8b.py").read_text(encoding="utf-8")
head = src[src.index("import glob"):src.index("# ------------------------------------------------------------------ worker")]
orch = src[src.index("# ------------------------------------------------------------------ orchestrator"):]


def rep(s, old, new):
    assert old in s, old[:60]
    return s.replace(old, new)


head = rep(head, 'K = int(os.environ.get("AIMO_K", "8"))\nCAP = int(os.environ.get("AIMO_CAP", "4096"))\n', '')
head = rep(head, 'DEADLINE_H = float(os.environ.get("AIMO_DEADLINE_H", "3.0"))',
           'DEADLINE_H = float(os.environ.get("AIMO_DEADLINE_H", "3.0"))\n'
           'Q_CUTS = [256, 512, 1024, 1536, 2048, 3072, 4096]  # quick-finish traces (K10/K11)\n'
           'T_CUTS = [1024, 2048, 3072, 4096, 6144, 8192]  # thinking traces (K07)')
head = rep(head, 'CHUNK = int(os.environ.get("AIMO_CHUNK", "6"))  # problems per vLLM call\n', '')
head = rep(head, 'EXTRA = os.environ.get("AIMO_EXTRA", "aimo2025")  # also run AIMO-2025 reference problems\n', '')
head = rep(head, 'OUT = WORK / "K10_out" / SHORT', 'OUT = WORK / "K12_out" / SHORT')
orch = rep(orch, 'log(f"K07 orchestrator: model={MODEL} K={K} cap={CAP}")', 'log(f"K12 orchestrator: model={MODEL}")')

WORKER = (ROOT / "eda" / "k12_worker.py.txt").read_text(encoding="utf-8")
HEADER = """# =============================================================================
# K12 · Forced-answer readings on saved traces: cut each saved sample (K07 thinking traces, K10/K11 quick-finish
#       traces) at c tokens, append the answer line ('ANSWER:'; thinking traces get '</think>' first), greedy-decode
#       the answer. Agreement of forced answers across samples at cut c = convergence without waiting for closure.
#                                   (Kaggle: GPU T4 x2, Internet ON, kit v4 + K07/K11 kernel outputs)
# =============================================================================
"""
txt = HEADER + head + WORKER + orch
(ROOT / "kaggle" / "K12_forced_answer.py").write_text(txt, encoding="utf-8")
for m, short, srcs in [("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "dsr1-8b", ["aimo-k07-dsr1-8b", "aimo-k11-dsr1-8b"]),
                       ("allenai/Olmo-3-7B-Think", "olmo3-7b", ["aimo-k07-olmo3-7b"]),
                       ("Qwen/Qwen3.5-4B", "qwen35-4b", ["aimo-k07-qwen35-4b", "aimo-k11-qwen35-4b"]),
                       ("Skywork/Skywork-OR1-Math-7B", "skywork-7b", ["aimo-k07-skywork-7b"])]:
    d = ROOT / "kaggle" / "push_k12" / short
    d.mkdir(parents=True, exist_ok=True)
    t = rep(txt, 'MODEL = os.environ.get("AIMO_MODEL", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")',
            f'MODEL = os.environ.get("AIMO_MODEL", "{m}")')
    (d / f"k12_{short}.py").write_text(t, encoding="utf-8")
    meta = {"id": f"<kaggle-user>/aimo-k12-{short}", "title": f"aimo-k12-{short}", "code_file": f"k12_{short}.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": ["<kaggle-user>/aimo-interp-kit"], "competition_sources": [],
            "kernel_sources": [f"<kaggle-user>/{s}" for s in srcs], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta))
print("written")
