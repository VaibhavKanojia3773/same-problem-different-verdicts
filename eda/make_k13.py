"""Derive kaggle/K13_shift_quick.py from kaggle/K10_quick_finish.py: v6 quick-mode readings on HARDER unseen problems (shift check, W4).
Adds (1) a problem set "hard:N" = N unseen MathArena problems + the unlabelled AIMO-2025 reference problems, and (2) an inline forced-answer
step (K12 protocol: cut unfinished attempts, append "\\n\\nANSWER:", greedy 16 tokens) so DeepSeek readiness comes out of the same run.
    python eda/make_k13.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s = (ROOT / "kaggle" / "K10_quick_finish.py").read_text(encoding="utf-8")


def rep(old, new):
    global s
    assert old in s, f"pattern not found: {old[:60]!r}"
    s = s.replace(old, new)


rep("# K10 · Quick-finish readings: THINKING OFF",
    "# K13 · Shift check (W4): v6 quick-mode readings + inline forced answers on harder unseen problems.\n"
    "# (derived from K10 by eda/make_k13.py)\n# K10 · Quick-finish readings: THINKING OFF")
rep('WORK / "K10_out" / SHORT', 'WORK / "K13_out" / SHORT')
rep('K = int(os.environ.get("AIMO_K", "8"))', 'K = int(os.environ.get("AIMO_K", "16"))')
rep('os.environ.get("AIMO_SET", "train")', 'os.environ.get("AIMO_SET", "hard:80")')
rep('''    if PSET.startswith("matharena"):''',
    '''    if PSET.startswith("hard"):  # unseen MathArena problems + unlabelled AIMO-2025 reference problems (test-like)
        n = int(PSET.split(":")[1]) if ":" in PSET else 80
        pool = problems[problems.sources.str.contains("matharena") & ~problems.uid.isin(labels.uid)
                        & ~problems.template_key.isin(set(labels.template_key))]
        aimo = problems[problems.sources.str.contains("aimo2025") & ~problems.uid.isin(labels.uid)]
        sel = pd.concat([aimo, pool.sample(frac=1.0, random_state=7).head(n)]).drop_duplicates("uid").copy()
    elif PSET.startswith("matharena"):''')
rep('''        pd.DataFrame(recs).to_parquet(sp_file, index=False)
        el = time.time() - tg''',
    '''        # K12 protocol inline: unfinished attempts are cut, "\\n\\nANSWER:" appended, greedy 16 tokens (strict parse offline)
        sfx = tok("\\n\\nANSWER:", add_special_tokens=False)["input_ids"]
        new = [r for r in recs if r["uid"] in batch and not r["closed"] and "forced_raw" not in r]
        if new:
            fo = llm.generate([{"prompt_token_ids": prompts[r["uid"]] + list(r["token_ids"]) + sfx} for r in new],
                              SamplingParams(n=1, temperature=0.0, max_tokens=16), use_tqdm=False)
            for r, o in zip(new, fo):
                r["forced_raw"] = tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True)
        pd.DataFrame(recs).to_parquet(sp_file, index=False)
        el = time.time() - tg''')
(ROOT / "kaggle" / "K13_shift_quick.py").write_text(s, encoding="utf-8")
print("written")
