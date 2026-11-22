"""Derive kaggle/K10_quick_finish.py from kaggle/K07_own_generation.py (thinking OFF, short attempts)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s = (ROOT / "kaggle" / "K07_own_generation.py").read_text(encoding="utf-8")


def rep(old, new):
    global s
    assert old in s, f"pattern not found: {old[:60]!r}"
    s = s.replace(old, new)


rep("# K07 · Own-model generation readings (the label's own mechanism)",
    "# K10 · Quick-finish readings: THINKING OFF (Qwen enable_thinking=False; R1-style models get an empty think block\n"
    "#       prefill), K short attempts: does the model write a complete answer within the cap, and do answers agree?\n"
    "#       (derived from K07 by eda/make_k10.py; idea credited to EconLearn's 'quick finish')")
rep('            kw["enable_thinking"] = True\n', '            kw["enable_thinking"] = False\n')
rep('''        try:
            return tok.apply_chat_template(msgs, **kw)
        except Exception:
            return tok.apply_chat_template([{"role": "user", "content": sysp + "\\n\\n" + text.strip()}], **kw)''',
    '''        try:
            p = tok.apply_chat_template(msgs, **kw)
        except Exception:
            p = tok.apply_chat_template([{"role": "user", "content": sysp + "\\n\\n" + text.strip()}], **kw)
        if "Qwen3.5" not in MODEL and "</think>" not in p[-40:]:  # R1-style: prefill an empty reasoning block
            p = p + ("\\n</think>\\n\\n" if p.rstrip("\\n").endswith("<think>") else "<think>\\n\\n</think>\\n\\n")
        return p''')
rep('    prefix_open = {u: prompt_of(t).rstrip().endswith("<think>") for u, t in zip(sel.uid, sel.text)}',
    '    prefix_open = {u: False for u in sel.uid}  # thinking is closed in the prompt itself')
rep('                ans, closed = extract_answer(text)',
    '                closed = c.finish_reason == "stop"  # wrote a complete answer within the cap\n'
    '                ans = extract_answer("</think>" + text)[0] if closed else None')
rep('''                close_pos = None
                if closed:
                    close_pos = len(tok(text.split("</think>")[0], add_special_tokens=False)["input_ids"])''',
    '                close_pos = len(ids) if closed else None')
rep('WORK / "K07_out" / SHORT', 'WORK / "K10_out" / SHORT')
rep('K = int(os.environ.get("AIMO_K", "4"))', 'K = int(os.environ.get("AIMO_K", "8"))')
rep('CAP = int(os.environ.get("AIMO_CAP", "16384"))', 'CAP = int(os.environ.get("AIMO_CAP", "2048"))')
rep('os.environ.get("AIMO_SET", "__PSET__")', 'os.environ.get("AIMO_SET", "train")')
(ROOT / "kaggle" / "K10_quick_finish.py").write_text(s, encoding="utf-8")
print("written")
