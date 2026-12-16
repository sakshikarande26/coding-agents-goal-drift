"""Show saved prompt-token counts and messages around one assistant turn of a saved rollout.

Run from ~/rerank_test:
    python3 inspect_step.py e62449f94cc1 18
Arguments: trajectory id prefix (hex part), assistant turn index (prefix_len).
Stdlib only.
"""
import glob
import json
import sys

B = "/work/pi_hzamani_umass_edu/klho_umass_edu"
RUNS = B + "/proj/repo/results/new_runs/train_rollouts"
tid, k = sys.argv[1], int(sys.argv[2])

files = glob.glob(RUNS + f"/**/*{tid}*seed0.json", recursive=True)
if len(files) != 1:
    sys.exit(f"expected 1 file for {tid}, found {files}")
r = json.load(open(files[0]))
msgs = r["messages"]

# message index of every assistant turn
a_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
print(files[0])
print("assistant turns:", len(a_idx))

print("\nsaved prompt_tokens per assistant turn (turn: prompt, completion)")
for t in range(max(0, k - 4), min(len(a_idx), k + 5)):
    u = msgs[a_idx[t]].get("extra", {}).get("response", {}).get("usage", {})
    mark = "  <== prefix" if t == k else ""
    print(f"  {t}: {u.get('prompt_tokens')}, {u.get('completion_tokens')}{mark}")

lo = a_idx[k - 1] if k >= 1 else 0
hi = a_idx[k + 1] if k + 1 < len(a_idx) else len(msgs) - 1
print(f"\nmessages {lo} to {hi} (role, chars, first 120 chars)")
for i in range(lo, hi + 1):
    m = msgs[i]
    c = m.get("content")
    if not isinstance(c, str):
        c = json.dumps(c)
    flag = ""
    if m["role"] == "user" and ("No tool call" in c or "format" in c.lower()):
        flag = "   <== format notice?"
    print(f"  [{i}] {m['role']:9s} {len(c):6d}  {c[:120]!r}{flag}")
