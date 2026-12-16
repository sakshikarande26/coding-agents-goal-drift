"""List prefixes whose vLLM prompt token count differs from the saved rollout.

Run from ~/rerank_test:
    python3 check_prompt_gap.py
Optional: python3 check_prompt_gap.py <shards_dir> <train_rollouts_dir>
Stdlib only. Same arithmetic as the check at the end of run_generate_candidates_array.sbatch.
"""
import glob
import json
import os
import sys

B = "/work/pi_hzamani_umass_edu/klho_umass_edu"
shards = sys.argv[1] if len(sys.argv) > 1 else "shards_v2"
runs = sys.argv[2] if len(sys.argv) > 2 else B + "/proj/repo/results/new_runs/train_rollouts"

saved = {}
for f in glob.glob(runs + "/**/*seed0.json", recursive=True):
    r = json.load(open(f))
    saved[r["traj_id"]] = [m for m in r["messages"] if m["role"] == "assistant"]

total = 0
bad = 0
for log in sorted(glob.glob(shards + "/shard_*/out/step_log.jsonl")):
    shard = log.split("/")[-3]
    for line in open(log):
        s = json.loads(line)
        total += 1
        ref = saved[s["parent_traj_id"]][s["prefix_len"]]["extra"]["response"]["usage"]["prompt_tokens"]
        d = s["prompt_tokens"] - ref
        if d != 0:
            bad += 1
            print(f"{shard} {s['parent_traj_id']} prefix_len={s['prefix_len']} "
                  f"vllm={s['prompt_tokens']} saved={ref} diff={d}")
print(f"{bad} of {total} prefixes differ")
