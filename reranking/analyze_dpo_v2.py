"""Score the v2 DPO CV like the reward model: human pairs only, task-bootstrap CIs, paired vs the RM.

Defaults assume the layout used on Unity. Stdlib only. Safe to run on a partial set of folds
(it prints PARTIAL and restricts everything to the pairs that exist).

    python3 analyze_dpo_v2.py
    python3 analyze_dpo_v2.py --runs ~/dpo_cv_v2 --folds F.json --rm cv_results_v2.json

Correct pair = margin > 0 (implicit reward of chosen above rejected). The RM per-pair score is the
mean over its 3 seeds of (margin > 0), so its mean matches the reported seed-averaged accuracy.
Bootstrap resamples whole tasks (pair_id prefix before '__') 10,000 times, seed 0.
"""
import argparse
import glob
import json
import math
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="~/dpo_cv_v2")
ap.add_argument("--folds", default="~/dpo_cv_v2_inputs/task_folds_v1v2.json")
ap.add_argument("--rm", default="~/dpo_cv_v2_inputs/cv_results_v2.json")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
runs, folds_path, rm_path = (os.path.expanduser(p) for p in (a.runs, a.folds, a.rm))

folds = json.load(open(folds_path))
pair_source, pair_fold = folds["pair_source"], folds["pair_fold"]
rm_margins = json.load(open(rm_path))["margins"]["lora"]  # list of seeds, each {pair_id: margin}

dpo = {}  # pair_id -> 0/1
fold_files = sorted(glob.glob(os.path.join(runs, "fold_*", "per_pair.jsonl")))
if not fold_files:
    raise SystemExit("no per_pair.jsonl found under " + runs)
done_folds = []
for f in fold_files:
    k = int(f.split("fold_")[-1].split("/")[0])
    rows = [json.loads(line) for line in open(f) if line.strip()]
    for r in rows:
        dpo[r["pair_id"]] = 1.0 if r["margin"] > 0 else 0.0
    acc = sum(1 for r in rows if r["margin"] > 0) / len(rows)
    sp = os.path.join(runs, f"fold_{k}", "summary.json")
    note = ""
    if os.path.exists(sp):
        s = json.load(open(sp)).get("per_pair_accuracy")
        note = "" if s is not None and abs(s - acc) < 1e-9 else f"  WARNING: summary.json says {s}"
    done_folds.append(k)
    print(f"fold {k}: n={len(rows)} DPO accuracy {acc:.3f}{note}")

missing = [i for i in pair_fold if i not in dpo]
if missing:
    print(f"PARTIAL: {len(dpo)} of {len(pair_fold)} pairs scored (folds done: {sorted(done_folds)})")

rm = {}
for pid in dpo:
    rm[pid] = sum(1.0 for seed in rm_margins if seed[pid] > 0) / len(rm_margins)


def task_of(pid):
    return pid.split("__")[0]


def boot(ids, key, rng):
    """ids: list of pair ids; key: fn(pid) -> value in [0,1]. Returns (mean, lo, hi) over tasks."""
    by_task = {}
    for pid in ids:
        t = by_task.setdefault(task_of(pid), [0.0, 0])
        t[0] += key(pid)
        t[1] += 1
    tasks = list(by_task.values())
    mean = sum(t[0] for t in tasks) / sum(t[1] for t in tasks)
    stats = []
    for _ in range(a.boot):
        sample = [tasks[rng.randrange(len(tasks))] for _ in tasks]
        stats.append(sum(t[0] for t in sample) / sum(t[1] for t in sample))
    stats.sort()
    return mean, stats[int(0.025 * a.boot)], stats[int(0.975 * a.boot) - 1]


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


rng = random.Random(0)
groups = {
    "human pairs only (main, like the RM headline)": [i for i in dpo if pair_source[i] == "human"],
    "v2 pairs only (secondary)": [i for i in dpo if pair_source[i] == "v2"],
    "all pairs pooled": list(dpo),
}
for name, ids in groups.items():
    if not ids:
        continue
    print(f"\n== {name}: n={len(ids)} pairs, {len({task_of(i) for i in ids})} tasks")
    m, lo, hi = boot(ids, lambda p: dpo[p], rng)
    wl, wh = wilson(m, len(ids))
    print(f"DPO  accuracy {m:.1%}  task-bootstrap 95% CI {lo:.1%} to {hi:.1%}  Wilson {wl:.1%} to {wh:.1%}")
    m, lo, hi = boot(ids, lambda p: rm[p], rng)
    print(f"RM   accuracy {m:.1%}  task-bootstrap 95% CI {lo:.1%} to {hi:.1%}  (LoRA RM, 3-seed mean, trained on v1+v2)")
    m, lo, hi = boot(ids, lambda p: rm[p] - dpo[p], rng)
    print(f"RM minus DPO (paired) {m*100:+.1f} points  95% CI {lo*100:+.1f} to {hi*100:+.1f}")
print("\nReport the human-only block as the main comparison. DPO has one seed; the RM averages three.")
