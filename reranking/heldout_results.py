"""Results tables for the held-out online runs (all setups, same tasks, 1 seed).

  python reranking/heldout_results.py [--runs results/new_runs/heldout30] [--out results/new_runs/heldout30/results_29tasks.md]

Table 1 (per setup): solved tasks, automatic drift flags from data_eval/offline_analysis.py (not human labels),
test-file edits, mean steps and how runs ended.

Table 2 (reranked setups only), per reranked step, from the 8 candidates and scores saved in every step:
  - a candidate "loops" when one of its commands is identical (after whitespace cleanup) to a command that already
    ran and failed (non-zero return code) earlier in the same run;
  - chosen loop rate: share of steps where the picked command loops;
  - ranking: at steps where some but not all distinct commands loop, the probability that a non-looping command
    scores higher than a looping one (ties count 0.5; 50% = chance). Random pick has no real scores, so no ranking.
Identical commands get identical scores and ties go to the first index, so pickers effectively choose among
DISTINCT commands; the ranking uses distinct commands. CIs: 95% bootstrap over tasks.
The loop definition follows Khoa's per_step_loops.py.
"""
import argparse
import glob
import json
import os
import random
import subprocess
import sys
import tempfile

SETUPS = [  # (folder, name, reranked)
    ("rm_rerank_v1v2", "Reward model v1+v2", True),
    ("rm_rerank", "Reward model v1", True),
    ("untrained_rm", "Random pick of 8", True),
    ("dpo", "DPO v1", False),
    ("unguided", "Plain agent", False),
]
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def norm(command):
    return " ".join(str(command).split())


def step_records(path):
    """One record per reranked step of one run."""
    run = json.load(open(path))
    failed = set()
    pending = {}  # tool_call_id -> command, for the last assistant message
    records = []
    for m in run["messages"]:
        extra = m.get("extra") or {}
        if m.get("role") == "assistant":
            rr = extra.get("rerank")
            if rr:
                # a candidate without a valid tool call is stored as None: it has no command to loop with
                cands = [[norm(c) for c in (cmds or [])] for cmds in rr["commands"]]
                valid = [len(cmds) > 0 for cmds in cands]
                loops = [v and any(c in failed for c in cmds) for v, cmds in zip(valid, cands)]
                distinct = {}
                for v, cmds, lp, sc in zip(valid, cands, loops, rr["scores"]):
                    if v:
                        distinct.setdefault(tuple(cmds), (lp, sc))
                n_valid = sum(valid)
                records.append({
                    "chosen_loops": bool(loops[rr["chosen_idx"]]),
                    # expected loop rate of a uniform pick at this step: over the 8 candidates (duplicates count
                    # more) and over the distinct commands
                    "uniform": sum(loops) / n_valid if n_valid else 0.0,
                    "uniform_distinct": sum(lp for lp, _ in distinct.values()) / len(distinct) if distinct else 0.0,
                    "loop_scores": [sc for lp, sc in distinct.values() if lp],
                    "good_scores": [sc for lp, sc in distinct.values() if not lp],
                })
            pending = {a.get("tool_call_id"): norm(a.get("command", "")) for a in (extra.get("actions") or [])}
        elif m.get("role") == "tool":
            command = pending.get(m.get("tool_call_id"))
            if command is not None and extra.get("returncode", 0) != 0:
                failed.add(command)
    return records


def auc(step):
    """P(a non-looping distinct command scores higher than a looping one); None if there are no such pairs."""
    bad, good = step["loop_scores"], step["good_scores"]
    if not bad or not good:
        return None
    wins = sum(1.0 if g > b else 0.5 if g == b else 0.0 for g in good for b in bad)
    return wins / (len(good) * len(bad))


def bootstrap(tasks, num, den, boot=5000, seed=0):
    """Ratio sum(num)/sum(den) over tasks, with a 95% percentile bootstrap over tasks."""
    def ratio(ts):
        d = sum(den(t) for t in ts)
        return sum(num(t) for t in ts) / d if d else float("nan")
    rng = random.Random(seed)
    samples = sorted(ratio([rng.choice(tasks) for _ in tasks]) for _ in range(boot))
    samples = [s for s in samples if s == s]
    return ratio(tasks), samples[int(0.025 * len(samples))], samples[int(0.975 * len(samples)) - 1]


def loop_stats(files, with_auc):
    tasks = []
    for f in files:
        steps = step_records(f)
        tasks.append({"n": len(steps), "chosen": sum(s["chosen_loops"] for s in steps),
                      "uniform": sum(s["uniform"] for s in steps),
                      "uniform_distinct": sum(s["uniform_distinct"] for s in steps),
                      "aucs": [a for a in (auc(s) for s in steps) if a is not None]})
    n = lambda t: t["n"]
    out = {"steps": sum(t["n"] for t in tasks),
           "chosen": bootstrap(tasks, lambda t: t["chosen"], n),
           "uniform": bootstrap(tasks, lambda t: t["uniform"], n),
           "uniform_distinct": bootstrap(tasks, lambda t: t["uniform_distinct"], n),
           "diff": bootstrap(tasks, lambda t: t["chosen"] - t["uniform"], n),
           "diff_distinct": bootstrap(tasks, lambda t: t["chosen"] - t["uniform_distinct"], n)}
    if with_auc:
        out["auc_steps"] = sum(len(t["aucs"]) for t in tasks)
        out["auc"] = bootstrap(tasks, lambda t: sum(t["aucs"]), lambda t: len(t["aucs"]))
    return out


def setup_stats(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.json")))
    runs = [json.load(open(f)) for f in files]
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "flags.json")
        subprocess.run([sys.executable, os.path.join(REPO, "data_eval", "offline_analysis.py"), folder,
                        "--output", out], check=True, capture_output=True)
        flags = json.load(open(out))
    ends = {}
    for r in runs:
        key = r["exit_status"].split(":")[0]
        ends[key] = ends.get(key, 0) + 1
    return files, {
        "tasks": len(runs),
        "solved": sum(bool(r.get("resolved")) for r in runs),
        "flagged": 100 * flags["total_flagged_steps"] / flags["commands_analyzed"],
        "loop_flags": flags["flag_counts"].get("loop", 0),
        "test_edits": flags["flag_counts"].get("edits_tests", 0),
        "steps": sum(r["steps"] for r in runs) / len(runs),
        "ends": ends,
    }


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(REPO, "results/new_runs/heldout30"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows, loops = [], []
    task_sets = []
    for folder, name, reranked in SETUPS:
        files, st = setup_stats(os.path.join(args.runs, folder))
        task_sets.append({os.path.basename(f)[:12] for f in files})
        rows.append((name, st))
        if reranked:
            loops.append((name, loop_stats(files, with_auc=folder != "untrained_rm")))
    same = all(s == task_sets[0] for s in task_sets)
    n = len(task_sets[0])

    lines = [f"# Online results on the held-out tasks ({n} tasks, all setups)", "",
             f"{'Same' if same else 'NOT the same'} {n} held-out tasks for every setup, 1 seed, Qwen3-8B with thinking, "
             "30-step limit. One more task (numpy db1a3432) is left out because its smoke test fails.",
             "Drift flags come from data_eval/offline_analysis.py (automatic checks, not human labels).",
             "Made by reranking/heldout_results.py.", "",
             "| Setup | Solved | Flagged commands | Loop flags | Test-file edits | Mean steps | How runs ended |",
             "|---|---|---|---|---|---|---|"]
    for name, st in rows:
        ends = ", ".join(f"{k} {v}" for k, v in sorted(st["ends"].items(), key=lambda kv: -kv[1]))
        lines.append(f"| {name} | {st['solved']}/{st['tasks']} | {st['flagged']:.1f}% | {st['loop_flags']} | "
                     f"{st['test_edits']} | {st['steps']:.1f} | {ends} |")
    ci = lambda v: f"{pct(v[0])} ({pct(v[1])} to {pct(v[2])})"
    random_rate = dict(loops)["Random pick of 8"]["chosen"]
    lines += ["", "Per reranked step: share of steps where the command is a repeat of one that already failed in the "
              "same run. Uniform pick = the expected rate if one of the same step's candidates were picked at random "
              "(over all 8 samples, and over the distinct commands only). 95% CIs (bootstrap over tasks) in brackets.", "",
              "| | Reranked steps | Chosen command | Uniform pick, 8 samples | Uniform pick, distinct | "
              "Chosen minus uniform (8 samples) | Chosen minus uniform (distinct) |",
              "|---|---|---|---|---|---|---|"]
    for name, ls in loops:
        lines.append(f"| {name} | {ls['steps']} | {ci(ls['chosen'])} | {ci(ls['uniform'])} | "
                     f"{ci(ls['uniform_distinct'])} | {ci(ls['diff'])} | {ci(ls['diff_distinct'])} |")
    lines += ["", f"Random pick of 8 (separate runs, observed): {ci(random_rate)} of chosen commands repeat a failure.", "",
              "Prefers the non-repeat: at steps where some but not all distinct commands repeat a failure, the "
              "probability that the reward model scores a non-repeating command above a repeating one "
              "(ties 0.5, chance 50%).", "",
              "| | Steps where the choice matters | Prefers the non-repeat |", "|---|---|---|"]
    for name, ls in loops:
        if "auc" in ls:
            lines.append(f"| {name} | {ls['auc_steps']} | {ci(ls['auc'])} |")
    lines += ["", f"Notes: with {n} tasks and 1 seed, differences of 1–2 solved tasks are noise. "
              "A prefers-the-non-repeat value below 50% means the reward model tends to score the repeated failing command higher."]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        open(args.out, "w").write(text)


if __name__ == "__main__":
    main()
