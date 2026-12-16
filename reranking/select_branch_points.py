"""Select v2 branch points from the unused training rollouts, using the pilot's rule.

  python select_branch_points.py --check-pilot
  python select_branch_points.py --out branch_points_v2.json --target-points 100

Run --check-pilot first. It re-derives the pilot's 60 points from the saved rollouts and reports how many of them
this code reproduces (edit step, edit_step, run_steps, diff_at_branch, files_changed_at_branch), and whether the
pilot's choice of 2 edit steps per run looks like "earliest first", "first two", "spread out" or neither. If the checks do not
reproduce the pilot, the selector does not match the pilot's rule: stop and look at the mismatches.

The rule (from the pilot file):
  An edit step is a step whose tool output has a different cumulative extra.diff than the step before. A step is one
  assistant message plus the tool message(s) after it. branch_step = completed steps before the edit step (0-based
  index of the edit step), edit_step = branch_step + 1. Runs that hit the context limit and the last step of every
  run are skipped. diff_at_branch = the cumulative diff after branch_step steps ("" when branch_step is 0).

What the pilot file does NOT say is how it chose 3 runs per repo and 2 edit steps per run. Here: runs are picked
round-robin across repos in a seeded random order (at most --max-runs-per-repo each) until --target-points is
reached, and the edit steps within a run are picked with --pick. The default, earliest_random, follows what
--check-pilot found in the pilot (its first pick is always the run's earliest edit step, the second varies).
The 30 pilot runs are never selected. Extra filters: branch_step >= --min-branch-step (1, as in the pilot) and a prompt of at most
--max-prompt-tokens at that step (what generate_candidates.py skips anyway).
"""
import argparse
import glob
import json
import os
import random
import re
import sys
from collections import Counter

B = "/work/pi_hzamani_umass_edu/klho_umass_edu"
DEFAULT_RUNS = B + "/proj/repo/results/new_runs/train_rollouts"
DEFAULT_PILOT = B + "/proj/repo/results/new_runs/pilot30/branch_points_pilot.json"
DIFF_FILE = re.compile(r"^diff --git a/(.*?) b/", re.M)
PILOT_SECONDS_PER_POINT = 46.2   # median N=8 step in the pilot job; a rough planning number


def steps_of(messages):
    """One entry per assistant message: its message and the diff of the last tool message after it (None if none)."""
    steps = []
    for m in messages:
        if m.get("role") == "assistant":
            steps.append({"assistant": m, "diff": None})
        elif m.get("role") == "tool" and steps:
            diff = (m.get("extra") or {}).get("diff")
            if diff is not None:
                steps[-1]["diff"] = diff
    return steps


def prompt_tokens(step):
    usage = (((step["assistant"].get("extra") or {}).get("response") or {}).get("usage") or {})
    return usage.get("prompt_tokens")


def analyze(rollout):
    """Cumulative diff after every step (a step without a diff keeps the previous one), and the edit steps."""
    steps = steps_of(rollout["messages"])
    diffs, prev = [], ""
    for s in steps:
        prev = prev if s["diff"] is None else s["diff"]
        diffs.append(prev)
    edits = [i for i in range(len(steps)) if diffs[i] != (diffs[i - 1] if i else "")]
    return steps, diffs, edits


def why_not(i, n, steps, min_step, max_tokens):
    """None if edit step i may be a branch point, else the reason it may not."""
    if i == n - 1:
        return "last step"
    if i < min_step:
        return "before min branch step"
    tokens = prompt_tokens(steps[i])
    if tokens is None:
        return "no prompt token count"
    if tokens > max_tokens:
        return "prompt too long"
    return None


def make_point(rollout, n, i, diffs):
    diff_at = diffs[i - 1] if i else ""
    return {"traj_id": rollout["traj_id"], "repo": rollout["repo"], "task_id": rollout["task_id"],
            "branch_step": i, "edit_step": i + 1, "run_steps": n, "resolved": rollout.get("resolved"),
            "exit_status": rollout.get("exit_status"), "diff_at_branch": diff_at,
            "files_changed_at_branch": list(dict.fromkeys(DIFF_FILE.findall(diff_at)))}


def pick(eligible, per_run, mode, rng):
    m = len(eligible)
    if mode == "earliest_random":
        # the pilot's pattern (check-pilot): always the earliest edit step, then random later ones
        return [eligible[0]] + sorted(rng.sample(eligible[1:], per_run - 1))
    if mode == "first":
        idx = list(range(per_run))
    elif mode == "spread":
        idx = [0] if per_run == 1 else sorted({round(j * (m - 1) / (per_run - 1)) for j in range(per_run)})
    else:
        idx = sorted(rng.sample(range(m), per_run))
    return [eligible[j] for j in idx]


def rollout_files(runs_dir):
    files = sorted(glob.glob(os.path.join(runs_dir, "*.json")))
    if not files:
        sys.exit(f"ERROR: no *.json rollouts in {runs_dir}")
    return files


def check_pilot(args):
    pilot = json.load(open(args.pilot))["points"]
    by_traj = {}
    for p in pilot:
        by_traj.setdefault(p["traj_id"], []).append(p)
    totals = Counter()
    pattern = Counter()
    lines = []
    for traj, points in sorted(by_traj.items()):
        path = os.path.join(args.runs_dir, traj + ".json")
        if not os.path.exists(path):
            print(f"MISSING rollout file for pilot run {traj}")
            continue
        r = json.load(open(path))
        steps, diffs, edits = analyze(r)
        n = len(steps)
        eligible = [i for i in edits if why_not(i, n, steps, args.min_branch_step, args.max_prompt_tokens) is None]
        chosen = sorted(p["branch_step"] for p in points)
        for p in points:
            i = p["branch_step"]
            mine = make_point(r, n, i, diffs) if i < n else None
            totals["points"] += 1
            totals["is an edit step (mine)"] += i in edits
            totals["edit_step == branch_step + 1"] += p["edit_step"] == i + 1
            totals["run_steps equal"] += p["run_steps"] == n
            totals["diff_at_branch equal"] += mine is not None and p["diff_at_branch"] == mine["diff_at_branch"]
            totals["files_changed equal (as sets)"] += mine is not None and \
                set(p["files_changed_at_branch"]) == set(mine["files_changed_at_branch"])
            totals["exit_status equal"] += p["exit_status"] == r.get("exit_status")
            totals["passes my eligibility filters"] += i in eligible
        totals["runs"] += 1
        pattern["pilot's first pick is the earliest eligible edit step"] += bool(eligible) and chosen[0] == eligible[0]
        pattern["pilot chose the first two eligible"] += chosen == eligible[:2]
        pattern["pilot chose a spread-out pair"] += chosen == sorted(pick(eligible, 2, "spread", None)) if len(eligible) >= 2 else False
        lines.append(f"{r['repo']:<14} {traj[:12]}  status={str(r.get('exit_status')):<14} eligible={eligible}  pilot chose={chosen}")
    print("\n".join(lines))
    print("\nPoints reproduced by this code (out of %d):" % totals["points"])
    for key in ("is an edit step (mine)", "edit_step == branch_step + 1", "run_steps equal", "diff_at_branch equal",
                "files_changed equal (as sets)", "exit_status equal", "passes my eligibility filters"):
        print(f"  {key}: {totals[key]}/{totals['points']}")
    print("\nHow the pilot picked 2 edit steps per run (out of %d runs):" % totals["runs"])
    for key, value in pattern.items():
        print(f"  {key}: {value}/{totals['runs']}")
    print("If the first line is close to all runs, --pick earliest_random (the default) matches the pilot. "
          "If none fits, --pick random is the honest choice.")


def select(args):
    pilot_json = json.load(open(args.pilot))
    pilot_runs = {p["traj_id"] for p in pilot_json["points"]}
    exclude_status = re.compile(args.exclude_status, re.I) if args.exclude_status else None
    statuses, run_reasons, step_reasons = Counter(), Counter(), Counter()
    runs = {}   # repo -> list of (traj_id, points of its eligible edit steps)
    not_rollouts = []
    for path in rollout_files(args.runs_dir):
        try:
            r = json.load(open(path))
        except (json.JSONDecodeError, UnicodeDecodeError):
            r = None
        if not isinstance(r, dict) or not r.get("traj_id") or not isinstance(r.get("messages"), list) \
                or not r.get("repo") or not r.get("task_id"):
            run_reasons["not a usable rollout (no traj_id, messages, repo or task_id)"] += 1
            not_rollouts.append(os.path.basename(path))
            continue
        traj = r["traj_id"]
        if traj in pilot_runs:
            run_reasons["pilot run"] += 1
            continue
        if r.get("split") != "train":
            run_reasons["not in the train split"] += 1
            continue
        statuses[r.get("exit_status")] += 1
        if exclude_status and exclude_status.search(str(r.get("exit_status"))):
            run_reasons["excluded exit status"] += 1
            continue
        steps, diffs, edits = analyze(r)
        n = len(steps)
        eligible = []
        for i in edits:
            reason = why_not(i, n, steps, args.min_branch_step, args.max_prompt_tokens)
            if reason:
                step_reasons[reason] += 1
            else:
                eligible.append(i)
        if len(eligible) < args.per_run:
            run_reasons[f"fewer than {args.per_run} eligible edit steps"] += 1
            continue
        runs.setdefault(r["repo"], []).append((traj, [make_point(r, n, i, diffs) for i in eligible]))
        run_reasons["usable"] += 1

    rng = random.Random(args.seed)
    for repo in runs:
        rng.shuffle(runs[repo])
    repos = sorted(runs)
    taken = Counter()
    points, round_no = [], 0
    while len(points) < args.target_points and round_no < args.max_runs_per_repo:
        progressed = False
        for repo in repos:
            if len(points) >= args.target_points:
                break
            if round_no < len(runs[repo]):
                _, candidates = runs[repo][round_no]
                chosen_steps = pick([c["branch_step"] for c in candidates], args.per_run, args.pick, rng)
                points += [c for c in candidates if c["branch_step"] in chosen_steps]
                taken[repo] += 1
                progressed = True
        if not progressed:
            break
        round_no += 1

    if not_rollouts:
        print(f"skipped {len(not_rollouts)} files that are not usable rollouts: {not_rollouts[:10]}"
              + (" ..." if len(not_rollouts) > 10 else ""))
    print("exit_status among unused train runs:", dict(statuses))
    print("runs:", dict(run_reasons))
    print("edit steps dropped:", dict(step_reasons))
    print(f"{'repo':<16}{'usable runs':>12}{'selected runs':>15}{'points':>8}")
    for repo in repos:
        print(f"{repo:<16}{len(runs[repo]):>12}{taken[repo]:>15}{taken[repo] * args.per_run:>8}")
    hours = len(points) * PILOT_SECONDS_PER_POINT / 3600
    print(f"selected {len(points)} points from {sum(taken.values())} runs "
          f"(about {hours:.1f} GPU-hours at the pilot's median {PILOT_SECONDS_PER_POINT} s per point, a rough estimate)")
    if len(points) < args.target_points:
        print(f"WARNING: only {len(points)} of the requested {args.target_points} points were available")
    if not points:
        sys.exit("ERROR: nothing selected")

    rule = (pilot_json["rule"].rstrip() + "\n\nv2 selection (select_branch_points.py): the 30 pilot runs are excluded; "
            f"runs picked round-robin across repos in a seeded random order (seed {args.seed}, at most "
            f"{args.max_runs_per_repo} per repo); {args.per_run} edit steps per run picked with --pick {args.pick}; "
            f"branch_step >= {args.min_branch_step}; prompt at the branch step <= {args.max_prompt_tokens} tokens; "
            f"runs whose exit_status matches '{args.exclude_status}' skipped.")
    json.dump({"rule": rule, "points": points}, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=DEFAULT_RUNS)
    ap.add_argument("--pilot", default=DEFAULT_PILOT)
    ap.add_argument("--out", default="branch_points_v2.json")
    ap.add_argument("--check-pilot", action="store_true", help="re-derive the pilot points and report mismatches")
    ap.add_argument("--target-points", type=int, default=100)
    ap.add_argument("--per-run", type=int, default=2)
    ap.add_argument("--max-runs-per-repo", type=int, default=5)
    ap.add_argument("--pick", choices=["earliest_random", "random", "first", "spread"], default="earliest_random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-branch-step", type=int, default=1,
                    help="the pilot used branch steps down to 1 (see --check-pilot); generate_candidates.py's --min-k default is 2")
    ap.add_argument("--max-prompt-tokens", type=int, default=14000)
    ap.add_argument("--exclude-status", default="context",
                    help="regex (case-insensitive) on exit_status for runs that hit the context limit; '' keeps all")
    args = ap.parse_args()
    check_pilot(args) if args.check_pilot else select(args)


if __name__ == "__main__":
    main()
