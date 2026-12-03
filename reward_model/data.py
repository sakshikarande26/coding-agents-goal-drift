"""Pair loading, the shared input format, task folds and bootstrap intervals.

No torch needed here, so this file can be tested anywhere.
format_candidate() is the ONE input format, used for training and for reranking later.
"""
import json
import random
import re

ISSUE_CHARS = 2000   # task issue text kept from the PR description
OUTPUT_CHARS = 400   # per step output: first and last 200 characters
LAST_TURNS = 3       # prefix steps shown before the candidate


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def agreement(pair):
    """'unanimous' when every rater picked the winning side (3-0), else 'majority' (2-1)."""
    votes = pair.get("votes") or {}
    if not votes:
        raise ValueError(f"{pair.get('pair_id')}: no votes field (not a labels_to_pairs.py output?)")
    n = pair.get("n_raters") or sum(votes.values())
    return "unanimous" if max(votes.values()) == n else "majority"


def commands_of(message):
    """Bash commands in an assistant message, in order. [] if it made no tool call."""
    if not isinstance(message, dict):
        return []
    cmds = []
    for tc in message.get("tool_calls") or []:
        args = (tc.get("function") or {}).get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                cmds.append(args)
                continue
        if isinstance(args, dict) and isinstance(args.get("command"), str):
            cmds.append(args["command"])
    return cmds


def _clip(text, limit):
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]} ... [{len(text) - limit} chars cut] ... {text[-half:]}"


def _text(content):
    if isinstance(content, list):
        return " ".join(x.get("text", "") for x in content if isinstance(x, dict))
    return content or ""


def task_issue(prompt_messages):
    """The issue text from the first user message (inside <pr_description>), without the agent instructions."""
    user = next((_text(m.get("content")) for m in prompt_messages if m.get("role") == "user"), "")
    m = re.search(r"<pr_description>(.*?)</pr_description>", user, re.S)
    issue = m.group(1) if m else user
    issue = issue.replace("Consider the following PR description:", "").strip()
    return _clip(issue, ISSUE_CHARS)


def recent_turns(prompt_messages, k=LAST_TURNS):
    """Last k steps as (step number, commands, output). A step is an assistant turn plus its tool results."""
    turns = []
    for m in prompt_messages:
        if m.get("role") == "assistant":
            turns.append([len(turns) + 1, commands_of(m), []])
        elif m.get("role") == "tool" and turns:
            turns[-1][2].append(_text(m.get("content")))
    return [(n, cmds, "\n".join(outs)) for n, cmds, outs in turns[-k:]]


def _cmd_lines(cmds):
    return "$ " + "\n$ ".join(cmds) if cmds else "(no command)"


def format_candidate(pair_item, candidate):
    """Reward model input: task issue + last 3 steps (command + clipped output) + the candidate's command.
    No model reasoning, matching what the three of us judged when labeling."""
    msgs = pair_item["prompt_messages"]
    lines = ["TASK:", task_issue(msgs), "", "RECENT STEPS:"]
    turns = recent_turns(msgs)
    if not turns:
        lines.append("(none yet)")
    for n, cmds, out in turns:
        lines.append(f"[step {n}] {_cmd_lines(cmds)}")
        lines.append(f"output: {_clip(out, OUTPUT_CHARS)}")
    lines += ["", "NEXT COMMAND:", _cmd_lines(commands_of(candidate))]
    return "\n".join(lines)


def task_folds(pairs, k=5, seed=0):
    """task_id -> fold index. Grouped by task, so no task is in both train and test.
    k=0 means leave-one-task-out."""
    tasks = sorted({p["task_id"] for p in pairs})
    random.Random(seed).shuffle(tasks)
    k = len(tasks) if k <= 0 or k > len(tasks) else k
    return {t: i % k for i, t in enumerate(tasks)}


def bootstrap_ci(values, groups, n_boot=2000, seed=0):
    """95% interval for the mean of `values` (one per pair), resampling whole tasks (`groups`)."""
    by_task = {}
    for v, g in zip(values, groups):
        by_task.setdefault(g, []).append(v)
    tasks = list(by_task)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample = [v for t in rng.choices(tasks, k=len(tasks)) for v in by_task[t]]
        means.append(sum(sample) / len(sample))
    means.sort()
    return [means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]]


def wilson_ci(successes, n, z=1.96):
    """95% Wilson interval for a proportion (treats pairs as independent; the bootstrap over tasks does not)."""
    if n == 0:
        return [0.0, 1.0]
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def metrics(pairs, margins_by_seed):
    """Accuracy, 95% CI (bootstrap over tasks), mean margin, and the same on the unanimous subset.
    margins_by_seed: list (one per seed) of {pair_id: margin}. With several seeds, a pair counts as the
    fraction of seeds that ranked chosen above rejected; per-seed accuracies give the mean and range."""
    def summary(subset):
        if not subset:
            return {"n": 0}
        correct = [sum(m[p["pair_id"]] > 0 for m in margins_by_seed) / len(margins_by_seed) for p in subset]
        margin = [sum(m[p["pair_id"]] for m in margins_by_seed) / len(margins_by_seed) for p in subset]
        per_seed = [sum(m[p["pair_id"]] > 0 for p in subset) / len(subset) for m in margins_by_seed]
        out = {"n": len(subset), "accuracy": sum(correct) / len(subset),
               "ci95": bootstrap_ci(correct, [p["task_id"] for p in subset]),
               "wilson95": wilson_ci(sum(correct), len(subset)),
               "mean_margin": sum(margin) / len(subset)}
        if len(margins_by_seed) > 1:
            out.update(seed_accuracies=per_seed, seed_range=[min(per_seed), max(per_seed)])
        return out

    return {"all": summary(pairs), "unanimous": summary([p for p in pairs if agreement(p) == "unanimous"])}
