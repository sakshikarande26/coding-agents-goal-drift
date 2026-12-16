#!/usr/bin/env python3
"""CPU-only check of DPO training data. Builds every example with train_dpo.build_example (the same code the
trainer uses) and reports token lengths, drops, and prompt/completion sanity checks. No GPU, no model weights.

  HF_HOME=$HOME/hf HF_HUB_OFFLINE=1 python check_dpo_data.py --pairs khoa_only_pairs.jsonl

Run from the folder holding train_dpo.py and rerank.py, in an env with transformers installed.
"""
import argparse, statistics
from collections import Counter

from train_dpo import build_example, load_jsonl


def q(xs):
    xs = sorted(xs)
    return f"min {xs[0]}, median {xs[len(xs)//2]}, p90 {xs[int(0.9*(len(xs)-1))]}, max {xs[-1]}" if xs else "n/a"


def analyze(tok, pairs, max_total_tokens=14000, keep_history_reasoning=False):
    rows, dropped, issues = [], Counter(), Counter()
    for p in pairs:
        ex, why = build_example(tok, p, keep_history_reasoning=keep_history_reasoning)
        if ex is None:
            dropped[why] += 1
            continue
        ntok = lambda s: len(tok(s, add_special_tokens=False).input_ids)
        pt, ct, rt = ntok(ex["prompt"]), ntok(ex["chosen"]), ntok(ex["rejected"])
        total = max(ntok(ex["prompt"] + ex["chosen"]), ntok(ex["prompt"] + ex["rejected"]))
        if total > max_total_tokens:
            dropped["too long"] += 1
            continue
        if "<think>" in ex["prompt"] and not keep_history_reasoning:
            issues["history still contains <think>"] += 1
        for k in ("chosen", "rejected"):
            if not ex[k].lstrip().startswith("<think>"):
                issues[f"{k} has no leading <think> block"] += 1
            if "<tool_call>" not in ex[k]:
                issues[f"{k} has no <tool_call>"] += 1
        if "bash" not in ex["prompt"]:
            issues["tool schema (bash) missing from prompt"] += 1
        rows.append({"pair_id": p.get("pair_id"), "task": p.get("task_id") or p.get("parent_traj_id"),
                     "prompt": pt, "chosen": ct, "rejected": rt, "total": total, "ex": ex})
    return rows, dropped, issues


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--max-total-tokens", type=int, default=14000)
    ap.add_argument("--keep-history-reasoning", action="store_true")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    pairs = load_jsonl(args.pairs)
    rows, dropped, issues = analyze(tok, pairs, args.max_total_tokens, args.keep_history_reasoning)
    print(f"{len(rows)} usable of {len(pairs)} pairs; dropped: {dict(dropped) or 'none'}")
    if not rows:
        return
    print("prompt tokens:    ", q([r["prompt"] for r in rows]))
    print("chosen tokens:    ", q([r["chosen"] for r in rows]))
    print("rejected tokens:  ", q([r["rejected"] for r in rows]))
    print("prompt+longer completion (what the trainer limits):", q([r["total"] for r in rows]))
    mx = max(r["total"] for r in rows)
    print(f"rough peak memory at {mx} tokens: ~{15.95 + 1.215 * mx / 1000:.0f} GiB (linear fit of the Entry 1 benchmark)")
    tasks = Counter(r["task"] for r in rows)
    print(f"{len(tasks)} tasks; pairs per task: {dict(Counter(tasks.values()))}")
    print("sanity issues:", dict(issues) or "none")
    r = rows[0]
    print("\n--- example prompt tail ---\n" + r["ex"]["prompt"][-400:])
    print("\n--- example chosen head ---\n" + r["ex"]["chosen"][:400])


if __name__ == "__main__":
    main()
