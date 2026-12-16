#!/usr/bin/env python3
"""N sweep: serving cost vs number of candidates N, for one server configuration (one "arm").

  python n_sweep.py cook_8b_v2_pilot15/ --arm cache_on --out sweep_out --n-trajs 2 --repeats 3 --steps 6 --gpu A40

Design:
 * A sequence replays `--steps` consecutive prefixes of one finished trajectory at one N, so each call can reuse
   the cache built by the previous real step (the regime a live agent is in).
 * Every sequence gets a random nonce appended to the system message, so repeats and other N values cannot reuse
   each other's cache. Without it, later N values would get a free full-prefix hit.
 * Run twice on the same node: once with the default server (arm cache_on) and once with
   --no-enable-prefix-caching (arm cache_off). summarize_sweep.py compares the two files.
 * Output rows are written per finished sequence, so a preempted job can be rerun and skips finished sequences.
Needs a running vLLM server (tool parser + reasoning parser) and rerank.py / generate_candidates.py alongside.
"""
import argparse, json, random, sys, uuid
from pathlib import Path

import rerank
from generate_candidates import ConstantScorer, load_trajectories, prefix_tokens


def find_window(messages, steps, start_k, max_tokens):
    """First run of `steps` consecutive prefix_len values (from start_k) whose prompts fit max_tokens."""
    n_turns = len(rerank.completed_turn_ends(rerank.clean_messages(messages)))
    for k0 in range(start_k, n_turns - steps + 1):
        ks = list(range(k0, k0 + steps))
        if all(prefix_tokens(messages, k) <= max_tokens for k in ks):
            return ks
    return None


def pick_trajectories(inputs, n_trajs, steps, start_k, max_tokens):
    chosen, repos = [], set()
    for traj in sorted(load_trajectories(inputs), key=lambda t: t["traj_id"]):
        if traj.get("repo") in repos:                  # spread across repos
            continue
        ks = find_window(traj["messages"], steps, start_k, max_tokens)
        if ks:
            chosen.append((traj, ks))
            repos.add(traj.get("repo"))
        if len(chosen) == n_trajs:
            break
    return chosen


def with_nonce(prefix, nonce):
    """Return a copy of prefix whose system message carries this sequence's nonce.
    Copies the first message: prefix_after_steps returns a slice that shares message dicts with the cleaned
    trajectory, so editing in place would pile up one stamp per call and destroy cross-step cache reuse."""
    prefix = list(prefix)
    first = dict(prefix[0])
    first["content"] = (first.get("content") or "") + f"\n\n[sweep run {nonce}]"
    prefix[0] = first
    return prefix


def run(args, sampler=rerank.rerank_step):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"sweep_{args.arm}.jsonl"
    done = {json.loads(l)["seq_id"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
    picks = pick_trajectories(args.inputs, args.n_trajs, args.steps, args.start_k, args.max_prompt_tokens)
    if not picks:
        sys.exit(f"No trajectory has {args.steps} consecutive prefixes under {args.max_prompt_tokens} prompt tokens.")
    for t, ks in picks:
        print(f"using {t['traj_id'][:12]} ({t.get('repo')}): prefix_len {ks[0]}..{ks[-1]}")
    sampling = dict(thinking=True, temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5,
                    max_tokens=args.max_tokens)
    cleaned = {t["traj_id"]: rerank.clean_messages(t["messages"]) for t, _ in picks}
    rng = random.Random(args.seed)
    seqs = []
    for rep in range(args.repeats):
        block = [(t, ks, n) for t, ks in picks for n in args.ns]
        rng.shuffle(block)                             # random order of N within each repeat
        seqs += [(rep, t, ks, n) for t, ks, n in block]
    todo = [s for s in seqs if f"{s[1]['traj_id']}:rep{s[0]}:n{s[3]}" not in done]
    if todo and not args.no_warmup:                    # first request pays one-off costs; discard it
        t0, ks0 = picks[0]
        sampler(args.url, args.model, with_nonce(rerank.prefix_after_steps(cleaned[t0["traj_id"]], ks0[0]),
                                                 "warmup" + uuid.uuid4().hex[:6]),
                ConstantScorer(), n=1, track_cache=False, **sampling)
    for i, (rep, traj, ks, n) in enumerate(todo, 1):
        tid = traj["traj_id"]
        seq_id = f"{tid}:rep{rep}:n{n}"
        nonce = uuid.uuid4().hex[:8]
        rows = []
        for j, k in enumerate(ks):
            prefix = with_nonce(rerank.prefix_after_steps(cleaned[tid], k), nonce)
            _, log, _ = sampler(args.url, args.model, prefix, ConstantScorer(), n=n, track_cache=True, **sampling)
            rows.append((log, dict(seq_id=seq_id, arm=args.arm, parent_traj_id=tid, repo=traj.get("repo"),
                                   repeat=rep, n=n, step_idx=j, prefix_len=k, nonce=nonce, gpu=args.gpu)))
        for log, ctx in rows:                          # write only complete sequences
            rerank.write_log(path, log, **ctx)
        print(f"[{i}/{len(todo)}] {seq_id[-28:]}: " + ", ".join(f"{l.sample_s:.0f}s" for l, _ in rows))
    print("done ->", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="trajectory JSON/JSONL files or directories")
    ap.add_argument("--arm", required=True, help="label for this server configuration, e.g. cache_on / cache_off")
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--ns", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--n-trajs", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6, help="consecutive prefixes per sequence")
    ap.add_argument("--start-k", type=int, default=4)
    ap.add_argument("--max-prompt-tokens", type=int, default=12000)
    ap.add_argument("--max-tokens", type=int, default=None, help="default 4096 with thinking")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--no-warmup", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
