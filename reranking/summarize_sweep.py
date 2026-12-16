#!/usr/bin/env python3
"""Summarize N-sweep output.

  python summarize_sweep.py sweep_out/sweep_cache_on.jsonl sweep_out/sweep_cache_off.jsonl

Reports per arm and N: median latency (IQR), median completion tok/s, valid-candidate rate, median n_distinct, and
prefix-cache hit rate. Then the paired latency reduction cache_on vs cache_off with a bootstrap 95% CI.
Two views: all steps, and steps after the first in each sequence (the realistic regime: a live agent always has the
previous step in cache; the first step of a sequence is a cold start in both arms).
"""
import json, random, sys
from collections import defaultdict
from statistics import mean, median

HITS, QUERIES = "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]


def bootstrap_ci(xs, iters=2000, seed=0):
    rng = random.Random(seed)
    meds = sorted(median(rng.choices(xs, k=len(xs))) for _ in range(iters))
    return meds[int(0.025 * iters)], meds[int(0.975 * iters) - 1]


def per_arm_table(name, rows):
    by_n = defaultdict(list)
    for r in rows:
        by_n[r["n_requested"]].append(r)
    print(f"\n[{name}]  N  calls  latency_s median (IQR)  tok/s median  valid%  distinct  cache hit%")
    for n in sorted(by_n):
        rs = by_n[n]
        lat = [r["sample_s"] for r in rs]
        valid = mean(sum(c is not None for c in r["candidates"]) / r["n_requested"] for r in rs)
        hits = sum(r.get("cache", {}).get(HITS, 0) for r in rs)
        qs = sum(r.get("cache", {}).get(QUERIES, 0) for r in rs)
        hit = f"{100 * hits / qs:5.1f}" if qs else "  n/a"
        print(f"      {n:3d}  {len(rs):4d}  {median(lat):7.1f} ({q(lat, .25):.1f}-{q(lat, .75):.1f})"
              f"  {median(r['completion_tok_per_s'] for r in rs):9.0f}  {100 * valid:5.0f}  "
              f"{median(r['n_distinct'] for r in rs):6.1f}  {hit}")


def paired_reduction(on, off):
    key = lambda r: (r["parent_traj_id"], r["repeat"], r["n_requested"], r["step_idx"])
    off_by = {key(r): r for r in off}
    by_n = defaultdict(list)
    for r in on:
        o = off_by.get(key(r))
        if o and o["sample_s"] > 0:
            by_n[r["n_requested"]].append(1 - r["sample_s"] / o["sample_s"])
    print("\n  paired latency reduction, cache_on vs cache_off (median, bootstrap 95% CI)")
    for n in sorted(by_n):
        xs = by_n[n]
        lo, hi = bootstrap_ci(xs)
        print(f"      N={n:<3d} pairs={len(xs):3d}  {100 * median(xs):5.1f}%  [{100 * lo:.1f}%, {100 * hi:.1f}%]")


def main(paths):
    arms = {}
    for p in paths:
        rows = load(p)
        arms[rows[0]["arm"] if rows else p] = rows
    for title, pick in (("ALL STEPS", lambda r: True), ("STEPS AFTER THE FIRST IN EACH SEQUENCE", lambda r: r["step_idx"] > 0)):
        print("\n" + "=" * 8, title)
        view = {a: [r for r in rows if pick(r)] for a, rows in arms.items()}
        for a, rows in view.items():
            per_arm_table(a, rows)
        if "cache_on" in view and "cache_off" in view:
            paired_reduction(view["cache_on"], view["cache_off"])
    gpus = {r.get("gpu") for rows in arms.values() for r in rows}
    print("\nGPU:", ", ".join(sorted(str(g) for g in gpus)))
    print("Note: latency is the sampling request time (prefill + decode + queueing), set by the slowest candidate.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
