"""Drift-conditional evaluation of existing out-of-fold reward-model margins (CPU only, stdlib only).

    python3 drift_subset_eval.py \
        --pairs  ~/dpo_cv_v2_inputs/annotated_v1_v2.jsonl \
        --cv-v2  ~/dpo_cv_v2_inputs/cv_results_v2.json \
        --cv-v1  ~/dpo_cv_v2_inputs/cv_results_v1.json

Only the 40 human pairs (pair_source == v1_human) are scored. Subsets, by human drift labels:
  A  rejected drifts, chosen clean   (preference and drift agree; the main drift-recognition set)
  B  chosen drifts, rejected clean   (humans preferred the drifting action)
  C  both sides drift
  D  neither side drifts
A model is "correct" on a pair when margin = r(chosen) - r(rejected) > 0; LoRA numbers are averaged over seeds.
"Clean above drifting" on A is the same as preference accuracy; on B it is the opposite (1 - preference accuracy).
Variant "unresolved=drift" counts unresolved drift types as present on that side; "unresolved=ignored" does not.
"""
import argparse
import json
import math
import os

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="~/dpo_cv_v2_inputs/annotated_v1_v2.jsonl")
ap.add_argument("--cv-v2", default="~/dpo_cv_v2_inputs/cv_results_v2.json")
ap.add_argument("--cv-v1", default="~/dpo_cv_v2_inputs/cv_results_v1.json")
a = ap.parse_args()
P = lambda s: os.path.expanduser(s)


def lst(x):
    if x is None:
        return []
    if isinstance(x, str):
        return [] if x in ("", "none", "-") else [x]
    return list(x)


rows = [json.loads(l) for l in open(P(a.pairs)) if l.strip()]
human = [r for r in rows if r.get("pair_source") == "v1_human"]
print("human pairs:", len(human))


def seeds_of(m):
    """Normalise a margins entry to a list of {pair_id: margin} dicts."""
    if isinstance(m, dict) and m and all(isinstance(v, (int, float)) for v in m.values()):
        return [m]
    if isinstance(m, list):
        return [x for x in m if isinstance(x, dict)]
    raise SystemExit("unexpected margins structure; top-level type " + type(m).__name__)


cv2 = json.load(open(P(a.cv_v2)))["margins"]
cv1 = json.load(open(P(a.cv_v1)))["margins"]
print("keys in v2 margins:", sorted(cv2), "| keys in v1 margins:", sorted(cv1))
models = {
    "untrained": seeds_of(cv2["untrained"]),
    "LoRA v1": seeds_of(cv1["lora"]),
    "LoRA v1+v2": seeds_of(cv2["lora"]),
}
ids = [r["pair_id"] for r in human]
for name, sd in models.items():
    miss = [i for i in ids if any(i not in s for s in sd)]
    if miss:
        raise SystemExit(f"{name}: {len(miss)} human pair ids missing from its margins, e.g. {miss[:2]}")


def classify(r, unresolved_as_drift):
    cd, rd = lst(r.get("chosen_drift")), lst(r.get("rejected_drift"))
    if unresolved_as_drift:
        cd = cd + lst(r.get("chosen_drift_unresolved"))
        rd = rd + lst(r.get("rejected_drift_unresolved"))
    if rd and not cd:
        return "A"
    if cd and not rd:
        return "B"
    if cd and rd:
        return "C"
    return "D"


names = {"A": "A rejected drifts, chosen clean", "B": "B chosen drifts, rejected clean",
         "C": "C both sides drift", "D": "D neither side drifts"}


def correct_rate(model, pid):
    sd = models[model]
    return sum(1.0 for s in sd if s[pid] > 0) / len(sd)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


for variant, flag in (("unresolved=ignored", False), ("unresolved=drift", True)):
    cls = {r["pair_id"]: classify(r, flag) for r in human}
    print(f"\n================ {variant} ================")
    for s in "ABCD":
        print(f"{names[s]}: {sum(1 for v in cls.values() if v == s)} pairs")
    moved = [r["pair_id"] for r in human if classify(r, False) != classify(r, True)]
    print("pairs whose subset changes between variants:", len(moved))
    header = f"{'subset':34s}" + "".join(f"{m:>22s}" for m in models)
    print("\npreference accuracy (correct pairs per seed, mean / n, percent)")
    print(header)
    for s in "ABCD":
        ps = [i for i in ids if cls[i] == s]
        cells = []
        for m in models:
            k = sum(correct_rate(m, i) for i in ps)
            cells.append(f"{k:5.1f}/{len(ps):<2d} {100*k/len(ps):5.1f}%" if ps else "n/a")
        print(f"{names[s]:34s}" + "".join(f"{c:>22s}" for c in cells))
    allk = [sum(correct_rate(m, i) for i in ids) for m in models]
    print(f"{'all 40 human pairs':34s}" + "".join(f"{f'{k:5.1f}/40  {100*k/40:5.1f}%':>22s}" for k in allk))

    ps = [i for i in ids if cls[i] in ("A", "B")]
    nA = sum(1 for i in ids if cls[i] == "A")
    print(f"\nclean action scored above the drifting one, all {len(ps)} one-sided pairs (A + B reversed)")
    for m in models:
        kA = sum(correct_rate(m, i) for i in ids if cls[i] == "A")
        kB = sum(1 - correct_rate(m, i) for i in ids if cls[i] == "B")
        k = kA + kB
        lo, hi = wilson(round(k), len(ps))
        print(f"  {m:12s} {k:5.1f}/{len(ps)} = {100*k/len(ps):5.1f}%  (approx Wilson {100*lo:.0f}% to {100*hi:.0f}%)  [A: {kA:.1f}/{nA}, B reversed: {kB:.1f}/{len(ps)-nA}]")

    print("\nwhere the LoRA v1 -> v1+v2 change comes from (change in correct pairs per seed)")
    tot = 0.0
    parts = {}
    for s in "ABCD":
        ps2 = [i for i in ids if cls[i] == s]
        d = sum(correct_rate("LoRA v1+v2", i) - correct_rate("LoRA v1", i) for i in ps2)
        better = sum(1 for i in ps2 if correct_rate("LoRA v1+v2", i) > correct_rate("LoRA v1", i))
        worse = sum(1 for i in ps2 if correct_rate("LoRA v1+v2", i) < correct_rate("LoRA v1", i))
        parts[s] = (d, len(ps2), better, worse)
        tot += d
    for s in "ABCD":
        d, n, b, w = parts[s]
        share = f"{100*d/tot:.0f}% of total" if abs(tot) > 1e-9 else "n/a"
        print(f"  {names[s]:34s} n={n:2d}  change {d:+.1f} pairs  better on {b}, worse on {w}  ({share})")
    print(f"  {'total':34s} n={len(ids)}  change {tot:+.1f} pairs ({100*tot/len(ids):+.1f} points)")

print("\nNotes: n is very small in every subset. Treat all of this as descriptive; A (rejected drifts, chosen clean)"
      " is the only subset where preference and drift agree. v2 LLM-labeled pairs are not used for scoring.")
