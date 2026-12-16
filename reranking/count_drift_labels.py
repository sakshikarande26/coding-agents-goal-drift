"""Count drift labels in the combined annotated pairs file, split by label source.

Usage (stdlib only):
    python3 count_drift_labels.py annotated_v1_v2.jsonl

For each pair_source (human / v2) it prints how many pairs fall in each drift configuration, and the
per-category counts on the rejected side for the main configuration (rejected drifts, chosen is clean).
"""
import json
import sys
from collections import Counter

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
print("records:", len(rows))


def as_list(x):
    if x is None:
        return []
    if isinstance(x, str):
        return [] if x in ("", "none", "-") else [x]
    return list(x)


for source in sorted({r.get("pair_source", "?") for r in rows}):
    sub = [r for r in rows if r.get("pair_source", "?") == source]
    cfg = Counter()
    rej_cats = Counter()
    both_cats = Counter()
    tasks_main = set()
    unresolved = 0
    for r in sub:
        cd, rd = as_list(r.get("chosen_drift")), as_list(r.get("rejected_drift"))
        if as_list(r.get("chosen_drift_unresolved")) or as_list(r.get("rejected_drift_unresolved")):
            unresolved += 1
        if rd and not cd:
            cfg["rejected drifts, chosen clean (main)"] += 1
            tasks_main.add(r.get("task_id"))
            for c in rd:
                rej_cats[c] += 1
        elif cd and not rd:
            cfg["chosen drifts, rejected clean"] += 1
        elif cd and rd:
            cfg["both sides drift"] += 1
            for c in rd:
                both_cats[c] += 1
        else:
            cfg["neither side drifts"] += 1
    print(f"\n== pair_source = {source}: {len(sub)} pairs, {unresolved} with unresolved drift cells")
    for k, v in cfg.most_common():
        print(f"  {k}: {v}")
    print(f"  main configuration spans {len(tasks_main)} tasks")
    print("  rejected-side categories in the main configuration:", dict(rej_cats.most_common()))
    if both_cats:
        print("  rejected-side categories when both sides drift:", dict(both_cats.most_common()))
