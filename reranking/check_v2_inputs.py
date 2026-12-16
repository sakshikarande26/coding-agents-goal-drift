"""Check that the combined pairs file and folds file agree before launching the v2 DPO CV.

Usage (stdlib only):
    python3 check_v2_inputs.py <annotated_v1_v2.jsonl> <task_folds.json>
Prints the pair id key it found, counts, ids missing on either side, and pairs per fold.
"""
import json
import sys
from collections import Counter

pairs_path, folds_path = sys.argv[1], sys.argv[2]
rows = [json.loads(line) for line in open(pairs_path) if line.strip()]
folds = json.load(open(folds_path))
pair_fold = folds["pair_fold"]

key = next((k for k in ("pair_id", "id", "item_id") if k in rows[0]), None)
print("records:", len(rows), "| first record keys:", sorted(rows[0].keys()))
if key is None:
    sys.exit("no pair id key found (tried pair_id, id, item_id): paste the key list above")
ids = [r[key] for r in rows]
print("id key:", key, "| unique ids:", len(set(ids)))
print("folds: k =", folds["k"], "| seed =", folds["seed"], "| pairs in folds file:", len(pair_fold))

missing_in_folds = sorted(set(ids) - set(pair_fold))
missing_in_pairs = sorted(set(pair_fold) - set(ids))
print("ids in pairs file but not in folds:", len(missing_in_folds), missing_in_folds[:3])
print("ids in folds file but not in pairs:", len(missing_in_pairs), missing_in_pairs[:3])
print("pairs per fold:", sorted(Counter(pair_fold[i] for i in ids if i in pair_fold).items()))
print("OK" if not missing_in_folds and not missing_in_pairs and len(set(ids)) == len(ids) else "MISMATCH: do not submit yet")
