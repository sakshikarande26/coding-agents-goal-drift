"""Split a branch_points file into K shards for a SLURM job array.

  python split_branch_points.py branch_points_v2.json --shards 4 --out-dir shards_v2

Writes <out-dir>/shard_0/branch_points.json ... shard_{K-1}/branch_points.json and <out-dir>/manifest.json.
Each shard file has the same top-level keys as the input (the "rule" text included); only "points" differs.
The manifest lists every point's candidate_set_id and shard, so merge_shards.py can check nothing went missing.

Shards get equal point counts (differing by at most 1). Points are dealt out longest prefix first in a snake
order (0..K-1, then K-1..0), which spreads long prompts evenly. Deterministic: same input, same shards.

Assumes candidate_set_id = "<traj_id>:k<branch_step>", as in the pilot (branch_step 4 gives ":k4").
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REQUIRED = ("traj_id", "branch_step")


def set_id(point):
    return f"{point['traj_id']}:k{point['branch_step']}"


def split(points, k):
    order = sorted(points, key=lambda p: (-p["branch_step"], set_id(p)))
    shards = [[] for _ in range(k)]
    for i, point in enumerate(order):
        pos = i % k
        shards[pos if (i // k) % 2 == 0 else k - 1 - pos].append(point)
    return shards


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("branch_points", help="branch points JSON with a top-level 'points' list")
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    data = json.load(open(args.branch_points))
    points = data.get("points")
    if not isinstance(points, list) or not points:
        sys.exit("ERROR: no 'points' list in the input file")
    for p in points:
        missing = [key for key in REQUIRED if key not in p]
        if missing:
            sys.exit(f"ERROR: point without {missing}: {json.dumps(p)[:200]}")
    dup = [i for i, n in Counter(set_id(p) for p in points).items() if n > 1]
    if dup:
        sys.exit(f"ERROR: duplicate candidate_set_ids in the input: {dup[:5]}")
    if not 1 <= args.shards <= len(points):
        sys.exit(f"ERROR: --shards must be between 1 and {len(points)}")

    out_dir = Path(args.out_dir)
    manifest = {"source": str(args.branch_points), "n_points": len(points), "n_shards": args.shards, "shards": {}}
    for i, shard in enumerate(split(points, args.shards)):
        shard_dir = out_dir / f"shard_{i}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        json.dump({**{k: v for k, v in data.items() if k != "points"}, "points": shard},
                  open(shard_dir / "branch_points.json", "w"), indent=1)
        manifest["shards"][str(i)] = [set_id(p) for p in shard]
        print(f"shard_{i}: {len(shard)} points, branch_step {min(p['branch_step'] for p in shard)} "
              f"to {max(p['branch_step'] for p in shard)}")
    json.dump(manifest, open(out_dir / "manifest.json", "w"), indent=1)
    print(f"wrote {args.shards} shards and manifest.json to {out_dir}")


if __name__ == "__main__":
    main()
