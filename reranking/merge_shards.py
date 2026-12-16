"""Merge the output folders of a candidate-generation job array into one folder, and check nothing is missing.

  python merge_shards.py shards_v2/shard_*/out --out merged_v2 --manifest shards_v2/manifest.json

Every *.jsonl file name found in the shard folders (candidate_sets.jsonl, step_log.jsonl, skipped.jsonl, ...)
is concatenated into <out>/<same name>. Checks:
  - no candidate_set_id appears twice in candidate_sets.jsonl (error unless --allow-duplicates)
  - with --manifest: every point of the manifest is in candidate_sets.jsonl or in skipped.jsonl (when skipped
    rows carry a candidate_set_id); anything else is listed as missing and the exit code is 1
Also writes <out>/merge_info.json with counts and the GPU types and sampling seeds found in the provenance,
for the report.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shard_dirs", nargs="+", help="output folders of the shards")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", help="manifest.json from split_branch_points.py")
    ap.add_argument("--allow-duplicates", action="store_true")
    args = ap.parse_args()

    dirs = [Path(d) for d in args.shard_dirs]
    for d in dirs:
        if not d.is_dir():
            sys.exit(f"ERROR: {d} is not a folder (did the shard run?)")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"ERROR: {out} is not empty. Pick a new folder so nothing is overwritten.")
    out.mkdir(parents=True, exist_ok=True)

    names = sorted({f.name for d in dirs for f in d.glob("*.jsonl")})
    if "candidate_sets.jsonl" not in names:
        sys.exit("ERROR: no candidate_sets.jsonl in any shard folder")
    counts = {}
    for name in names:
        lines = []
        for d in dirs:
            if (d / name).exists():
                lines += [line.rstrip("\n") for line in open(d / name, encoding="utf-8") if line.strip()]
        (out / name).write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        counts[name] = len(lines)
        print(f"{name}: {len(lines)} rows from {sum((d / name).exists() for d in dirs)} shards")

    cands = read_jsonl(out / "candidate_sets.jsonl")
    ids = [c["candidate_set_id"] for c in cands]
    dup = sorted(i for i, n in Counter(ids).items() if n > 1)
    problems = []
    if dup:
        problems.append(f"{len(dup)} duplicate candidate_set_ids, e.g. {dup[:3]}")

    missing = []
    if args.manifest:
        manifest = json.load(open(args.manifest))
        expected = {i for shard in manifest["shards"].values() for i in shard}
        skipped_ids = set()
        if (out / "skipped.jsonl").exists():
            skipped_ids = {r["candidate_set_id"] for r in read_jsonl(out / "skipped.jsonl") if "candidate_set_id" in r}
        missing = sorted(expected - set(ids) - skipped_ids)
        extra = sorted(set(ids) - expected)
        print(f"manifest: {len(expected)} points; {len(set(ids) & expected)} generated, "
              f"{len(skipped_ids & expected)} skipped, {len(missing)} missing")
        if missing:
            problems.append(f"{len(missing)} points neither generated nor skipped, e.g. {missing[:3]}")
        if extra:
            problems.append(f"{len(extra)} candidate sets not in the manifest, e.g. {extra[:3]}")

    prov = [c.get("provenance", {}) for c in cands]
    info = {"shard_dirs": [str(d) for d in dirs], "rows": counts, "n_candidate_sets": len(cands),
            "n_duplicate_ids": len(dup), "missing": missing,
            "gpus": dict(Counter(p.get("gpu") for p in prov)),
            "sampling_seeds": dict(Counter(str(p.get("sampling_seed")) for p in prov)),
            "tool_schema_sha": dict(Counter(p.get("tool_schema_sha") for p in prov))}
    (out / "merge_info.json").write_text(json.dumps(info, indent=1))
    print(f"GPUs: {info['gpus']}; sampling seeds: {info['sampling_seeds']}; tool schema: {info['tool_schema_sha']}")

    if problems and not (args.allow_duplicates and not missing and len(problems) == 1 and dup):
        sys.exit("PROBLEMS: " + "; ".join(problems))
    print(f"merged into {out}")


if __name__ == "__main__":
    main()
