"""Build the merged annotated set: the 40 human pairs (v1) plus the 53 LLM-labeled pairs (v2).

Run from the repository root:
  python -m reward_model.merge_v1_v2

Every pair gets pair_source = "v1_human" or "v2_llm", so the two label sources can always be told apart.
The v2 file marks its pairs label_source="human", but they were labeled by one LLM rater (annotator_4, kept
only when both A/B orders agreed), so they are set to label_source="auto" here. Nothing else is changed.
The output is checked with data_eval.validate_pairs.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
V1 = REPO / "reward_model" / "data" / "annotated_pilot40.jsonl"
V2 = REPO / "results" / "v2" / "merged_v2" / "pairs_v2.jsonl"
OUT = REPO / "reward_model" / "data" / "annotated_v1_v2.jsonl"


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1", default=V1)
    ap.add_argument("--v2", default=V2)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    v1, v2 = load(args.v1), load(args.v2)
    if any(p.get("label_source") != "human" for p in v1):
        sys.exit("ERROR: every v1 pair must be label_source=human")
    clash = {p["pair_id"] for p in v1} & {p["pair_id"] for p in v2}
    if clash:
        sys.exit(f"ERROR: {len(clash)} pair_ids are in both files, e.g. {sorted(clash)[:3]}")
    shared_tasks = {p["task_id"] for p in v1} & {p["task_id"] for p in v2}

    for p in v1:
        p["pair_source"] = "v1_human"
    for p in v2:
        p["pair_source"] = "v2_llm"
        p["label_source"] = "auto"

    out = Path(args.out).resolve()
    with open(out, "w", encoding="utf-8") as f:
        for p in v1 + v2:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    subprocess.run([sys.executable, "-m", "data_eval.validate_pairs", str(out),
                    "--manifest", str(out.with_suffix(".manifest.json"))], cwd=REPO, check=True)

    info = {
        "output": str(out.relative_to(REPO)), "n_pairs": len(v1) + len(v2),
        "v1_human": {"file": str(Path(args.v1).resolve().relative_to(REPO)), "n_pairs": len(v1),
                     "n_tasks": len({p["task_id"] for p in v1}), "sha256": sha256(args.v1)},
        "v2_llm": {"file": str(Path(args.v2).resolve().relative_to(REPO)), "n_pairs": len(v2),
                   "n_tasks": len({p["task_id"] for p in v2}), "sha256": sha256(args.v2)},
        "tasks_in_both": len(shared_tasks), "output_sha256": sha256(out),
    }
    out.with_suffix(".info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
