"""Reward model pipeline. Run from the repository root.

  python -m reward_model.run prepare --items <pilot30 pair_items.jsonl> [--dpo-pairs <Khoa's DPO pairs file>]
  python -m reward_model.run smoke              # 4 pairs, 1 epoch: checks the GPU and the code path
  python -m reward_model.run cv                 # grouped cross-validation of all four scorers
  python -m reward_model.run final --out ~/goal-drift-work/reward_model/final

prepare: runs reranking/labels_to_pairs.py on the THREE HUMAN sheets only, then data_eval/validate_pairs.py.
cv:      writes reward_model/results/cv_results.json and results.md. Every run's config is appended to
         reward_model/results/configs_tried.jsonl.
"""
import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

from .data import agreement, load_jsonl, metrics, task_folds

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ANNOTATIONS = [HERE / "annotations" / f"{name}.csv" for name in ("sakshi", "david", "khoa")]
PAIRS = HERE / "data" / "annotated_pilot40.jsonl"
RESULTS = HERE / "results"
SEEDS = [0, 1, 2]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------- prepare
def cmd_prepare(args):
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "reranking/labels_to_pairs.py", "--items", *args.items,
           "--annotations", *map(rel, args.annotations), "--out", rel(out)]
    shown = " ".join(shlex.quote(c) for c in ["python", *cmd[1:]])
    log(f"data command: {shown}")
    subprocess.run(cmd, cwd=REPO, check=True)
    (out.parent / "data_command.txt").write_text(shown + "\n")

    log("validating with data_eval.validate_pairs")
    subprocess.run([sys.executable, "-m", "data_eval.validate_pairs", rel(out)], cwd=REPO, check=True)

    pairs = load_jsonl(out)
    if any(p.get("label_source") != "human" or p.get("n_raters") != 3 for p in pairs):
        sys.exit("ERROR: every pair must be label_source=human with 3 raters")
    with open(out.parent / "pair_agreement.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "task_id", "agreement", "votes"])
        for p in pairs:
            w.writerow([p["pair_id"], p["task_id"], agreement(p), json.dumps(p["votes"], sort_keys=True)])
    n_unan = sum(agreement(p) == "unanimous" for p in pairs)
    log(f"{len(pairs)} pairs: {n_unan} unanimous (3-0), {len(pairs) - n_unan} majority (2-1), "
        f"{len({p['task_id'] for p in pairs})} tasks")
    if args.expected and len(pairs) != args.expected:
        sys.exit(f"ERROR: expected {args.expected} pairs, got {len(pairs)}")

    if args.dpo_pairs:
        ours = {p["pair_id"] for p in pairs}
        theirs = {p["pair_id"] for p in load_jsonl(args.dpo_pairs)}
        if ours != theirs:
            sys.exit(f"ERROR: pair_ids differ from the DPO file. Only ours: {sorted(ours - theirs)}; "
                     f"only DPO: {sorted(theirs - ours)}")
        log(f"same {len(ours)} pair_ids as the DPO file")
    else:
        log("no --dpo-pairs given: pair_ids NOT checked against the DPO file")


# ---------------------------------------------------------------- shared
def setup_device(allow_cpu):
    import torch
    if not torch.cuda.is_available():
        if allow_cpu:
            log("no GPU: running on CPU (--allow-cpu)")
            return "cpu"
        sys.exit("ERROR: no CUDA GPU (pass --allow-cpu for a slow local test)")
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    built = torch.cuda.get_arch_list()
    # sm_XY kernels run on any sm_XZ with Z >= Y (e.g. sm_60 kernels on the 1080 Ti's sm_61)
    ok = any(a.startswith(f"sm_{major}") and int(a[len(f"sm_{major}"):] or 0) <= minor for a in built)
    if built and not ok:
        sys.exit(f"ERROR: this torch build ({torch.__version__}) has no kernels for {arch} "
                 f"({torch.cuda.get_device_name(0)}). Built for: {built}")
    log(f"GPU {torch.cuda.get_device_name(0)} ({arch}), torch {torch.__version__}")
    return "cuda"


def free(device):
    import gc
    import torch
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def record_config(mode, cfg, extra):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "configs_tried.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode, **extra, "config": cfg}) + "\n")


def cross_validate(pairs, cfg, folds, seeds, device):
    """Margins on held-out tasks for all four scorers."""
    from . import rm
    n_folds = max(folds.values()) + 1
    out = {}

    log("(a) untrained RM: fresh scalar head, no training")
    model = rm.load_scorer(cfg, 0, device)
    out["untrained"] = [rm.pair_margins(model, rm.load_tokenizer(cfg), pairs, cfg, device)]
    del model
    free(device)

    log("(b) frozen embeddings + logistic regression")
    emb = rm.frozen_embeddings(pairs, cfg, device)
    free(device)
    margins = {}
    for k in range(n_folds):
        test = [p for p in pairs if folds[p["task_id"]] == k]
        train = [p for p in pairs if folds[p["task_id"]] != k]
        margins.update(rm.logreg_margins(train, test, emb, cfg, seed=0))
    out["frozen_logreg"] = [margins]

    cost = {"train_seconds": 0.0, "score_seconds": 0.0, "scored_inputs": 0}
    for name, train_filter in (("lora", lambda p: True), ("lora_unanimous_only", lambda p: agreement(p) == "unanimous")):
        out[name] = []
        for seed in seeds:
            margins = {}
            for k in range(n_folds):
                test = [p for p in pairs if folds[p["task_id"]] == k]
                train = [p for p in pairs if folds[p["task_id"]] != k and train_filter(p)]
                log(f"({name}) seed {seed} fold {k + 1}/{n_folds}: train {len(train)}, test {len(test)}")
                t0 = time.time()
                model, tok, _ = rm.train_lora(train, cfg, seed, device, log=log)
                t1 = time.time()
                margins.update(rm.pair_margins(model, tok, test, cfg, device))
                cost["train_seconds"] += t1 - t0
                cost["score_seconds"] += time.time() - t1
                cost["scored_inputs"] += 2 * len(test)
                del model
                free(device)
            out[name].append(margins)
    # Reranking cost: one score per candidate, so N=8 adds about 8x this per agent step
    cost["ms_per_candidate"] = round(1000 * cost["score_seconds"] / max(1, cost["scored_inputs"]), 1)
    return out, cost


ROW_NAMES = {"untrained": "Untrained RM", "frozen_logreg": "Frozen embeddings + logistic regression",
             "lora": "LoRA RM", "lora_unanimous_only": "LoRA RM, trained on unanimous pairs only"}


def write_markdown(path, res, n_pairs, n_unan, n_folds, n_tasks, seeds, cost=None):
    def pct(x):
        return f"{100 * x:.1f}%"

    lines = [f"# Reward model: held-out pairwise accuracy", "",
             f"{n_pairs} human pairs ({n_unan} unanimous), {n_tasks} tasks, {n_folds} folds grouped by task "
             f"(no task in both train and test). LoRA rows: mean over seeds {seeds}, range in brackets. "
             "CI: 95% bootstrap over tasks. Margin: r(chosen) - r(rejected).", "",
             "| Model | Accuracy | 95% CI (tasks) | Wilson 95% | Mean margin | Unanimous-subset accuracy |",
             "|---|---|---|---|---|---|"]
    for key, name in ROW_NAMES.items():
        a, u = res[key]["all"], res[key]["unanimous"]
        acc = pct(a["accuracy"])
        if "seed_range" in a:
            acc += f" [{pct(a['seed_range'][0])}–{pct(a['seed_range'][1])}]"
        lines.append(f"| {name} | {acc} | {pct(a['ci95'][0])}–{pct(a['ci95'][1])} | "
                     f"{pct(a['wilson95'][0])}–{pct(a['wilson95'][1])} | {a['mean_margin']:.3f} | "
                     f"{pct(u['accuracy']) if u.get('n') else 'n/a'} |")
    if cost:
        lines += ["", f"Scoring cost: {cost['ms_per_candidate']} ms per candidate on this GPU "
                      f"(reranking N=8 adds about {8 * cost['ms_per_candidate'] / 1000:.1f} s per agent step)."]
    path.write_text("\n".join(lines) + "\n")


def run_cv(pairs, cfg, k_folds, seeds, device, out_dir, mode):
    folds = task_folds(pairs, k=k_folds, seed=0)
    n_folds = max(folds.values()) + 1
    record_config(mode, cfg, {"n_pairs": len(pairs), "folds": n_folds, "seeds": seeds})
    t0 = time.time()
    margins, cost = cross_validate(pairs, cfg, folds, seeds, device)
    res = {name: metrics(pairs, m) for name, m in margins.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    n_unan = sum(agreement(p) == "unanimous" for p in pairs)
    # Same folds for DPO: Khoa can read this file so both arms are tested on identical held-out tasks
    (out_dir / "task_folds.json").write_text(json.dumps(
        {"k": n_folds, "seed": 0, "task_fold": folds,
         "pair_fold": {p["pair_id"]: folds[p["task_id"]] for p in pairs}}, indent=2))
    (out_dir / "cv_results.json").write_text(json.dumps({
        "config": cfg, "seeds": seeds, "n_pairs": len(pairs), "n_unanimous": n_unan,
        "n_folds": n_folds, "task_folds": folds, "metrics": res, "cost": cost, "margins": margins,
        "agreement": {p["pair_id"]: agreement(p) for p in pairs}, "minutes": round((time.time() - t0) / 60, 1),
    }, indent=2))
    write_markdown(out_dir / "results.md", res, len(pairs), n_unan, n_folds, len(folds), seeds, cost)
    log(f"wrote {rel(out_dir / 'cv_results.json')} and results.md ({(time.time() - t0) / 60:.1f} min)")
    print((out_dir / "results.md").read_text())


# ---------------------------------------------------------------- commands
def cmd_smoke(args):
    from .rm import CONFIG
    pairs = load_jsonl(args.pairs)
    tasks = []
    for p in pairs:                      # first n pairs, from at least 2 tasks so a fold split exists
        if p["task_id"] not in tasks:
            tasks.append(p["task_id"])
    picked = [p for p in pairs if p["task_id"] in tasks[:2]][:args.n]
    from .rm import resolve_fp16
    device = setup_device(args.allow_cpu)
    cfg = {**CONFIG, "epochs": 1}
    cfg["fp16"] = resolve_fp16(cfg, device)
    log(f"smoke test: {len(picked)} pairs from {len({p['task_id'] for p in picked})} tasks, 1 epoch, 1 seed")
    run_cv(picked, cfg, 2, [0], device, RESULTS / "smoke", "smoke")


def cmd_cv(args):
    from .rm import CONFIG, resolve_fp16
    pairs = load_jsonl(args.pairs)
    device = setup_device(args.allow_cpu)
    cfg = dict(CONFIG)
    cfg["fp16"] = resolve_fp16(cfg, device)
    run_cv(pairs, cfg, args.folds, SEEDS, device, RESULTS, "cv")


def cmd_final(args):
    from . import rm
    pairs = load_jsonl(args.pairs)
    device = setup_device(args.allow_cpu)
    cfg = dict(rm.CONFIG)
    cfg["fp16"] = rm.resolve_fp16(cfg, device)
    record_config("final", cfg, {"n_pairs": len(pairs), "seeds": [0]})
    log(f"final LoRA RM on all {len(pairs)} pairs, seed 0")
    model, _, losses = rm.train_lora(pairs, cfg, 0, device, log=log)
    out = rm.save_lora(model, cfg, args.out, {"trained_on": rel(args.pairs), "n_pairs": len(pairs),
                                               "seed": 0, "epoch_losses": losses})
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "final_config.json").write_text((out / "rm_config.json").read_text())
    log(f"saved adapter + rm_config.json to {out} (config copied to {rel(RESULTS / 'final_config.json')})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--items", nargs="+", required=True, help="pilot30 pair_items.jsonl from generate_candidates.py")
    p.add_argument("--annotations", nargs="+", default=ANNOTATIONS, help="human sheets only (default: the 3 in annotations/)")
    p.add_argument("--out", default=PAIRS)
    p.add_argument("--expected", type=int, default=40, help="expected pair count (0 skips the check)")
    p.add_argument("--dpo-pairs", help="Khoa's DPO pairs file: the pair_ids must match")
    for name in ("smoke", "cv", "final"):
        p = sub.add_parser(name)
        p.add_argument("--pairs", default=PAIRS)
        p.add_argument("--allow-cpu", action="store_true")
        if name == "smoke":
            p.add_argument("--n", type=int, default=4)
        if name == "cv":
            p.add_argument("--folds", type=int, default=5, help="task-grouped folds (0 = leave-one-task-out)")
        if name == "final":
            p.add_argument("--out", default="~/goal-drift-work/reward_model/final")
    args = ap.parse_args()
    {"prepare": cmd_prepare, "smoke": cmd_smoke, "cv": cmd_cv, "final": cmd_final}[args.cmd](args)


if __name__ == "__main__":
    main()
