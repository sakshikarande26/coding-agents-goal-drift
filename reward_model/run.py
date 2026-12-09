"""Reward model pipeline. Run from the repository root.

  python -m reward_model.run prepare --items <pilot30 pair_items.jsonl> [--dpo-pairs <Khoa's DPO pairs file>]
  python -m reward_model.run smoke              # 4 pairs, 1 epoch: checks the GPU and the code path
  python -m reward_model.run cv                 # grouped cross-validation of all four scorers
  python -m reward_model.run final --out ~/goal-drift-work/reward_model/final

  # v2: the 40 human pairs plus the 53 v2 pairs, one set of folds grouped by task over both files
  python -m reward_model.run cv --v2-pairs results/v2/merged_v2/pairs_v2.jsonl                  # train on human + v2
  python -m reward_model.run cv --v2-pairs results/v2/merged_v2/pairs_v2.jsonl --v2-folds-only  # human only, same folds

prepare: runs reranking/labels_to_pairs.py on the THREE HUMAN sheets only, then data_eval/validate_pairs.py.
cv:      writes reward_model/results/cv_results.json and results.md. Every run's config is appended to
         reward_model/results/configs_tried.jsonl.
         With --v2-pairs, results go to reward_model/results/v2/v1_plus_v2/ (or v2/v1_only/ with
         --v2-folds-only), so the v1 results are never overwritten. The v1 tasks keep their folds from
         reward_model/results/task_folds.json and the v2 tasks are added to the same 5 folds, so the v1 CV
         results (and the v1 DPO CV on those folds) stay the like-for-like baseline (--new-folds to re-split). The v2 pairs are kept apart from the human
         pairs: the main score is on held-out HUMAN pairs only; held-out v2 pairs are scored as a second table.
         An interrupted cv run resumes from partial.json in its output folder, so it can be resubmitted after a
         job time limit on any cluster (ignored if the pairs, folds or config changed).
"""
import argparse
import csv
import json
import random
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


def load_partial(path, meta):
    """Finished pieces of an interrupted cv run, or a fresh state if none or made with other inputs."""
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("meta") == meta:
            log(f"resuming from {rel(path)}: {len(saved['done'])} pieces already done")
            return saved
        log(f"{rel(path)} was made with different pairs, folds or config: ignoring it")
    return {"meta": meta, "done": {},
            "cost": {"train_seconds": 0.0, "score_seconds": 0.0, "scored_inputs": 0}}


def cross_validate(pairs, cfg, folds, seeds, device, train_v2=True, partial_path=None):
    """Margins on held-out tasks for all four scorers.
    pairs may mix source='human' and source='v2'. Test pairs are every pair in the held-out fold (both sources).
    Training uses the other folds' human pairs, plus their v2 pairs when train_v2 is True.
    The 'unanimous only' row filters the human pairs only: v2 pairs have one rater, so no agreement level."""
    from . import rm
    n_folds = max(folds.values()) + 1
    meta = {"pair_ids": sorted(p["pair_id"] for p in pairs), "folds": folds, "seeds": seeds,
            "config": cfg, "train_v2": train_v2}
    state = load_partial(partial_path, meta) if partial_path else {"meta": meta, "done": {}, "cost": {
        "train_seconds": 0.0, "score_seconds": 0.0, "scored_inputs": 0}}
    done, cost = state["done"], state["cost"]

    def save():
        if partial_path:
            partial_path.parent.mkdir(parents=True, exist_ok=True)
            partial_path.write_text(json.dumps(state))

    def usable(p):
        return train_v2 or p.get("source", "human") == "human"

    out = {}
    if "untrained" not in done:
        log("(a) untrained RM: fresh scalar head, no training")
        model = rm.load_scorer(cfg, 0, device)
        done["untrained"] = rm.pair_margins(model, rm.load_tokenizer(cfg), pairs, cfg, device)
        del model
        free(device)
        save()
    out["untrained"] = [done["untrained"]]

    if "frozen_logreg" not in done:
        log("(b) frozen embeddings + logistic regression")
        emb = rm.frozen_embeddings(pairs, cfg, device)
        free(device)
        margins = {}
        for k in range(n_folds):
            test = [p for p in pairs if folds[p["task_id"]] == k]
            train = [p for p in pairs if folds[p["task_id"]] != k and usable(p)]
            margins.update(rm.logreg_margins(train, test, emb, cfg, seed=0))
        done["frozen_logreg"] = margins
        save()
    out["frozen_logreg"] = [done["frozen_logreg"]]

    def unanimous_or_v2(p):
        return p.get("source", "human") == "v2" or agreement(p) == "unanimous"

    for name, train_filter in (("lora", lambda p: True), ("lora_unanimous_only", unanimous_or_v2)):
        out[name] = []
        for seed in seeds:
            margins = {}
            for k in range(n_folds):
                key = f"{name}|{seed}|{k}"
                if key not in done:
                    test = [p for p in pairs if folds[p["task_id"]] == k]
                    train = [p for p in pairs if folds[p["task_id"]] != k and usable(p) and train_filter(p)]
                    log(f"({name}) seed {seed} fold {k + 1}/{n_folds}: train {len(train)}, test {len(test)}")
                    t0 = time.time()
                    model, tok, _ = rm.train_lora(train, cfg, seed, device, log=log)
                    t1 = time.time()
                    done[key] = rm.pair_margins(model, tok, test, cfg, device)
                    cost["train_seconds"] += t1 - t0
                    cost["score_seconds"] += time.time() - t1
                    cost["scored_inputs"] += 2 * len(test)
                    del model
                    free(device)
                    save()
                margins.update(done[key])
            out[name].append(margins)
    # Reranking cost: one score per candidate, so N=8 adds about 8x this per agent step
    cost["ms_per_candidate"] = round(1000 * cost["score_seconds"] / max(1, cost["scored_inputs"]), 1)
    return out, cost


ROW_NAMES = {"untrained": "Untrained RM", "frozen_logreg": "Frozen embeddings + logistic regression",
             "lora": "LoRA RM", "lora_unanimous_only": "LoRA RM, trained on unanimous pairs only"}


def write_markdown(path, res, n_pairs, n_unan, n_folds, n_tasks, seeds, cost=None, v2=None):
    """v2 (optional): {"res": metrics on held-out v2 pairs, "n": count, "train_v2": bool, "source": path}."""
    def pct(x):
        return f"{100 * x:.1f}%"

    def table(r, unanimous_col=True):
        rows = ["| Model | Accuracy | 95% CI (tasks) | Wilson 95% | Mean margin |"
                + (" Unanimous-subset accuracy |" if unanimous_col else ""),
                "|---|---|---|---|---|" + ("---|" if unanimous_col else "")]
        for key, name in ROW_NAMES.items():
            a, u = r[key]["all"], r[key].get("unanimous", {})
            acc = pct(a["accuracy"])
            if "seed_range" in a:
                acc += f" [{pct(a['seed_range'][0])}–{pct(a['seed_range'][1])}]"
            rows.append(f"| {name} | {acc} | {pct(a['ci95'][0])}–{pct(a['ci95'][1])} | "
                        f"{pct(a['wilson95'][0])}–{pct(a['wilson95'][1])} | {a['mean_margin']:.3f} |"
                        + (f" {pct(u['accuracy']) if u.get('n') else 'n/a'} |" if unanimous_col else ""))
        return rows

    title = "# Reward model: held-out pairwise accuracy"
    if v2:
        title += ", v1 + v2 pairs" if v2["train_v2"] else ", human pairs only (v2 folds)"
    lines = [title, "",
             f"{n_pairs} human pairs ({n_unan} unanimous), {n_tasks} tasks, {n_folds} folds grouped by task "
             f"(no task in both train and test). LoRA rows: mean over seeds {seeds}, range in brackets. "
             "CI: 95% bootstrap over tasks. Margin: r(chosen) - r(rejected)."]
    if v2:
        lines += ["", f"v2 pairs: {v2['n']} from `{v2['source']}`, one rater each. The folds are made over the "
                      f"tasks of both files. Training uses the human pairs of the other folds"
                      + (" plus their v2 pairs." if v2["train_v2"] else " only (v2 pairs are NOT trained on).")
                      + " The 'unanimous only' row filters the human pairs only."]
    lines += ["", "## Test on held-out human pairs (main result)", "", *table(res)] if v2 else ["", *table(res)]
    if v2:
        lines += ["", f"## Test on held-out v2 pairs ({v2['n']}, secondary)", "",
                  *table(v2["res"], unanimous_col=False)]
    if cost:
        lines += ["", f"Scoring cost: {cost['ms_per_candidate']} ms per candidate on this GPU "
                      f"(reranking N=8 adds about {8 * cost['ms_per_candidate'] / 1000:.1f} s per agent step)."]
    path.write_text("\n".join(lines) + "\n")


def load_pairs(path, v2_path=None):
    """Human pairs, and (optional) v2 pairs tagged source='v2'. The source tag comes from the FILE, not from the
    pairs' own label_source field."""
    human = load_jsonl(path)
    for p in human:
        p["source"] = "human"
    if not v2_path:
        return human, []
    v2 = load_jsonl(v2_path)
    for p in v2:
        p["source"] = "v2"
    clash = {p["pair_id"] for p in human} & {p["pair_id"] for p in v2}
    if clash:
        sys.exit(f"ERROR: {len(clash)} pair_ids are in both files, e.g. {sorted(clash)[:3]}")
    shared = {p["task_id"] for p in human} & {p["task_id"] for p in v2}
    log(f"{len(human)} human pairs ({len({p['task_id'] for p in human})} tasks), {len(v2)} v2 pairs "
        f"({len({p['task_id'] for p in v2})} tasks), {len(shared)} tasks in both files "
        "(each task is in one fold only)")
    return human, v2


def extend_folds(base_path, pairs):
    """Keep every task's fold from an earlier task_folds.json and spread the new tasks over the same folds
    (shuffled with seed 0, then round-robin), so the earlier results stay a like-for-like baseline."""
    base = json.loads(Path(base_path).read_text())
    folds, k = dict(base["task_fold"]), base["k"]
    new = sorted({p["task_id"] for p in pairs} - set(folds))
    random.Random(0).shuffle(new)
    sizes = [sum(f == i for f in folds.values()) for i in range(k)]
    for t in new:                       # fill the currently smallest fold first, so folds stay balanced
        i = sizes.index(min(sizes))
        folds[t] = i
        sizes[i] += 1
    log(f"folds: {len(folds) - len(new)} tasks kept from {rel(base_path)}, {len(new)} new tasks added "
        f"(tasks per fold: {sizes})")
    return {t: folds[t] for t in sorted({p["task_id"] for p in pairs})}


def run_cv(pairs, cfg, k_folds, seeds, device, out_dir, mode, v2_pairs=(), train_v2=True, v2_source=None,
           resume=False, base_folds=None):
    v2_pairs = list(v2_pairs)
    everything = pairs + v2_pairs
    folds = extend_folds(base_folds, everything) if base_folds else task_folds(everything, k=k_folds, seed=0)
    n_folds = max(folds.values()) + 1
    extra = {"n_pairs": len(pairs), "folds": n_folds, "seeds": seeds}
    if v2_pairs:
        extra.update(n_v2_pairs=len(v2_pairs), v2_source=v2_source, train_v2=train_v2, out=rel(out_dir),
                     base_folds=rel(base_folds) if base_folds else None)
    record_config(mode, cfg, extra)
    t0 = time.time()
    partial = out_dir / "partial.json" if resume else None
    margins, cost = cross_validate(everything, cfg, folds, seeds, device, train_v2, partial)
    res = {name: metrics(pairs, m) for name, m in margins.items()}
    res_v2 = {name: {"all": metrics(v2_pairs, m)["all"]} for name, m in margins.items()} if v2_pairs else None
    out_dir.mkdir(parents=True, exist_ok=True)
    n_unan = sum(agreement(p) == "unanimous" for p in pairs)
    # Same folds for DPO: Khoa can read this file so both arms are tested on identical held-out tasks
    (out_dir / "task_folds.json").write_text(json.dumps(
        {"k": n_folds, "seed": 0, "task_fold": folds,
         "pair_fold": {p["pair_id"]: folds[p["task_id"]] for p in everything},
         **({"pair_source": {p["pair_id"]: p["source"] for p in everything}} if v2_pairs else {})}, indent=2))
    result = {
        "config": cfg, "seeds": seeds, "n_pairs": len(pairs), "n_unanimous": n_unan,
        "n_folds": n_folds, "task_folds": folds, "metrics": res, "cost": cost, "margins": margins,
        "agreement": {p["pair_id"]: agreement(p) for p in pairs}, "minutes": round((time.time() - t0) / 60, 1),
    }
    if v2_pairs:
        # metrics = held-out human pairs (main); metrics_v2 = held-out v2 pairs; margins cover both
        result.update(n_v2_pairs=len(v2_pairs), v2_source=v2_source, train_v2=train_v2, metrics_v2=res_v2,
                      base_folds=rel(base_folds) if base_folds else None,
                      pair_source={p["pair_id"]: p["source"] for p in everything})
    (out_dir / "cv_results.json").write_text(json.dumps(result, indent=2))
    v2_info = {"res": res_v2, "n": len(v2_pairs), "train_v2": train_v2, "source": v2_source} if v2_pairs else None
    write_markdown(out_dir / "results.md", res, len(pairs), n_unan, n_folds, len({p["task_id"] for p in pairs}),
                   seeds, cost, v2_info)
    if partial and partial.exists():
        partial.unlink()        # finished: the results files hold everything
    log(f"wrote {rel(out_dir / 'cv_results.json')} and results.md ({(time.time() - t0) / 60:.1f} min)")
    print((out_dir / "results.md").read_text())


# ---------------------------------------------------------------- commands
def first_pairs(pairs, n):
    """First n pairs, from at least 2 tasks so a fold split exists."""
    tasks = []
    for p in pairs:
        if p["task_id"] not in tasks:
            tasks.append(p["task_id"])
    return [p for p in pairs if p["task_id"] in tasks[:2]][:n]


def cmd_smoke(args):
    from .rm import CONFIG, resolve_fp16
    pairs, v2 = load_pairs(args.pairs, args.v2_pairs)
    picked, picked_v2 = first_pairs(pairs, args.n), first_pairs(v2, args.n)
    device = setup_device(args.allow_cpu)
    cfg = {**CONFIG, "epochs": 1}
    cfg["fp16"] = resolve_fp16(cfg, device)
    log(f"smoke test: {len(picked)} human + {len(picked_v2)} v2 pairs, 1 epoch, 1 seed")
    run_cv(picked, cfg, 2, [0], device, RESULTS / ("smoke_v2" if v2 else "smoke"), "smoke",
           picked_v2, True, rel(args.v2_pairs) if v2 else None)


def cmd_cv(args):
    from .rm import CONFIG, resolve_fp16
    if args.v2_folds_only and not args.v2_pairs:
        sys.exit("ERROR: --v2-folds-only needs --v2-pairs")
    pairs, v2 = load_pairs(args.pairs, args.v2_pairs)
    if args.out:
        out_dir = Path(args.out).expanduser()
    elif v2:
        out_dir = RESULTS / "v2" / ("v1_only" if args.v2_folds_only else "v1_plus_v2")
    else:
        out_dir = RESULTS
    if v2 and out_dir.resolve() == RESULTS.resolve():
        sys.exit("ERROR: a v2 run must not write into reward_model/results/ (that holds the v1 results)")
    device = setup_device(args.allow_cpu)
    cfg = dict(CONFIG)
    cfg["fp16"] = resolve_fp16(cfg, device)
    log(f"output folder: {rel(out_dir)}")
    base = None
    if v2 and not args.new_folds:
        base = Path(args.base_folds)
        if not base.exists():
            sys.exit(f"ERROR: {rel(base)} not found (the v1 folds); pass --base-folds or --new-folds")
    run_cv(pairs, cfg, args.folds, SEEDS, device, out_dir, "cv", v2, not args.v2_folds_only,
           rel(args.v2_pairs) if v2 else None, resume=True, base_folds=base)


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
    copy = Path(args.config_out)
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text((out / "rm_config.json").read_text())
    log(f"saved adapter + rm_config.json to {out} (config copied to {rel(copy)})")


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
        if name in ("smoke", "cv"):
            p.add_argument("--v2-pairs", help="v2 pairs file (e.g. results/v2/merged_v2/pairs_v2.jsonl), kept "
                                              "apart from the human pairs: added to training, scored separately")
        if name == "smoke":
            p.add_argument("--n", type=int, default=4)
        if name == "cv":
            p.add_argument("--folds", type=int, default=5, help="task-grouped folds (0 = leave-one-task-out)")
            p.add_argument("--v2-folds-only", action="store_true",
                           help="use the v2 tasks only to build the folds; train on human pairs only")
            p.add_argument("--base-folds", default=RESULTS / "task_folds.json",
                           help="with --v2-pairs: keep the v1 tasks' folds from this file and add the v2 tasks "
                                "to the same folds (default: the v1 CV folds)")
            p.add_argument("--new-folds", action="store_true",
                           help="with --v2-pairs: make fresh folds over all tasks instead of keeping the v1 folds")
            p.add_argument("--out", help="output folder (default: reward_model/results/, or "
                                         "reward_model/results/v2/v1_plus_v2|v1_only/ with --v2-pairs)")
        if name == "final":
            p.add_argument("--out", default="~/goal-drift-work/reward_model/final")
            p.add_argument("--config-out", default=RESULTS / "final_config.json",
                           help="where to copy rm_config.json (v2: reward_model/results/v2/final_config.json)")
    args = ap.parse_args()
    {"prepare": cmd_prepare, "smoke": cmd_smoke, "cv": cmd_cv, "final": cmd_final}[args.cmd](args)


if __name__ == "__main__":
    main()
