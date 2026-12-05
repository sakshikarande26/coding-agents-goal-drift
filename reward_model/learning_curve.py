"""Learning curve for the LoRA reward model (model c): does held-out accuracy rise with more training pairs?

Run from the repository root, after `run cv` has written results/cv_results.json and results/task_folds.json:

  python -m reward_model.learning_curve                   # 25%, 50%, 75% of each fold's training pairs, 3 seeds
  python -m reward_model.learning_curve --min-gain 0.05   # the pass rule: agree on it BEFORE looking at results

Same pairs, same task folds (results/task_folds.json), same CONFIG and same scorer as `run cv`.
For every (seed, fold) the training pairs are shuffled once and the first 25/50/75% are used, so the subsets
are nested (the 25% set is inside the 50% set, and so on). The 100% point is NOT retrained: it is read from the
LoRA row of results/cv_results.json.

Writes results/learning_curve/learning_curve.json and learning_curve.md. It never touches cv_results.json.
An interrupted run resumes from results/learning_curve/partial.json (ignored if the pairs or config changed).
"""
import argparse
import json
import random
import time
from pathlib import Path

from .data import bootstrap_ci, load_jsonl, metrics, task_folds
from .run import PAIRS, RESULTS, SEEDS, free, log, record_config, rel, setup_device


def pct(x):
    return f"{100 * x:.1f}%"


def load_folds(path, pairs):
    """task_id -> fold, from the file `run cv` wrote, so the curve is tested on the same held-out tasks."""
    path = Path(path)
    if not path.exists():
        log(f"{rel(path)} not found: rebuilding folds with task_folds(k=5, seed=0)")
        return task_folds(pairs, k=5, seed=0)
    folds = json.loads(path.read_text())["task_fold"]
    missing = {p["task_id"] for p in pairs} - set(folds)
    if missing:
        raise SystemExit(f"ERROR: {rel(path)} has no fold for tasks {sorted(missing)}")
    return folds


def nested_subset(pool, frac, seed, fold):
    """First `frac` of the pool after one fixed shuffle per (seed, fold), so smaller sets sit inside larger ones."""
    order = sorted(pool, key=lambda p: p["pair_id"])
    random.Random(f"{seed}-{fold}").shuffle(order)
    return order[:max(2, round(frac * len(order)))]


def run_curve(pairs, cfg, folds, fracs, seeds, device, partial_path):
    """Held-out margins for every fraction: {"0.25": [margins seed 0, margins seed 1, ...], ...}."""
    from . import rm
    n_folds = max(folds.values()) + 1
    meta = {"n_pairs": len(pairs), "config": cfg}
    done = {}
    if partial_path.exists():
        saved = json.loads(partial_path.read_text())
        if saved.get("meta") == meta:
            done = saved["margins"]
            log(f"resuming: {len(done)} fold runs already done")
        else:
            log("partial.json was made with different pairs or config: ignoring it")

    sizes = {}
    total, count = len(fracs) * len(seeds) * n_folds, 0
    for frac in fracs:
        for seed in seeds:
            for k in range(n_folds):
                count += 1
                key = f"{frac:g}|{seed}|{k}"
                test = [p for p in pairs if folds[p["task_id"]] == k]
                pool = [p for p in pairs if folds[p["task_id"]] != k]
                train = nested_subset(pool, frac, seed, k)
                sizes.setdefault(f"{frac:g}", []).append(len(train))
                if key in done:
                    continue
                log(f"[{count}/{total}] frac {frac:g} seed {seed} fold {k + 1}/{n_folds}: "
                    f"train {len(train)} of {len(pool)}, test {len(test)}")
                model, tok, _ = rm.train_lora(train, cfg, seed, device, log=log)
                done[key] = rm.pair_margins(model, tok, test, cfg, device)
                del model
                free(device)
                partial_path.write_text(json.dumps({"meta": meta, "margins": done}))

    margins = {}
    for frac in fracs:
        margins[f"{frac:g}"] = []
        for seed in seeds:
            merged = {}
            for k in range(n_folds):
                merged.update(done[f"{frac:g}|{seed}|{k}"])
            margins[f"{frac:g}"].append(merged)
    return margins, {f: sum(v) / len(v) for f, v in sizes.items()}


def paired_gain(pairs, hi, lo):
    """Mean per-pair accuracy gain of `hi` over `lo` (both lists of {pair_id: margin}, one per seed),
    with a 95% bootstrap interval that resamples whole tasks."""
    def correct(margins_by_seed, p):
        return sum(m[p["pair_id"]] > 0 for m in margins_by_seed) / len(margins_by_seed)

    diffs = [correct(hi, p) - correct(lo, p) for p in pairs]
    return sum(diffs) / len(diffs), bootstrap_ci(diffs, [p["task_id"] for p in pairs])


def build_markdown(res, order, sizes, gain, gain_ci, rule, verdict, n_pairs, n_tasks, n_folds, seeds):
    lines = ["# Reward model learning curve: held-out pairwise accuracy vs training pairs", "",
             f"LoRA reward model, {n_pairs} human pairs, {n_tasks} tasks, {n_folds} folds grouped by task (same folds "
             f"as the CV run). Mean over seeds {seeds}, range in brackets. CI: 95% bootstrap over tasks.", "",
             "| Training pairs used | About per fold | Accuracy | 95% CI (tasks) | Mean margin | Unanimous-subset accuracy |",
             "|---|---|---|---|---|---|"]
    for key in order:
        a, u = res[key]["all"], res[key]["unanimous"]
        acc = pct(a["accuracy"])
        if "seed_range" in a:
            acc += f" [{pct(a['seed_range'][0])}-{pct(a['seed_range'][1])}]"
        per_fold = f"{sizes[key]:.0f}" if key in sizes else "all"
        lines.append(f"| {float(key) * 100:.0f}% | {per_fold} | {acc} | {pct(a['ci95'][0])}-{pct(a['ci95'][1])} | "
                     f"{a['mean_margin']:.3f} | {pct(u['accuracy']) if u.get('n') else 'n/a'} |")
    lines += ["", f"Gain from {float(order[0]) * 100:.0f}% to 100% of the pairs: {100 * gain:+.1f} points "
                  f"(95% CI {100 * gain_ci[0]:+.1f} to {100 * gain_ci[1]:+.1f}, paired, resampled over tasks).",
              "", f"Pass rule (fixed in advance): {rule}", f"Result: {verdict}", "",
              "Caveats:",
              f"- Every point is scored on the same {n_pairs} human pairs, so the intervals are wide. A small gain "
              "cannot be told from noise, and a flat curve does not prove that more pairs would not help.",
              "- The config is fixed at 2 epochs, so fewer pairs also means fewer optimizer steps. This measures "
              "'less data at fixed epochs', not 'less data at matched steps'.",
              "- The 100% point is read from the CV run (LoRA row), not retrained here.",
              "- Subsets are nested within each (seed, fold)."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=PAIRS)
    ap.add_argument("--folds-file", default=RESULTS / "task_folds.json")
    ap.add_argument("--cv-results", default=RESULTS / "cv_results.json")
    ap.add_argument("--out-dir", default=RESULTS / "learning_curve")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--min-gain", type=float, default=0.05,
                    help="pass rule: accuracy at 100%% minus accuracy at the smallest fraction (default 0.05)")
    ap.add_argument("--tol", type=float, default=0.02,
                    help="pass rule: a dip between neighbouring points up to this size still counts as rising")
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()

    from .rm import CONFIG, resolve_fp16
    pairs = load_jsonl(args.pairs)
    folds = load_folds(args.folds_file, pairs)
    device = setup_device(args.allow_cpu)
    cfg = dict(CONFIG)
    cfg["fp16"] = resolve_fp16(cfg, device)
    fracs = sorted(args.fracs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cv_path = Path(args.cv_results)
    if not cv_path.exists():
        raise SystemExit(f"ERROR: {rel(cv_path)} not found. Run `python -m reward_model.run cv` first "
                         "(the 100% point comes from its LoRA row).")
    full = json.loads(cv_path.read_text())["margins"]["lora"]

    record_config("learning_curve", cfg, {"n_pairs": len(pairs), "fracs": fracs, "seeds": args.seeds,
                                          "min_gain": args.min_gain, "tol": args.tol})
    t0 = time.time()
    margins, sizes = run_curve(pairs, cfg, folds, fracs, args.seeds, device, out_dir / "partial.json")
    margins["1"] = full

    order = [f"{f:g}" for f in fracs] + ["1"]
    res = {key: metrics(pairs, margins[key]) for key in order}
    accs = [res[key]["all"]["accuracy"] for key in order]
    gain, gain_ci = paired_gain(pairs, margins["1"], margins[order[0]])
    rising = all(b >= a - args.tol for a, b in zip(accs, accs[1:]))
    passed = gain >= args.min_gain and rising
    rule = (f"accuracy at 100% is at least {100 * args.min_gain:.0f} points above the smallest fraction, "
            f"and no step down between neighbouring points larger than {100 * args.tol:.0f} points.")
    verdict = (f"{'PASS' if passed else 'FAIL'} (gain {100 * gain:+.1f} points, "
               f"{'rising' if rising else 'not rising'}). "
               f"{'The 95% CI of the gain includes 0.' if gain_ci[0] <= 0 <= gain_ci[1] else 'The 95% CI of the gain excludes 0.'}")

    n_folds = max(folds.values()) + 1
    (out_dir / "learning_curve.json").write_text(json.dumps({
        "config": cfg, "seeds": args.seeds, "fracs": fracs, "rule": rule, "verdict": verdict,
        "gain": gain, "gain_ci95": gain_ci, "metrics": res, "train_pairs_per_fold": sizes,
        "margins": margins, "minutes": round((time.time() - t0) / 60, 1)}, indent=2))
    md = build_markdown(res, order, sizes, gain, gain_ci, rule, verdict, len(pairs), len(folds), n_folds, args.seeds)
    (out_dir / "learning_curve.md").write_text(md)
    log(f"wrote {rel(out_dir / 'learning_curve.json')} and learning_curve.md ({(time.time() - t0) / 60:.1f} min)")
    print(md)


if __name__ == "__main__":
    main()
