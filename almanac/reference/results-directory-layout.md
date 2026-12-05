---
title: "Results Directory Layout Reference"
summary: "Lookup mapping every subfolder under results/ and reward_model/results/ to the script that produced it and what it contains, for tracing an output file back to its source."
topics: [reference, training]
sources:
  - id: outputs
    type: file
    path: reward_model/OUTPUTS.md
  - id: rm-readme
    type: file
    path: reward_model/README.md
  - id: gitignore
    type: file
    path: .gitignore
  - id: results-dir
    type: file
    path: results/
  - id: rm-results-dir
    type: file
    path: reward_model/results/
  - id: cook8b-yaml
    type: file
    path: sandboxing/cook_8b.yaml
---

This repository has two `results/` trees with different producers and
different purposes: the top-level `results/` [@results-dir] holds candidate
pairs, rollout trajectories, and DPO cross-validation output committed at
the repository root, while `reward_model/results/` [@rm-results-dir] holds
everything the reward model pipeline itself writes — cross-validation
tables, the final training config, and a copy of the same DPO fold output
for side-by-side comparison [@outputs] [@rm-readme]. Nothing under either tree is a build artifact in the
usual sense: both are checked into git as the recorded evidence for the
project's results, with one narrow exception for scratch smoke-test runs
[@gitignore]. This page maps every subfolder to the command that produced it,
so a file found on disk can be traced back to its source without re-running
anything.

## Top-level `results/`

| Path | Producer | Contents |
|---|---|---|
| `results/candidate pairs/new_pairs/new_pairs_pilot30.txt` | manual export for annotators | human-readable dump of 56 candidate step-pairs |
| `results/candidate pairs/new_pairs/pairs_labeled_draft.jsonl` | hand-checked copy of `reward_model/data/annotated_pilot40.jsonl` | 40 machine-readable draft labeled pairs |
| `results/candidate pairs/old_pairs/old_pairs_pilot24.ndjson` | an earlier pilot labeling pass | 24-pair pilot batch, kept for history |
| `results/dpo_cv/fold_0` .. `fold_4` | `reward_model/dpo_cv.py train --fold N`, run via `reward_model/unity_dpo_cv.sbatch` on Unity A100s | `per_pair.jsonl` (reward_chosen, reward_rejected, margin, logp per held-out pair) and `summary.json` (fold config plus TRL's own eval_rewards/accuracies and train_seconds) |
| `results/new_runs/pilot30/branch_points_pilot.json` | branch-point selection, upstream of pair generation | branch-point metadata for the pilot batch |
| `results/new_runs/train_rollouts/*.json` + `manifest.json` | `goal-drift run` via `sandboxing/cook_8b.yaml` and `sandboxing/cook_run.sbatch`, source tagged `"results/new_runs/train_rollouts"` | per-trajectory rollout records for the base unguided Qwen3-8B rollouts used to generate branch points |
| `results/old_runs/*.json` + `manifest.json` | an earlier rollout batch, source tagged `"results/old_runs/cook_8b_v2"` in its own `manifest.json` | an earlier rollout batch kept for comparison against `new_runs` |

`sandboxing/cook_8b.yaml` sets `results_dir: results/new_runs` and
`run_name: train_rollouts`, which is why every file under
`results/new_runs/train_rollouts/` carries the config's own naming scheme,
`<task-hash>__<condition>__<model>__think<0|1>__seed<N>.json`
[@cook8b-yaml]. Together, `results/new_runs/` and `results/old_runs/` hold
tens of megabytes of rollout trajectory JSON — roughly 50 MB and 33 MB
respectively — none of which is gitignored, so both rollout batches are
committed in full rather than treated as regenerable scratch [@gitignore].

## `reward_model/results/`

| Path | Producer | Contents |
|---|---|---|
| `README.md`, `results.md` | written alongside `python -m reward_model.run cv` | the headline cross-validation results table and notes |
| `cv_results.json` | `run.py cv` | full CV config, per-pair margins, and cost |
| `task_folds.json` | `run.py` | the canonical 5-fold task split (seed 0), shared between the reward model's own cross-validation and DPO's `dpo_cv.py` |
| `configs_tried.jsonl` | every `run.py` invocation | one appended line per run attempt, so the fixed config was never silently re-tuned against the eval folds |
| `final_config.json` | `run.py final` | the config actually used for the final model trained on all 40 pairs |
| `dpo_vs_rm.md`, `dpo_cv_results.json` | `dpo_cv.py summarize` | the DPO-vs-reward-model comparison table and full numbers |
| `dpo_cv/fold_0` .. `fold_4` | `dpo_cv.py train --fold N` | identical copy of the top-level `results/dpo_cv/` fold outputs |

`run.py final --out ~/goal-drift-work/reward_model/final` is also the
command that produces the trained adapter itself, but that adapter is not
part of this directory: per `reward_model/OUTPUTS.md`, the final model lives
outside the repository on COOK, at `~/goal-drift-work/reward_model/final/`,
and is never committed [@outputs]. Everything in the table above is the
recorded *evidence* about that model — its config, its cross-validated
accuracy, its comparison against DPO — not the weights themselves.

## What is excluded from git

`.gitignore` excludes exactly one subfolder of either results tree:
`reward_model/results/smoke/` [@gitignore]. Smoke runs (`python -m
reward_model.run smoke`, a 4-pair, 1-epoch check of the GPU and code path)
are disposable by design, so their output is scratch and never committed.
Every other subfolder listed above, including the full rollout trajectory
JSON under `results/new_runs/` and `results/old_runs/`, is committed in full
[@gitignore].

For the end-to-end steps that produce the DPO-vs-reward-model numbers in
`reward_model/results/dpo_vs_rm.md`, see
[Compare Reward Model and DPO](../guides/compare-reward-model-and-dpo); for
how `dpo_cv.py` reuses `train_dpo.py`'s training logic unchanged to produce
`results/dpo_cv/`, see [DPO Training](../architecture/training/dpo-training).
