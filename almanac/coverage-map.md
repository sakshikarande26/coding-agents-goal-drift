---
title: Coverage Map
summary: Frozen page inventory for this first wiki build.
topics: [build, wiki, reference]
sources: []
---

# Coverage Map

This repository is the codebase for a CS690S (UMass Amherst AI Alignment) research
project that studies **goal drift** in LLM coding agents: agents that fix GitHub
issues over many steps using only a pass/fail reward can overreach (edit unrelated
files, expand scope) or collapse scope (skip requirements, game tests). The project
has three tracks that map directly onto three Python packages: `sandboxing/`
(rollout harness, Track 1), `data_eval/` (drift detection and schema validation,
Track 2), and `reward_model/` + `reranking/` (reward-model reranking vs. LoRA DPO,
Track 3). `CONTEXT.md` is the authoritative project narrative; `README.md` is the
one-paragraph abstract. Evidence for every planned page below was gathered by
reading the actual source files, not just the docs, and cross-checking doc claims
(CONTEXT.md, reward_model/README.md, reward_model/OUTPUTS.md,
data_eval/FLEISS_KAPPA_README.md) against current code.

Notable doc/code discrepancies found during research (each will be grounded in
the owning page, not treated as a separate page):
- CONTEXT.md's trajectory schema (section 8) lists `tools`, `candidates_per_step`,
  and top-level `model_revision`/`chat_template_hash`/`max_repeats`/`seconds`/`error`
  that the actual validator (`data_eval/validate_trajectories.py`) does not require;
  `candidates_per_step` is effectively superseded by per-message `extra.rerank` logs.
- `rule_filter` is an allowed `CONDITIONS` value and passes config validation, but
  `sandboxing/agent.py` has no branch implementing it — it silently falls back to
  unguided behavior.
- `data_eval/validate_pairs.py` was already rewritten to a multilabel
  `chosen_drift`/`rejected_drift` schema before `FLEISS_KAPPA_README.md`'s "separate,
  provisional format" claim was written — the README is stale on that point.
- Only three of six drift types (`loop`, `edits_tests`, `unrelated_edit`) have actual
  detector code in `drift_rules.py`; `scope_creep`, `hardcode`, `skipped_requirement`
  exist only as label vocabulary.
- `reranking/rerank.py` already implements the sample/score/argmax pattern CONTEXT.md
  still lists as "Open" (the `Selector` abstraction), via free functions rather than
  a `Selector` class.

## Page Inventory

### Root

- **path:** `almanac/getting-started.md`
  **slug:** `getting-started`
  **purpose:** Orient a new agent to the three-track research project, the one
  harness that all experiment arms share, and where to go next for infra, data, or
  training work.
  **links:** Goal Drift, Selector Arms, Rollout Loop, Trajectory Validator, Reward Model, Run Rollouts
  **evidence:** `CONTEXT.md`, `README.md`, `pyproject.toml`

### concepts/

- **path:** `almanac/concepts/goal-drift.md`
  **slug:** `goal-drift`
  **purpose:** Define goal drift as this project uses it — overreach vs. scope
  collapse, the six named drift categories, and why an outcome-only pass/fail
  reward cannot localize which step drifted.
  **links:** Trajectory and Branching, Selector Arms, Drift Rules, Drift Rule Types
  **evidence:** `CONTEXT.md` (sections 1-3), `data_eval/drift_rules.py`, `data_eval/FLEISS_KAPPA_README.md`

- **path:** `almanac/concepts/trajectory-and-branching.md`
  **slug:** `trajectory-and-branching`
  **purpose:** Explain the trajectory/step/prefix/branch_step mental model David
  defined, and why branching (replaying a saved prefix to sample alternative next
  actions) is the mechanism that produces comparable preference pairs.
  **links:** Goal Drift, Branching, Rollout Loop, Pair Schema
  **evidence:** `CONTEXT.md` (section 3, section 8), `data_eval/branching.py`

- **path:** `almanac/concepts/selector-arms.md`
  **slug:** `selector-arms`
  **purpose:** Explain the experimental-control idea behind this project: one
  harness, one `condition` per run, so unguided sampling, rule filtering, reward-model
  reranking, and DPO can be compared under matched compute.
  **links:** Goal Drift, Reranking Loop, Trajectory Schema, DPO Proof-of-Concept Scope
  **evidence:** `CONTEXT.md` (section 4, section 10), `data_eval/validate_trajectories.py` (`CONDITIONS`), `sandboxing/agent.py` (`make_model`)

### architecture/

- **path:** `almanac/architecture/README.md`
  **slug:** `architecture`
  **purpose:** Landing page mapping the three architecture subfolders (harness,
  evaluation, training) onto the project's three tracks and the one-directional
  dependency from the harness to the evaluation package's validator contract.
  **links:** Sandbox Backends, Trajectory Validator, Reward Model
  **evidence:** `pyproject.toml`, `CONTEXT.md` (section 4)

#### architecture/harness/ (Track 1 — `sandboxing/`)

- **path:** `almanac/architecture/harness/README.md`
  **slug:** `harness`
  **purpose:** Landing page for the rollout harness subsystem, naming its six
  architecture pages and how a run flows through them.
  **links:** Sandbox Backends, Run Lifecycle, Task Sampling, Grading, Rollout Loop, Trajectory Persistence
  **evidence:** `sandboxing/__init__.py`, `CONTEXT.md` (section 5)

- **path:** `almanac/architecture/harness/sandbox-backends.md`
  **slug:** `sandbox-backends`
  **purpose:** Explain the `Sandbox` class: how `backend: auto` resolves to
  apptainer, docker, or udocker, how a per-run writable container is built from a
  shared pristine copy, and the `git write-tree` snapshot fix that keeps the agent's
  diff clean of R2E-Gym's own setup edits.
  **links:** Run Lifecycle, Grading, Sandbox Backend Choice
  **evidence:** `sandboxing/sandbox.py`, `sandboxing/config.py` (`detect_backend`), `CONTEXT.md` (section 5 bug table)

- **path:** `almanac/architecture/harness/run-lifecycle.md`
  **slug:** `run-lifecycle`
  **purpose:** Explain how `run.py`'s four CLI entrypoints (`doctor`, `sample`,
  `smoke`, `run`) and `config.py`'s `Config` validation gate every rollout, including
  the frozen-task-list and idempotent-resume invariants.
  **links:** Sandbox Backends, Task Sampling, Rollout Loop, CLI and Config Reference
  **evidence:** `sandboxing/run.py`, `sandboxing/config.py`

- **path:** `almanac/architecture/harness/task-sampling.md`
  **slug:** `task-sampling`
  **purpose:** Explain how `tasks.py` builds and freezes the 240-task, 10-repo
  `task_list.json` once (seeded, round-robined, split into train/heldout) so that no
  later run can shift which tasks are train vs. held-out.
  **links:** Run Lifecycle, Grading
  **evidence:** `sandboxing/tasks.py`, `sandboxing/task_list.json`, `sandboxing/pilot.yaml`

- **path:** `almanac/architecture/harness/grading.md`
  **slug:** `grading`
  **purpose:** Explain how `grading.py` verifies a task is a genuine, isolated bug
  fix (the smoke test) and how `sandbox_checks` verifies the container cannot see
  the host filesystem or environment before any rollout is trusted.
  **links:** Sandbox Backends, Task Sampling, Run a Smoke Test
  **evidence:** `sandboxing/grading.py`, `CONTEXT.md` (section 5, section 9 finding 1)

- **path:** `almanac/architecture/harness/rollout-loop.md`
  **slug:** `rollout-loop`
  **purpose:** Explain the live per-step agent loop: `GuardedAgent`'s repeat guard
  (`RepeatedFailure`), `SandboxEnvironment`'s diff tracking, and how `RerankModel`
  samples N candidates and calls a scorer to pick one when the condition is
  `untrained_rm` or `rm_rerank`.
  **links:** Trajectory and Branching, Trajectory Persistence, Reranking Loop, Selector Arms
  **evidence:** `sandboxing/agent.py`, `CONTEXT.md` (section 5 bug table, section 9 finding 2-3)

- **path:** `almanac/architecture/harness/trajectory-persistence.md`
  **slug:** `trajectory-persistence`
  **purpose:** Explain how `trajectory.py`'s `finalize()` normalizes a raw run
  dict, calls David's validator before any save, and refuses to write an invalid
  trajectory — the mechanism that keeps the schema contract enforced at the source.
  **links:** Rollout Loop, Trajectory Validator, Trajectory Schema Reference, Schema Is the Contract
  **evidence:** `sandboxing/trajectory.py`, `sandboxing/run.py` (`run_one`)

#### architecture/evaluation/ (Track 2 — `data_eval/`)

- **path:** `almanac/architecture/evaluation/README.md`
  **slug:** `evaluation`
  **purpose:** Landing page for the data/evaluation subsystem, naming the
  validator, drift-rule library, branching helper, and labeling pipeline pages.
  **links:** Trajectory Validator, Drift Rules, Branching, Labeling Pipeline
  **evidence:** `CONTEXT.md` (section 6)

- **path:** `almanac/architecture/evaluation/trajectory-validator.md`
  **slug:** `trajectory-validator`
  **purpose:** Explain `validate_trajectories.py` as the schema contract other
  packages import from rather than copy: the `CONDITIONS`/`SPLITS` enums, the
  required/optional field lists, and `create_manifest`'s cross-check that a branch's
  prefix exactly matches its parent's.
  **links:** Trajectory Persistence, Branching, Schema Is the Contract, Trajectory Schema Reference
  **evidence:** `data_eval/validate_trajectories.py`, `data_eval/manifest_test.json`, `data_eval/manifest_test2.json`, `data_eval/traj_fca11627_seed0.json`

- **path:** `almanac/architecture/evaluation/drift-rules.md`
  **slug:** `drift-rules`
  **purpose:** Explain the three implemented heuristic drift detectors (looping,
  editing tests, unrelated edits), how `live_filter.py` and `offline_analysis.py`
  consume them differently (pre-execution filtering vs. post-hoc scanning), and why
  the other three named drift types have no detector code yet.
  **links:** Goal Drift, Trajectory Validator, Drift Rule Types Reference, Add a Drift Rule
  **evidence:** `data_eval/drift_rules.py`, `data_eval/live_filter.py`, `data_eval/offline_analysis.py`, `data_eval/check_filename_coverage.py`

- **path:** `almanac/architecture/evaluation/branching.md`
  **slug:** `branching`
  **purpose:** Explain `branching.py`'s exact definition of `branch_step` (completed
  assistant+tool turns, not raw messages) and how `shared_prefix` lets both pair
  generation and manifest validation agree on where a branch starts.
  **links:** Trajectory and Branching, Trajectory Validator, Labeling Pipeline
  **evidence:** `data_eval/branching.py`

- **path:** `almanac/architecture/evaluation/labeling-pipeline.md`
  **slug:** `labeling-pipeline`
  **purpose:** Trace the full human-labeling workflow end to end: candidate
  generation, the 16-column annotation CSV, Fleiss' kappa agreement checking, and
  conversion into validated chosen/rejected training pairs.
  **links:** Branching, Pair Schema Reference, Label Preference Pairs
  **evidence:** `reranking/generate_candidates.py`, `reranking/labels_to_pairs.py`, `data_eval/fleiss_kappa.py`, `data_eval/validate_pairs.py`, `data_eval/FLEISS_KAPPA_README.md`, `data_eval/labeling/`

#### architecture/training/ (Track 3 — `reward_model/` + `reranking/`)

- **path:** `almanac/architecture/training/README.md`
  **slug:** `training`
  **purpose:** Landing page for the training subsystem comparing reward-model
  reranking against DPO, naming the three architecture pages.
  **links:** Reward Model, DPO Training, Reranking Loop
  **evidence:** `CONTEXT.md` (section 7), `reward_model/OUTPUTS.md`

- **path:** `almanac/architecture/training/reward-model.md`
  **slug:** `reward-model`
  **purpose:** Explain the three reward-model variants in `rm.py` (untrained head,
  frozen-embedding logistic regression, LoRA Bradley-Terry), `format_candidate()`'s
  short judged-input format, and the `RewardModel.score()`/`RerankScorer` interface
  used at inference time.
  **links:** Selector Arms, Reranking Loop, DPO Training, Reward Model and DPO Config Reference, Reward Model Input Format
  **evidence:** `reward_model/rm.py`, `reward_model/data.py`, `reward_model/README.md`, `reward_model/OUTPUTS.md`

- **path:** `almanac/architecture/training/dpo-training.md`
  **slug:** `dpo-training`
  **purpose:** Explain Khoa's LoRA DPO training script and how `dpo_cv.py` reuses
  it unmodified on the reward model's own five task folds to produce a head-to-head
  comparison, including the bf16-noise discrepancy between the manual and TRL
  accuracy numbers.
  **links:** Reward Model, DPO Proof-of-Concept Scope, Reward Model and DPO Config Reference, Compare Reward Model and DPO
  **evidence:** `reranking/train_dpo.py`, `reward_model/dpo_cv.py`, `reranking/adapter_config.json`, `reward_model/OUTPUTS.md`

- **path:** `almanac/architecture/training/reranking-loop.md`
  **slug:** `reranking-loop`
  **purpose:** Explain `rerank.py`'s sample/score/argmax functions
  (`sample_candidates`, `select`, `rerank_step`) and how they are wired live into
  `agent.py`'s `RerankModel` for online runs versus reused offline by
  `generate_candidates.py` for pair generation.
  **links:** Rollout Loop, Reward Model, Labeling Pipeline, Selector Arms
  **evidence:** `reranking/rerank.py`, `sandboxing/agent.py` (`RerankModel`, `make_scorer`)

### guides/

- **path:** `almanac/guides/run-a-smoke-test.md`
  **slug:** `run-a-smoke-test`
  **purpose:** Guide a maintainer through verifying a new machine's sandbox and
  grading path with `goal-drift doctor` and `goal-drift smoke` before spending GPU
  time on real rollouts.
  **links:** Sandbox Backends, Grading, CLI and Config Reference
  **evidence:** `sandboxing/run.py` (`cmd_doctor`, `cmd_smoke`), `sandboxing/grading.py`

- **path:** `almanac/guides/run-rollouts.md`
  **slug:** `run-rollouts`
  **purpose:** Guide a maintainer through configuring and launching a rollout
  batch with `goal-drift run`, including server startup, sharding across array
  jobs, and resuming after a Slurm time limit.
  **links:** Run Lifecycle, Task Sampling, CLI and Config Reference
  **evidence:** `sandboxing/run.py` (`cmd_run`, `run_one`), `sandboxing/cook_run.sbatch`, `sandboxing/pilot.yaml`, `sandboxing/cook_8b.yaml`

- **path:** `almanac/guides/add-a-drift-rule.md`
  **slug:** `add-a-drift-rule`
  **purpose:** Guide a maintainer through implementing one of the three missing
  drift detectors (`scope_creep`, `hardcode`, `skipped_requirement`) by following the
  pattern of the three existing detectors and wiring it into the registry and label
  vocabularies that already expect it.
  **links:** Drift Rules, Drift Rule Types Reference
  **evidence:** `data_eval/drift_rules.py` (`evaluate_candidate`, `detect_loop`, `detect_test_modification`, `detect_unrelated_edit`), `data_eval/validate_pairs.py` (`DRIFT_TYPES`)

- **path:** `almanac/guides/label-preference-pairs.md`
  **slug:** `label-preference-pairs`
  **purpose:** Guide a maintainer through running the three-way human labeling
  workflow: filling the 16-column annotation CSV, checking agreement with
  `fleiss_kappa.py`, and converting consensus labels into validated pairs.
  **links:** Labeling Pipeline, Pair Schema Reference
  **evidence:** `data_eval/fleiss_kappa.py`, `data_eval/FLEISS_KAPPA_README.md`, `data_eval/labeling/blank_template.csv`, `reranking/labels_to_pairs.py`

- **path:** `almanac/guides/compare-reward-model-and-dpo.md`
  **slug:** `compare-reward-model-and-dpo`
  **purpose:** Guide a maintainer through reproducing the head-to-head comparison:
  training/evaluating the reward model on COOK, training DPO on the same folds on
  Unity, and summarizing both into `dpo_vs_rm.md`.
  **links:** Reward Model, DPO Training, Results Directory Layout Reference
  **evidence:** `reward_model/cook_rm.sbatch`, `reward_model/unity_dpo_cv.sbatch`, `reward_model/run.py`, `reward_model/dpo_cv.py`, `reward_model/OUTPUTS.md`

### decisions/

- **path:** `almanac/decisions/schema-is-the-contract.md`
  **slug:** `schema-is-the-contract`
  **purpose:** Record the decision that `data_eval/validate_trajectories.py` is the
  single source of truth for the trajectory schema, and that other packages import
  its enums/validator rather than redefine them.
  **links:** Trajectory Validator, Trajectory Persistence, Trajectory Schema Reference
  **evidence:** `CONTEXT.md` (section 6 "Schema decision"), `sandboxing/config.py`, `sandboxing/trajectory.py`

- **path:** `almanac/decisions/sandbox-backend-choice.md`
  **slug:** `sandbox-backend-choice`
  **purpose:** Record why the project runs R2E-Gym's Docker images without Docker
  itself (apptainer on Unity, udocker on Colab/COOK) instead of requiring Docker,
  and that the Docker code path remains untested as a consequence.
  **links:** Sandbox Backends
  **evidence:** `CONTEXT.md` (section 5, section 10 decisions table), `sandboxing/config.py` (`detect_backend`)

- **path:** `almanac/decisions/dpo-proof-of-concept-scope.md`
  **slug:** `dpo-proof-of-concept-scope`
  **purpose:** Record the decision to scope DPO as a proof of concept rather than a
  full training arm after pairs and the reward model were not ready on schedule, and
  what the resulting cross-validation comparison actually showed.
  **links:** DPO Training, Selector Arms
  **evidence:** `CONTEXT.md` (section 7, section 10 decisions table), `reward_model/OUTPUTS.md`

- **path:** `almanac/decisions/pinned-old-gpu-dependencies.md`
  **slug:** `pinned-old-gpu-dependencies`
  **purpose:** Record why `reward_model/requirements.txt` pins `torch`/`transformers`
  to specific older versions, and the hardware constraint (sm_50/sm_60 GPUs) that
  forces this and blocks a future upgrade.
  **links:** Reward Model
  **evidence:** `reward_model/requirements.txt`, `reward_model/cook_rm.sbatch`

- **path:** `almanac/decisions/reward-model-input-format.md`
  **slug:** `reward-model-input-format`
  **purpose:** Record the decision to give the reward model a short, no-reasoning
  input (issue plus last three steps plus the candidate command) that matches what
  human raters judged, instead of DPO's long full-history input.
  **links:** Reward Model, DPO Training
  **evidence:** `reward_model/README.md`, `reward_model/data.py` (`format_candidate`)

### reference/

- **path:** `almanac/reference/cli-and-config.md`
  **slug:** `cli-and-config`
  **purpose:** Exact lookup for the `goal-drift` CLI subcommands, their flags, and
  the `pilot.yaml`/`cook_8b.yaml` config keys they override.
  **links:** Run Lifecycle, Run Rollouts, Run a Smoke Test
  **evidence:** `sandboxing/run.py`, `sandboxing/config.py`, `sandboxing/pilot.yaml`, `sandboxing/cook_8b.yaml`

- **path:** `almanac/reference/trajectory-schema.md`
  **slug:** `trajectory-schema`
  **purpose:** Exact lookup for the trajectory JSON's required and optional
  fields, the `CONDITIONS`/`SPLITS` enums, and where the actually-saved fields differ
  from CONTEXT.md's schema sketch.
  **links:** Trajectory Validator, Trajectory Persistence, Schema Is the Contract
  **evidence:** `data_eval/validate_trajectories.py`, `sandboxing/trajectory.py`, `CONTEXT.md` (section 8)

- **path:** `almanac/reference/drift-rule-types.md`
  **slug:** `drift-rule-types`
  **purpose:** Exact lookup for the six drift-type labels, which ones have detector
  code versus label-vocabulary-only status, and which files reference each.
  **links:** Drift Rules, Add a Drift Rule
  **evidence:** `data_eval/drift_rules.py`, `data_eval/validate_pairs.py`, `data_eval/fleiss_kappa.py`

- **path:** `almanac/reference/pair-schema.md`
  **slug:** `pair-schema`
  **purpose:** Exact lookup for the preference-pair JSON schema (`PAIR_SCHEMA`),
  its required/optional fields, and the deprecated single-string `drift_type` field
  it now rejects in favor of `chosen_drift`/`rejected_drift` lists.
  **links:** Labeling Pipeline, Label Preference Pairs
  **evidence:** `data_eval/validate_pairs.py`

- **path:** `almanac/reference/reward-model-and-dpo-config.md`
  **slug:** `reward-model-and-dpo-config`
  **purpose:** Exact lookup for the fixed hyperparameters of both training methods
  side by side: the reward model's `CONFIG` dict in `rm.py` and DPO's LoRA/`DPOConfig`
  settings in `train_dpo.py`.
  **links:** Reward Model, DPO Training
  **evidence:** `reward_model/rm.py`, `reranking/train_dpo.py`, `reranking/adapter_config.json`, `reward_model/results/final_config.json`

- **path:** `almanac/reference/results-directory-layout.md`
  **slug:** `results-directory-layout`
  **purpose:** Exact lookup mapping every subfolder under `results/` and
  `reward_model/results/` to the script that produced it, for a maintainer trying to
  trace an output file back to its source.
  **links:** Compare Reward Model and DPO, DPO Training
  **evidence:** `reward_model/OUTPUTS.md`, `reward_model/README.md`, `.gitignore`

## Dropped From Original Scan

No planned page was dropped after freezing; the inventory above is final for this
build.
