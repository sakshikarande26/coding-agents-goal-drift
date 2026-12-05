---
title: "Getting Started"
summary: "Orients a new agent to the goal-drift research project: what goal drift means here, how the three tracks (harness, evaluation, training) depend on each other, and where to go next for a given kind of work."
topics: [concepts, architecture]
sources:
  - id: readme
    type: file
    path: README.md
  - id: context
    type: file
    path: CONTEXT.md
  - id: pyproject
    type: file
    path: pyproject.toml
---

# Getting Started

This repository studies **goal drift** in LLM coding agents: agents that fix
GitHub issues over many steps but are trained on a single pass/fail signal at
the end, which cannot say which step went wrong, so an agent can overreach
(edit unrelated files, expand scope) or fall into scope collapse (skip
requirements, game the tests) while the tests still pass [@readme]. The
project's response is to build **step-level preference pairs** — a good next
action and a drifting next action sampled from the same point in a
trajectory — and compare two ways of using that data on the same pairs: a
Bradley-Terry **reward model that reranks** candidate actions with the agent
frozen, and **LoRA DPO** that fine-tunes the agent itself, measuring which one
reduces drift more without lowering task pass rate, on mini-SWE-agent with
Qwen3 against R2E-Gym and SWE-bench Verified tasks [@readme] [@context]. Start
with [Goal Drift](concepts/goal-drift) for the vocabulary this page assumes,
then use the sections below to find the right entry point for the work you
are doing.

## Three Tracks, Three Packages

The project is organized as three tracks that map directly onto three Python
packages, enforced by `pyproject.toml`'s `[tool.setuptools]` packages list and
its `goal-drift` console script [@pyproject]:

- **Track 1, the rollout harness** — `sandboxing/`. It drives mini-SWE-agent
  against a per-task sandbox, builds one trajectory JSON per run, and exposes
  itself as the `goal-drift` command (`sandboxing.run:main`) with `doctor`,
  `smoke`, and `run` subcommands [@pyproject] [@context].
- **Track 2, data and evaluation** — `data_eval/`. It detects drift in a
  trajectory, validates the trajectory schema, and turns branched prefixes
  into labeled preference pairs [@context].
- **Track 3, training and serving** — `reward_model/` plus `reranking/`. It
  trains the Bradley-Terry reward model and the LoRA DPO policy on the same
  pair file, and supplies the scoring code the harness calls at rollout time
  [@context].

Each track has its own architecture hub: [Harness](architecture/harness),
[Evaluation](architecture/evaluation), and [Training](architecture/training).
The top-level [Architecture](architecture) page explains how the three fit
together.

## How The Tracks Depend On Each Other

The three tracks are not independent; they are wired together by one
contract and one shared abstraction.

`pyproject.toml` lists `packages = ["sandboxing", "data_eval"]`, with the
comment that `data_eval` is installed "so we can import his validator"
[@pyproject]. That is Track 1 depending on Track 2 at the package level: the
harness's `finalize()` step runs Track 2's `validate_trajectory()` before
every trajectory is saved to disk, and refuses to write a record the
validator rejects [@context]. This is CONTEXT.md's "schema decision": the
[Trajectory Validator](architecture/evaluation/trajectory-validator) is the
single source of truth for the trajectory schema, and everything else,
including the harness, imports its enums and field lists instead of
redefining them [@context]. See
[Schema Is the Contract](decisions/schema-is-the-contract) for why that
decision was made.

The second dependency runs the other way. Track 2's branching helper defines
`branch_step` and the shared-prefix check that makes a replayed trajectory
comparable to its parent, and Track 3's pair-generation and labeling code
reuse that same definition rather than recomputing it, so a preference pair's
`prefix` means the same thing everywhere it is used. The
[Rollout Loop](architecture/harness/rollout-loop) then feeds back into this
picture at runtime: when a run's `condition` is `untrained_rm` or
`rm_rerank`, the harness's `RerankModel` samples N candidate actions and
calls into Track 3's scoring code to pick one, so the harness is the place
all three tracks' work actually executes. [Selector Arms](concepts/selector-arms)
explains why this one-harness, swappable-condition design is the project's
experimental control.

## Where To Go Next

Pick the page that matches what you are about to do.

**Running rollouts or checking a new machine.** Read
[Run Rollouts](guides/run-rollouts) to configure and launch a batch with
`goal-drift run`, or [Run a Smoke Test](guides/run-a-smoke-test) to verify a
new machine's sandbox and grading path with `goal-drift doctor` and
`goal-drift smoke` before spending GPU time. The
[CLI and Config Reference](reference/cli-and-config) has the exact flags and
config keys.

**Working on drift detection.** Read [Goal Drift](concepts/goal-drift) for the
taxonomy of drift types, then
[Drift Rules](architecture/evaluation/drift-rules) for which three of the six
types have real detector code today. If you are implementing one of the
missing detectors, go straight to
[Add a Drift Rule](guides/add-a-drift-rule).

**Labeling preference pairs.** Read
[Trajectory and Branching](concepts/trajectory-and-branching) for the
prefix/branch model, then
[Labeling Pipeline](architecture/evaluation/labeling-pipeline) for how
candidates become a human-labeled CSV and then validated pairs. The hands-on
steps are in [Label Preference Pairs](guides/label-preference-pairs), and the
exact pair fields are in the [Pair Schema](reference/pair-schema) reference.

**Comparing the reward model and DPO.** Read
[Reward Model](architecture/training/reward-model) and
[DPO Training](architecture/training/dpo-training) for how each is trained
on the same pair file, then follow
[Compare Reward Model and DPO](guides/compare-reward-model-and-dpo) to
reproduce the head-to-head run. [DPO Proof-of-Concept Scope](decisions/dpo-proof-of-concept-scope)
explains why DPO is scoped smaller than the reward model in the current
results.

**Just orienting.** [Goal Drift](concepts/goal-drift) and
[Selector Arms](concepts/selector-arms) are the two concepts that the rest of
the wiki assumes you already have.
