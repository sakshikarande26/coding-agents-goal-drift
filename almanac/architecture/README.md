---
title: "Architecture"
summary: "The three architecture subfolders mirror the project's three tracks, connected by a one-directional dependency from the rollout harness onto the evaluation package's validator contract."
topics: [architecture]
sources:
  - id: pyproject
    type: file
    path: pyproject.toml
  - id: context
    type: file
    path: CONTEXT.md
---

# Architecture

This project studies goal drift in LLM coding agents by running the same
experiment through one shared pipeline with swappable pieces, and the
`architecture/` folder is organized around that pipeline's three code tracks:
the rollout **harness** (`sandboxing/`, Track 1), the **evaluation** package
(`data_eval/`, Track 2), and **training** (`reward_model/` and `reranking/`,
Track 3). `CONTEXT.md` lays out the pipeline as task prep, a rollout engine,
a pair builder, training, selector arms, and evaluation [@context]. Each stage
maps onto one of the three subfolders below, and the stages run in that order:
the harness produces trajectories, the evaluation package turns them into
labeled preference pairs and checks their shape, and the training package
consumes those pairs to build the selector arms the harness then runs again.

## Harness, evaluation, training

The harness is the one piece every experiment arm shares: unguided sampling,
rule filtering, reward-model reranking, and DPO all run through the same
rollout loop and differ only in which selector picks the next action. Its
entrypoint is the `goal-drift` console script, which `pyproject.toml` maps to
`sandboxing.run:main` [@pyproject]. Its first architecture page is
[Sandbox Backends](harness/sandbox-backends), which explains how a rollout
gets a writable container to run the agent in.

The evaluation package is Track 2's home: the trajectory schema validator,
the drift-rule detectors, and the branching and labeling pipeline that turn
raw trajectories into preference pairs. Its contract-defining page is
[Trajectory Validator](evaluation/trajectory-validator).

The training package compares two ways of using the same preference pairs: a
Bradley-Terry reward model that reranks candidate actions, and LoRA DPO that
fine-tunes the policy directly. Its central page is
[Reward Model](training/reward-model).

## A one-directional dependency

The dependency between the harness and the evaluation package runs one way
only. `pyproject.toml`'s `[tool.setuptools]` table lists `packages =
["sandboxing", "data_eval"]` with a comment explaining why `data_eval` is
installed at all: "installed so we can import his validator" [@pyproject].
The harness does not generate its own notion of a valid trajectory; it
imports `data_eval`'s enums and validator function and defers to them before
writing any trajectory to disk. The evaluation package, in turn, has no
import back into `sandboxing`. This asymmetry is deliberate: it keeps the
schema contract in one place so the harness and the evaluation tooling cannot
quietly drift apart on what a valid trajectory looks like, which matters
because both David's drift-rule analysis and the training package's pair
builder depend on trajectories being well-formed before they ever see them.

The training package sits downstream of both: it consumes trajectories and
pairs that the harness and evaluation code already produced and validated,
and it has no equivalent contract flowing back upstream.
