---
title: "Harness"
summary: "The rollout harness (sandboxing/, Track 1) is the one piece every experiment arm shares, covering container backends, run lifecycle, task sampling, grading, the live agent loop, and trajectory persistence."
topics: [architecture, harness]
sources:
  - id: init
    type: file
    path: sandboxing/__init__.py
  - id: context
    type: file
    path: CONTEXT.md
  - id: pyproject
    type: file
    path: pyproject.toml
---

# Harness

The harness is Track 1 of the project: it is "the Track 1 rollout harness,"
as the package's own module docstring puts it [@init], owned by Sakshi for
the harness itself and Khoa for the Unity port and testing [@context]. It
exists because every selector arm the project compares — unguided sampling,
rule filtering, reward-model reranking, and DPO — needs to run an LLM agent
against a real R2E-Gym bug-fix task inside an isolated container, hide the
held-out tests, collect the resulting patch, grade it, and save a trajectory
in a schema that downstream tooling can trust. Keeping all of that in one
package, behind one `goal-drift` command (`sandboxing.run:main` in
`pyproject.toml`'s `[project.scripts]` table [@pyproject]), is what lets the
project claim that every arm differs only in its selector or its weights,
not in how it is run.

## How a run flows through the harness

A run starts at the CLI described in [Run Lifecycle](run-lifecycle): the
`goal-drift` command's four subcommands (`sample`, `smoke`, `run`, `doctor`)
all load and validate the same `Config` before anything else happens. `sample`
calls into [Task Sampling](task-sampling), which builds and freezes the
240-task list once so that which tasks are train and which are held out never
changes after runs exist. `run` and `smoke` both pull a task's Docker image
and hand it to [Sandbox Backends](sandbox-backends), which resolves to
apptainer, docker, or udocker and builds a per-run writable container from a
shared pristine copy. Inside that container, [Grading](grading) runs the
smoke test and the sandbox isolation checks that must pass before a rollout
is trusted. For a real `run`, control then passes to the live agent loop in
[Rollout Loop](rollout-loop), which drives the model step by step, guards
against repeated failing commands, and — when the condition calls for it —
samples several candidate actions and reranks them. Whatever the agent
produces is graded against the task's hidden tests, and
[Trajectory Persistence](trajectory-persistence) normalizes the result,
checks it against the evaluation package's validator, and only then writes
the trajectory JSON that the rest of the project reads.

Each of these six pages owns one stage of that flow and one failure mode:
backends own container isolation, run lifecycle owns configuration and CLI
invariants, task sampling owns the frozen train/held-out split, grading owns
"is this task and this run even valid," the rollout loop owns per-step agent
behavior, and trajectory persistence owns the schema contract at the moment
of saving.
