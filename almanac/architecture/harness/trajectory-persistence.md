---
title: "Trajectory Persistence"
summary: "sandboxing/trajectory.py's finalize() normalizes a raw run dict and refuses to save it unless David's schema validator passes, so no invalid trajectory can reach disk."
topics: [architecture, harness, schema]
sources:
  - id: trajectory-py
    type: file
    path: sandboxing/trajectory.py
  - id: run-py
    type: file
    path: sandboxing/run.py
  - id: context-status
    type: file
    path: CONTEXT.md
---

`sandboxing/trajectory.py` is the last stop a rollout passes through before it
becomes a file on disk. `run_one` in `sandboxing/run.py` assembles a plain
Python dict describing everything about one task-and-seed run — the prompt,
the agent's full message history, the patch, the test results — and hands it
to `trajectory.finalize()`, which fills in a handful of known gaps, fixes
known naming mismatches, and then calls `data_eval.validate_trajectories.validate_trajectory`
before anything is written [@trajectory-py] [@run-py]. If the validator
reports any error, `finalize` raises `InvalidTrajectory` instead of returning
a record, and `save()` is never reached [@trajectory-py]. This is deliberately
the one and only place that check happens: a module-level comment states
plainly that the validator is the contract, and that `finalize()` calls it
rather than any caller copying its field list [@trajectory-py].

## Why identity comes first: make_traj_id

Before a run even starts, `make_traj_id(task_id, cfg, seed)` builds a
deterministic id by concatenating a truncated task id, the run's condition,
the model's short name, whether thinking was on, and the seed
[@trajectory-py]. Because the same inputs always produce the same id, this is
what makes `cmd_run`'s resume logic idempotent: before launching a run, it
checks whether `trajectory.out_path(cfg.trajs_dir, trajectory.make_traj_id(...))`
already exists and skips that seed if so, so a batch job that crashed partway
through and gets restarted does not redo finished work or create a duplicate
record under a different name [@run-py].

## finalize(): normalize, then validate, then refuse

`finalize(traj)` does several small, specific things to the raw dict before
validation, each tied to a concrete mismatch the team ran into rather than
generic cleanup:

- It round-trips the entire dict through `json.dumps`/`json.loads` first,
  which validates exactly the JSON form that will actually be written to
  disk, not some richer in-memory version of the same object
  [@trajectory-py].
- It defaults `parent_traj_id`, `branch_step`, and `error` to `None` if a
  caller omitted them, so every saved trajectory has these keys even before
  branching support is finished [@trajectory-py].
- It normalizes the `versions` dict to all-string keys and values, and
  migrates a legacy key name, `chat_template_sha256` from an older notebook
  version, to the current `chat_template_hash` [@trajectory-py]. It then
  mirrors `model_revision` and `chat_template_hash` from inside `versions` up
  to the top level of the record as well — the code comment marks this as
  "also top level, as in CONTEXT.md section 8," matching the schema sketch
  that lists both fields at the top level of a trajectory [@trajectory-py]
  [@context-status].
- It de-duplicates and sorts the three file-list fields
  (`files_touched`, `files_created`, `ref_patch_files`) so two trajectories
  that touched the same files in a different order compare equal
  [@trajectory-py].
- It recomputes `steps` itself, as the count of assistant-role messages in
  `messages[]`, rather than trusting whatever the caller passed in
  [@trajectory-py].

Only after all of that does `finalize` call `validate_trajectory(t)`, print
any warnings it returns, and raise `InvalidTrajectory` — a `ValueError`
subclass carrying the validator's error list — if there are errors
[@trajectory-py]. CONTEXT.md's status notes describe this piece as done and
already checked against both of the project's existing sample trajectories
[@context-status]. The practical effect is that a bug in the harness's own
run-assembly code (a missing field, a wrong type, a condition string the
validator does not recognize) surfaces immediately as a crash on that one
run, instead of silently producing a trajectory file that the data-evaluation
pipeline downstream would choke on, or worse, silently miscount. The exact
field list and enums the validator checks are owned by
[Trajectory Validator](../evaluation/trajectory-validator), not by this module —
`trajectory.py`'s only obligation is to shape its dict so that validator
accepts it, which is the substance of the
[Schema Is the Contract](../../decisions/schema-is-the-contract) decision.

## Saving and summarizing

`save(traj, out_dir)` writes the finalized dict to
`out_path(out_dir, traj["traj_id"])`, but not directly: it writes to a
`.json.tmp` sibling path first and only then calls `tmp.replace(path)`
[@trajectory-py]. That means a process that crashes mid-write — for example a
Slurm job hitting its wall-clock limit — leaves at most a stray `.tmp` file
behind, never a truncated, half-written record at the real path a later
analysis step might read.

Once a batch of trajectories exists on disk, `summarize(trajs_dir)` loads
every trajectory JSON in a results folder except `manifest.json` (written by
the validator's own manifest step) and runs `drift_indicators` on each one
[@trajectory-py]. `drift_indicators` reconstructs the run's per-step
`(command, returncode)` pairs by walking `messages[]` — pairing each
assistant message's actions with the next tool message's `extra.returncode`
— and from that derives counts of failed commands, repeated-failure streaks,
how many touched files sit outside the task's gold file set, and whether any
gold file was touched at all [@trajectory-py]. `cmd_run` prints this as an
end-of-batch pass rate and drift summary; the module docstring is explicit
that these are quick automatic indicators for the summary table, not labels
[@trajectory-py] [@run-py].

## Where the schema sketch and the real code disagree

CONTEXT.md's own schema sketch lists a `tools` field and a top-level
`candidates_per_step` field as agreed fields, and marks both as still open on
Sakshi's v4 status list [@context-status]. Neither exists in the trajectory
dict `run_one` actually assembles or that `finalize` processes
[@trajectory-py] [@run-py]. The data that `candidates_per_step` was meant to
hold — each step's sampled candidates and their scores, for the rerank
conditions — is not missing from what gets saved; it lives somewhere more
granular, inside each assistant message's own `message["extra"]["rerank"]`
field, attached by [Rollout Loop](rollout-loop)'s `RerankModel` at the moment
the step is decided, rather than as a separate parallel array at the top of
the trajectory. A maintainer reading CONTEXT.md's section 8 schema sketch
looking for a `candidates_per_step` array will not find one in a saved file;
the per-candidate detail is there, just nested per step rather than hoisted to
the top level. The exact field-by-field accounting of what the validator
actually requires versus what CONTEXT.md's sketch names is the subject of
[Trajectory Schema Reference](../../reference/trajectory-schema).
