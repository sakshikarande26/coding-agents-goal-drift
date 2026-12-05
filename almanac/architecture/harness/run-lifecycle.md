---
title: "Run Lifecycle"
summary: "The goal-drift CLI's four subcommands and config.py's Config validation gate every rollout before it starts, and run.py enforces a frozen task list and idempotent resume so reruns never redo finished work or reshuffle which tasks are train versus held out."
topics: [architecture, harness, cli]
sources:
  - id: run
    type: file
    path: sandboxing/run.py
  - id: config
    type: file
    path: sandboxing/config.py
---

# Run Lifecycle

`sandboxing/run.py` is the entrypoint every rollout goes through: its
`main()` defines the `goal-drift` command's four subcommands — `sample`,
`smoke`, `run`, and `doctor` — and all four share the same path into a
validated `Config` before any of their subcommand-specific logic runs
[@run]. This shared gate matters because the four subcommands are not
peers doing unrelated things; they are stages a team member runs in order on
a new machine or before spending GPU time: `doctor` to see what the machine
actually has, `sample` to freeze the task list once, `smoke` to check the
sandbox and grading path with no GPU, and only then `run` for real rollouts.
Routing all of them through one `load_config()` call means a bad setting is
caught at `doctor` or `smoke` time, not partway through a multi-hour `run`.

## Config validation as the gate

`load_config()` in `sandboxing/config.py` reads the YAML file, layers CLI
overrides on top (every override whose value is not `None`, so an
unset `--flag` never clobbers the YAML), rejects any key the `Config`
dataclass does not define, and resolves `backend: auto` to a concrete
backend before constructing the `Config` object [@config]. It also resolves
`work_dir`, `results_dir`, and `task_list` to absolute paths, relative ones
anchored at the repository root rather than the current working directory,
so the same config behaves the same way regardless of where `goal-drift` is
invoked from [@config]. Construction then runs `_validate()`, which collects
every problem into one `ConfigError` rather than failing on the first one
[@config]. Several of its checks exist specifically because other parts of
the system depend on them holding:

- `backend == "apptainer"` with a `work_dir` inside `$HOME` is rejected,
  because Khoa's Unity rule is that hidden tests, gold patches, and
  trajectories must live outside `$HOME` when apptainer is in use
  [@config].
- `split` and `condition` are checked against `SPLITS` and `CONDITIONS`
  imported directly from `data_eval.validate_trajectories` — "David's
  validator is the contract: take the allowed values from it, never copy
  them," as the module's own comment puts it [@config]. This is the same
  one-directional dependency the project relies on across the harness and
  evaluation packages: the harness's config cannot drift out of sync with
  what the evaluation package will actually accept.
- `sampling.thinking_on` and `sampling.thinking_off` must each supply
  `temperature`, `top_p`, and `presence_penalty`, again because David's
  validator requires those fields on every saved trajectory [@config].
- `condition == "rm_rerank"` requires `rm_path` to point at a folder that
  actually contains an `rm_config.json`, so a reranking run cannot start
  against a reward model that was never finished training [@config].

## The four subcommands

`cmd_sample()` calls `tasks.sample_task_list()` and `tasks.save_task_list()`
to build the frozen task list described in
[Task Sampling](task-sampling); it is meant to run once for the whole team,
and `save_task_list()` refuses to overwrite an existing file. `cmd_smoke()`
needs no GPU: for each task in the current split it pulls the task's image,
runs `grading.smoke_test()` and `grading.sandbox_checks()` inside a fresh
`Sandbox`, and — with `--parallel K` — runs the first task's checks in `K`
sandboxes at once specifically to prove that per-run container names and
directories do not collide [@run]. `cmd_doctor()` prints which backend will
actually be used, whether apptainer/docker/udocker/vllm are present, GPU
info, whether the model server is already up, and whether
`data_eval.validate_trajectories` imports cleanly, so a maintainer can
diagnose a new machine in one command [@run]. `cmd_run()` is the real
rollout path: it loads the task list for the configured split and shard,
starts (or connects to) the model server, and for each task runs a smoke
test before trusting it, then calls `run_one()` once per seed [@run].

## Idempotent resume and sharding

`cmd_run()` decides which seeds still need work with one line: it keeps only
the seeds in `cfg.seeds` for which
`trajectory.out_path(cfg.trajs_dir, trajectory.make_traj_id(task.task_id,
cfg, s)).exists()` is false, and prints "All seeds already saved, skipping"
and moves on when none remain [@run]. Because `run_one()` saves a trajectory
only after a full task-and-seed rollout finishes, this check is what makes
reruns safe: restarting a `goal-drift run` after a crash, a Slurm time limit,
or a manual stop never redoes finished work and never overwrites a saved
trajectory. `--shard i/n` extends the same idea to parallel jobs: `main()`
parses it into an `(index, count)` pair, and `tasks.load_tasks()` keeps only
every `n`-th task starting at `i` from the (always-frozen) task list order,
so a Slurm array can split one task list across many jobs without any job
needing to know what the others are doing [@run].

`run_one()` itself is the per-task-per-seed worker underneath `cmd_run()`:
it builds a fresh `Sandbox` (see [Sandbox Backends](sandbox-backends)),
hides the held-out tests, builds and runs the agent, restores the tests,
grades the result, and only then calls `trajectory.finalize()` and
`trajectory.save()` [@run]. A broken task image or a crashed run inside the
loop is caught and logged per task rather than aborting the whole job, so
one bad image never stops the rest of a batch [@run].

See [Task Sampling](task-sampling) for how the frozen task list that `run`
and `smoke` both read is built and locked, [Rollout Loop](rollout-loop) for
what happens inside `make_agent(...).run(...)` once `run_one()` calls it,
and [CLI and Config Reference](../../reference/cli-and-config) for the exact
flags and config keys each subcommand accepts.
