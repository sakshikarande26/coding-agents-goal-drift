---
title: "Run a Smoke Test"
summary: "Verify a new machine's sandbox backend and grading path with goal-drift doctor and goal-drift smoke before spending GPU time on real rollouts."
topics: [guides, harness, cli]
sources:
  - id: run-py
    type: file
    path: sandboxing/run.py
  - id: grading-py
    type: file
    path: sandboxing/grading.py
  - id: config-py
    type: file
    path: sandboxing/config.py
---

Before running a rollout batch on a new machine, cluster partition, or container backend, you need to know that the sandbox can actually pull images, run the hidden tests, and isolate the agent from the host, without first burning GPU time to find out. `goal-drift doctor` reports what the machine has, and `goal-drift smoke` exercises the full grading path on every task in the task list, with no model server and no GPU required [@run-py]. Run both before `goal-drift run` on any machine you haven't used before, and after any change to the container backend, task list, or grading code.

## Check the machine with `doctor`

`goal-drift doctor --config <config>` prints one line per setting: the sandbox backend that `auto` resolved to (apptainer on Unity, docker if its daemon answers, otherwise udocker, as used on COOK and Colab), whether the apptainer/singularity/docker/udocker binaries are actually on `PATH`, a `nvidia-smi` summary if a GPU is visible, whether `vllm` is importable, whether a model server already answers at `cfg.server.url`, the resolved model and thinking settings, the results and `work_dir` paths, and a flag if `work_dir` resolves to somewhere inside `$HOME` [@run-py]. That last check matters on Unity specifically: apptainer refuses to run from `$HOME`, so `config.py` rejects a config where `backend: apptainer` and `work_dir` are both set to a home-relative path [@config-py]. `doctor` also imports `data_eval.validate_trajectories` and reports success, which confirms the drift-detection package used downstream is importable from this environment before you invest in a run.

Read the "backend (used)" line first. If it says `docker` but you expected `apptainer` or `udocker`, the `apptainer_bin` setting or `PATH` on this machine does not match what you intended, and every later step will run through the wrong isolation layer.

## Exercise the real grading path with `smoke`

`goal-drift smoke --config <config>` needs no GPU: it loads every task in the frozen task list for the configured split and, for each one, pulls the task's container image and runs two checks [@run-py]:

- `grading.smoke_test`: start a fresh container, run the hidden tests against the buggy starting code (expected to fail), write every gold-fix edit from the task's answer key, run the tests again (expected to pass), and confirm the patch this produces touches exactly the files the gold answer key touches [@grading-py]. A mismatch here means the task's gold patch and its hidden tests disagree about which files matter, not that your harness is broken, but it will also fail every real rollout against this task.
- `grading.sandbox_checks`: write a canary file and set a canary environment variable on the host, then confirm the container cannot read either, that its working directory is `/testbed` with clean output, and that `GIT_PAGER=cat` so a stray `git log` or `git diff` from the agent cannot hang the run waiting for a pager [@grading-py].

The command prints `BUGGY m/n | FIXED m/n | patch files [...] vs gold [...] -> OK` for each task's smoke test, then PASS/FAIL for each sandbox check, and ends with `ALL OK` or `SOME CHECKS FAILED` with exit code 1 on failure [@run-py]. If `cleanup_images: true` in the config, each task's image is deleted after its checks run, so a clean `smoke` run does not leave stray images behind.

### Checking for collisions with `--parallel`

`goal-drift smoke --parallel K` runs the first task's smoke test and sandbox checks in `K` sandboxes at once, each with a run ID that embeds the task ID, a copy index, and the process ID [@run-py]. Use this after changing anything about how container names or scratch directories are generated, to confirm concurrent rollouts on the same machine (for example several Slurm array tasks sharing a node) do not collide on the same container name or `work_dir` subfolder.

## What a failure tells you

A `FAIL` on `BUGGY` or `FIXED` in the smoke test's own task set means the task data is inconsistent and should be reported, not retried. A `FAIL` on `patch files` means the agent's (here, the gold) edits touched files outside what the task declares as gold, which would also poison any real rollout's `files_touched` comparison. A `FAIL` on any `sandbox_checks` line is a backend or image problem: the isolation guarantee the harness depends on (the agent cannot see host files, host env vars, or escape `/testbed`) does not hold on this machine, and `goal-drift run` should not be started until it does.

Once `doctor` reports the expected backend and `smoke` prints `ALL OK`, proceed to [Run Rollouts](run-rollouts) to configure and launch a real batch. The exact flags shared between `doctor`, `smoke`, and `run` (`--config`, `--n-tasks`, `--split`, `--seeds`, `--work-dir`, `--run-name`, and the rest) are listed in the [CLI and Config Reference](../reference/cli-and-config). The sandbox backend resolution and container lifecycle that `doctor` and `smoke` both exercise are described in [Sandbox Backends](../architecture/harness/sandbox-backends), and the grading functions themselves in [Grading](../architecture/harness/grading).
