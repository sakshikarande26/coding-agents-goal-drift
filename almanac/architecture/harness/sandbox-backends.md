---
title: "Sandbox Backends"
summary: "The Sandbox class gives every rollout a writable per-run container built from a shared pristine image copy, across three interchangeable backends chosen by backend: auto, with a git write-tree snapshot that keeps the agent's diff free of the image's own setup edits."
topics: [architecture, harness, sandboxing]
sources:
  - id: sandbox
    type: file
    path: sandboxing/sandbox.py
  - id: config
    type: file
    path: sandboxing/config.py
  - id: context
    type: file
    path: CONTEXT.md
---

# Sandbox Backends

Every rollout needs an isolated, writable copy of an R2E-Gym task's Docker
image, because the agent is going to run arbitrary shell commands inside it
and the harness needs that container's filesystem to be disposable and
exclusive to one run. The `Sandbox` class in `sandboxing/sandbox.py` is that
container, abstracted over three backends — apptainer, docker, and udocker —
so the rest of the harness (grading, the agent loop, task sampling) never
has to know which one is actually running [@sandbox]. One `Sandbox` object
corresponds to exactly one run, identified by a `run_id`, and gets its own
container name (`r2e_<run_id>`) and its own folder under
`<work_dir>/runs/<run_id>/`, so several runs can proceed at once without
colliding [@sandbox].

## Choosing a backend

`backend: auto` in the config does not probe all three backends blindly.
`detect_backend()` in `sandboxing/config.py` picks apptainer first if the
binary exists, because that is what Unity provides; otherwise it checks
whether `docker_works()` — `docker info` succeeding within a 20-second
timeout — reports a live daemon; and only then does it fall back to udocker,
which is what Colab and the CICS COOK cluster get [@config]. This order
deliberately skips COOK's own `singularity` binary even though it is present
there, because singularity on COOK cannot load Docker images [@config]. The
CONTEXT.md bug and infra notes confirm this is grounded in an actual
cluster limitation, not just defensive code: udocker runs R2E images on COOK
without root, while singularity on the same cluster fails with an
`/etc/hosts` permission error against Docker images [@context]. The resolved
backend also constrains other config fields: apptainer is Khoa's Unity path,
and the config rejects a `work_dir` inside `$HOME` when the backend is
apptainer, because hidden tests, gold patches, and trajectories must live
outside `$HOME` on Unity [@config].

## One exec wrapper per backend

`Sandbox.command()` builds the host-side shell command that runs a given
command inside the container, and its shape depends entirely on the backend.
For udocker it is `udocker run --nobanner --workdir=... <name> /bin/bash -lc
...` (with `--allow-root` added automatically when the harness itself is
running as root, which is how Colab runs). For docker it is a plain `docker
exec -w ... -e GIT_PAGER=cat <name> /bin/bash -lc ...`. For apptainer it
implements four requirements Khoa set for the Unity wrapper: `--pwd /testbed`
so the agent never sees a chdir warning in its observations, `--silent` to
suppress apptainer's own diagnostic noise, `--containall` so the container
cannot see the host's `$HOME`, `/tmp`, or environment variables such as
`HF_TOKEN`, and `GIT_PAGER=cat` so git never blocks on a pager waiting for a
keypress [@sandbox]. Every command the agent issues is run through this
wrapper, which is also where `AGENT_ENV` prepends `export GIT_PAGER=cat
PAGER=cat;` as a second line of defense against git hanging the run
[@sandbox].

## Building a fresh container from a shared pristine copy

`fresh()` is what `run_one` calls before handing a container to the agent.
It behaves differently per backend, but apptainer's path is the clearest
illustration of the general idea: building a usable sandbox directory from a
`.sif` image is slow (`apptainer build --sandbox`), so the harness builds that
unpacked copy only once per image and treats it as a shared, read-only
"pristine" copy under `<work_dir>/pristine/<image>`. Every run after the
first just does `cp -a` from that pristine copy into its own run directory
instead of rebuilding from the `.sif` [@sandbox]. Because several rollouts
can start at nearly the same time and all discover the same image is
missing, the build happens under a temporary name first and is only renamed
into the shared pristine path afterward; if two runs race, the loser's
`rename` fails with `OSError` and it just deletes its own temp copy and reuses
the winner's [@sandbox]. Docker and udocker skip the pristine-copy step
because those backends already give each `docker run`/`udocker create` its
own container state without an explicit unpack step [@sandbox].

## The git write-tree snapshot fix

After the container exists, `fresh()` runs `git add -A ...; git write-tree`
inside it and stores the resulting tree hash as `self.base` [@sandbox]. This
line exists because of a bug recorded in CONTEXT.md's Track 1 bug table: the
agent's final patch was including R2E-Gym's own setup edits, because the
image's working tree on disk does not actually match `git HEAD` — the image
bakes in some uncommitted state from however it was built. Diffing the
agent's changes against `HEAD` therefore picked up changes the agent never
made. The fix is to snapshot the container's actual starting tree with `git
write-tree` immediately after the container is created, before the agent
touches anything, and diff against that snapshot instead of `HEAD` when the
patch is extracted [@context]. `self.base` is exactly that snapshot, and
`fresh()` verifies it looks like a real 40-character git hash before
trusting it, raising `RuntimeError` otherwise [@sandbox].

## Hiding tests and tearing down

`hide_tests()` moves the two directories in `TEST_DIRS`
(`r2e_tests` and `testbed/r2e_tests`) out of the container into a
per-run `hidden_dir` on the host before the agent starts, and
`restore_tests()` moves them back afterward so grading can run the real
tests against whatever the agent produced [@sandbox]. `cleanup()` removes
only this run's container and run directory, leaving the shared pristine
copy and `.sif` alone, and `remove_image()` goes one step further by
deleting the unpacked pristine copy too (but keeping the `.sif`, since
pulling one from the registry again is slow) [@sandbox].

See [Run Lifecycle](run-lifecycle) for how `run_one` sequences `fresh()`,
`hide_tests()`, the agent, `restore_tests()`, and `cleanup()` around one
rollout, and [Grading](grading) for how the smoke test and sandbox isolation
checks use a `Sandbox` before any real rollout is trusted. The decision to
run R2E-Gym's Docker images without Docker itself, and the resulting
untested Docker code path, is recorded in
[Sandbox Backend Choice](../../decisions/sandbox-backend-choice).
