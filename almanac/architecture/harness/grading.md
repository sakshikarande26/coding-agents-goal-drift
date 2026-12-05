---
title: "Grading"
summary: "sandboxing/grading.py runs the hidden test suite, scores it against the per-task answer key, and runs a smoke test and a sandbox-isolation check before any task is trusted for a real rollout."
topics: [architecture, harness, sandboxing]
sources:
  - id: grading-py
    type: file
    path: sandboxing/grading.py
  - id: sandbox-py
    type: file
    path: sandboxing/sandbox.py
  - id: tasks-py
    type: file
    path: sandboxing/tasks.py
  - id: run-py
    type: file
    path: sandboxing/run.py
  - id: context-findings
    type: file
    path: CONTEXT.md
---

`sandboxing/grading.py` answers two separate questions that the rollout harness
needs answered before it will spend GPU time on a task: does this R2E-Gym task
actually describe one genuine, isolated bug (the smoke test), and can the
container the agent runs in actually be trusted not to leak the host machine
into the agent's view (the sandbox checks) [@grading-py]. Both checks run
against the [Sandbox Backends](sandbox-backends) abstraction, and both are
meant to run before a GPU rollout, not after — `goal-drift smoke` runs them with
no model server involved at all, and `goal-drift run` runs the smoke test again
per task immediately before the first seed [@run-py].

## Running and scoring the hidden test suite

Every task ships a hidden `r2e_tests` directory that is copied into the
container's working directory the first time tests run, then reused for
later runs so repeated calls do not re-copy it: `run_tests` runs
`bash run_tests.sh` after ensuring `r2e_tests` exists [@grading-py]. The output
is plain pytest-style text, and `parse_results` has to handle two different
line shapes that pytest's own output and R2E's recorded answer keys use: a
status word followed by the test name (`PASSED path::test`), or a test name
followed by the status word, with ANSI color codes stripped first because some
images print colored output and some stored answer keys contain it
[@grading-py].

`grade(output, expected)` is the actual scoring function. It normalizes `::`
to `.` in both the live results and the expected dict so names from different
pytest invocations line up, then matches each expected test by checking
whether any result name *ends with* that expected name — a suffix match rather
than an exact one, because the hidden test file's path prefix is not always
identical across invocations [@grading-py]. A test missing from the live
output entirely is scored as `"missing"`, which will mismatch anything in the
answer key other than a key that itself expects `"missing"`
[@grading-py]. `grade` returns `(matched_count, mismatches)`; `run_one` in
`sandboxing/run.py` uses `matched_count` directly as the task's resolved/not
pair for the saved trajectory [@run-py].

## The smoke test: proving the bug and the fix are real

`smoke_test(sb, task)` is the check that a task is a genuine, isolated bug fix
before any agent ever sees it. It gets a fresh container (`sb.fresh()`,
which snapshots the working tree with `git write-tree` into `sb.base`
[@sandbox-py]), runs the hidden tests once against the untouched buggy code,
then writes every file in the task's gold fix (`task.gold_edits()`, loaded
from the stored answer key [@tasks-py]) directly into the container with
`sb.write_file` and runs the tests again [@grading-py]. It also takes the
resulting patch with `get_patch`, which does `git add -A <PATHSPEC>` followed
by `git diff --cached <sb.base>` — diffed against the snapshot taken at
container creation, not against `HEAD`, which matters because the R2E-Gym
image's own working tree differs from `HEAD` and diffing against `HEAD` would
have shown R2E's setup edits as if the agent made them [@grading-py]. That
snapshot-diff fix is documented as one of the bugs found early in the harness's
development [@context-findings].

`smoke_test` passes (`ok: True`) only when three conditions all hold:
the fixed-code run matches every expected test, the buggy-code run matches
fewer than the full count (so the bug is actually present and actually causes
a failure, not a no-op), and the patch's touched files are exactly the task's
gold files — no more, no fewer [@grading-py]. That third condition is what
rules out a "fix" that happens to also touch unrelated files, since the smoke
test is applying the known-correct gold patch, not the agent's own edits.
CONTEXT.md's findings describe this as the mechanism that first established
"the sandbox and grading are correct on both backends," reporting an aiohttp
task (`fca11627`) going from 13/14 tests passing on the buggy code to 14/14 on
the gold fix on both the udocker and apptainer backends [@context-findings].

## Sandbox checks: proving the container cannot see the host

`sandbox_checks(sb)` answers a different question: not whether the task is
well-formed, but whether the container the agent will run inside actually
isolates it from the machine running the harness. It gets a fresh container,
then plants two kinds of host-side bait: a canary file written to
`sb.hidden_dir` on the host filesystem, and a host environment variable
`CANARY_TOKEN` [@grading-py]. It then checks four things inside the container:
that `pwd` reports a clean `/testbed` with no extra chdir warnings in the
output, that the container cannot read the host canary file's contents, that
the container does not see the host `CANARY_TOKEN` variable, and that `git`
does not try to open an interactive pager (`$GIT_PAGER` is `cat`)
[@grading-py]. Each of these checks exists because it verifies, at runtime,
one of the container-launch flags the Unity apptainer wrapper is supposed to
set — `--pwd /testbed`, `--containall` to block host `$HOME`/`/tmp`/env vars,
and `GIT_PAGER=cat` — rather than just trusting that the flags were passed
correctly [@context-findings]. If the container ever leaked the host's
environment or filesystem, an agent could read secrets or credentials that
have nothing to do with the task it was given — a different failure mode from
goal drift inside the task, but one that would make any trajectory collected
on that machine untrustworthy.

Both checks run per task, and both must pass before `goal-drift run` will use a
task for a real rollout: `cmd_run` in `sandboxing/run.py` calls `smoke_test`
for every task and skips the task entirely if it is not `ok`, logging it in
the batch's `skipped` list rather than failing the whole run [@run-py].
[Run a Smoke Test](../../guides/run-a-smoke-test) walks through invoking
`goal-drift smoke` directly, and [Task Sampling](task-sampling) explains how the
`task_list.json` these checks run against was built and frozen in the first
place.
