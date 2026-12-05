---
title: "Task Sampling"
summary: "tasks.py builds a seeded, round-robined, 240-task sample of 10 repos split into train and held-out sets, writes it once to task_list.json, and refuses to ever overwrite it, so no later run can shift which tasks are train versus held out."
topics: [architecture, harness]
sources:
  - id: tasks
    type: file
    path: sandboxing/tasks.py
  - id: task_list
    type: file
    path: sandboxing/task_list.json
  - id: pilot
    type: file
    path: sandboxing/pilot.yaml
---

# Task Sampling

Every arm of this project's experiment — unguided sampling, rule filtering,
reward-model reranking, DPO — has to be compared on the exact same tasks, and
train/held-out contamination would quietly invalidate that comparison. 
`sandboxing/tasks.py` is where that guarantee is built: it samples a fixed
set of R2E-Gym tasks once, splits them into train and held-out inside each
repo, and writes the result to `sandboxing/task_list.json`, a file that is
then treated as frozen. The frozen file in the repository today holds
exactly what the sampler is supposed to produce: 240 tasks across 10 repos
(aiohttp, coveragepy, datalad, numpy, orange3, pandas, pillow, pyramid,
scrapy, tornado), `fixed_seed: 2026`, and a `created_at` timestamp of
`2026-11-17T21:12:43Z` [@task_list].

## Filtering to small fixes

Before any sampling happens, `tasks.py` restricts the R2E-Gym dataset to
"small fixes": `_small_fix()` keeps only rows whose
`num_non_test_files <= cfg.max_non_test_files` and `num_non_test_lines <=
cfg.max_non_test_lines` [@tasks]. `pilot.yaml` sets those to 1 file and 10
lines, with the comment "small fixes only" [@pilot]. This filter runs before
the train/held-out split, so the 240-task pool the sampler draws from is
already restricted to bugs whose gold fix is small enough that pass/fail
grading is a meaningful, low-noise signal, and so that an agent which drifts
into a large, unrelated rewrite stands out clearly against a short reference
diff.

A second, unrelated fix lives in the same module and matters for the same
reason: `is_test_path()` decides whether a file in the gold fix counts as a
test file, and it checks whether a directory *component* of the path (every
segment except the filename) is in `{"tests", "test", "testing",
"r2e_tests"}`, not whether the string `"test"` appears anywhere in the path
[@tasks]. The earlier, substring-based version of this check — recorded in
`CONTEXT.md`'s Track 1 bug table — had skipped any gold-fix file whose path
merely contained the letters "test", for example a module named something
like `latest_utils.py`, silently dropping real non-test files from
`gold_files()` and `gold_edits()`. `Task.gold_files()` and
`Task.gold_edits()` both depend on `is_test_path()` to decide which of the
gold commit's file diffs are the actual fix the smoke test and grading
compare against [@tasks].

## Seeded, round-robined sampling

`sample_task_list(cfg)` does the actual sampling. For each repo it builds a
sorted pool of commit hashes that pass the small-fix filter, requires that
pool to have at least `train_per_repo + heldout_per_repo` entries (raising
`ValueError` naming every repo that falls short), and then draws from a
`random.Random(cfg.fixed_seed)` instance seeded with `2026` [@tasks]
[@pilot]. Sorting the pool before sampling is deliberate — the comment
notes it is so that "dataset order does not matter" — which means the same
`fixed_seed` reproduces the same sample even if the underlying Hugging Face
dataset is re-downloaded in a different row order [@tasks]. For each repo,
`rng.sample()` draws `train_per_repo + heldout_per_repo` task IDs at once
and splits that single draw into a train slice and a held-out slice, rather
than sampling the two sets independently, which is what guarantees a task
can never land in both splits [@tasks]. `pilot.yaml` sets
`train_per_repo: 15` and `heldout_per_repo: 9` with the comment "10 repos x
15 = 150 train tasks" and "10 repos x 9 = 90 held-out tasks" [@pilot], which
is exactly the 150/90 split the frozen `task_list.json` contains today.

Both the train list and the held-out list are then passed through
`_round_robin()`, which groups tasks by repo and interleaves them — repo A's
first task, repo B's first task, repo C's first task, and so on — so that
the first `k` tasks of a split always cover the repos evenly instead of
running through one repo at a time [@tasks]. This is what lets
`n_tasks` (a config override used for small pilots) take "the first N tasks"
and still get a cross-section of repos rather than N tasks from a single
repo.

## Freezing the list

`save_task_list()` writes the sampled dict as formatted JSON to
`cfg.task_list`, but only if that path does not already exist — if it does,
it raises `FileExistsError` with the message that the task list is frozen
and should be deleted by hand "only if no runs were made from it" [@tasks].
This is the project's actual mechanism for the invariant its name implies:
nothing enforces at the filesystem level that no one deletes and
re-samples the file, but every normal code path treats regenerating it as
unsafe once any run depends on it, because re-sampling with the same seed
over a dataset that has since changed, or with different `train_per_repo`
and `heldout_per_repo` values, can silently move tasks between train and
held-out.

`load_tasks(cfg, shard)` is the read side every rollout uses. It loads
`cfg.task_list`, checks that the file's recorded `dataset` and
`dataset_split` match the current config (raising otherwise, so a config
change can't silently read a task list sampled from a different dataset
version), filters to `cfg.split`, truncates to `cfg.n_tasks` if set, and then
shards the remaining IDs with `ids[index::count]` for `--shard i/n` runs
[@tasks]. Because the list order coming out of `sample_task_list()` is
already round-robined, both the `n_tasks` truncation and the `index::count`
sharding preserve that even repo coverage rather than reintroducing a
per-repo bias.

See [Run Lifecycle](run-lifecycle) for how `goal-drift sample` and
`goal-drift run` call into `sample_task_list()`/`save_task_list()` and
`load_tasks()` respectively, and [Grading](grading) for how the smoke test
uses a `Task`'s `expected` answer key and gold files to confirm a task's
image is actually a genuine, isolated bug fix before any rollout runs
against it.
