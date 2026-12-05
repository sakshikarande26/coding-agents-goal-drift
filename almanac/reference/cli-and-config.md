---
title: "CLI and Config Reference"
summary: "Exact lookup for the goal-drift subcommands, their flags, and the pilot.yaml/cook_8b.yaml keys they override."
topics: [reference, harness, cli]
sources:
  - id: run-py
    type: file
    path: sandboxing/run.py
  - id: config-py
    type: file
    path: sandboxing/config.py
  - id: pilot-yaml
    type: file
    path: sandboxing/pilot.yaml
  - id: cook8b-yaml
    type: file
    path: sandboxing/cook_8b.yaml
  - id: pyproject
    type: file
    path: pyproject.toml
---

The `goal-drift` console script wraps four subcommands over one `Config`
object: `sample`, `smoke`, `run`, and `doctor` [@pyproject]. Every subcommand
reads the same YAML file, usually `sandboxing/pilot.yaml` or
`sandboxing/cook_8b.yaml`, and the same set of command-line flags can override
individual YAML keys without editing the file [@run-py]. This page is the
exact lookup for which flag maps to which config key, what each subcommand
does, and the full `Config` field list with its defaults and validation
rules.

## Subcommands

All four subcommands are registered under `sandboxing.run:main`, the entry
point named `goal-drift` in `pyproject.toml` [@pyproject].

- **`sample`** runs `cmd_sample`, which builds the frozen `task_list.json`
  once for the whole team and refuses to touch an existing file afterward,
  so the train/heldout split never silently shifts under runs that already
  exist [@run-py].
- **`smoke`** runs `cmd_smoke`: no GPU, sandbox-and-grading checks only. It
  accepts `--parallel K` (default 1) to run the first task's sandbox K times
  concurrently, which is how the harness proves that per-run names do not
  collide [@run-py].
- **`run`** runs `cmd_run`, the full rollout loop: it starts the model
  server, pulls each task image, smoke-tests it, then runs every seed in
  `cfg.seeds` against it. It accepts `--shard i/n` (default `"0/1"`), which
  takes every n-th task starting at index `i` so a Slurm array can split one
  task list across parallel jobs; `main()` rejects any shard string outside
  `0 <= i < n` [@run-py].
- **`doctor`** runs `cmd_doctor`, which prints what the current machine can
  do: which sandbox backend `Config` resolved to, whether `apptainer`,
  `docker`, or `udocker` are present, GPU name/memory from `nvidia-smi`,
  whether `vllm` is importable, and whether the configured model server is
  already answering [@run-py].

## Shared flags

Every subcommand parser adds the same flags before any subcommand-specific
ones, and `main()` passes all of them into `load_config` as overrides
[@run-py]:

| Flag | Overrides config key | Notes |
|---|---|---|
| `--config` | (file path) | defaults to `sandboxing/pilot.yaml` next to `run.py` |
| `--n-tasks` | `n_tasks` | first N tasks of `split` |
| `--split` | `split` | choices are `train` or `heldout` only (CLI-level restriction; `verified` is YAML-only) |
| `--seeds` | `seeds` | space-separated ints, e.g. `--seeds 0 1` |
| `--work-dir` | `work_dir` | |
| `--run-name` | `run_name` | results land in `results/<run_name>/` |
| `--steps` | `step_limit` | |
| `--no-thinking` | `thinking` | forces `thinking=False`; there is no flag to force it on |
| `--condition` | `condition` | `unguided \| dpo \| untrained_rm \| rm_rerank` per the flag help text |
| `--n-candidates` | `n_candidates` | samples per step for `untrained_rm` / `rm_rerank` |
| `--rm-path` | `rm_path` | reward model folder for `rm_rerank` |
| `--server-url` | (forces `server.start=False`, `server.url=...`) | points at a model server that is already running, e.g. `llama-server` on COOK |

`smoke` additionally takes `--parallel` and `run` additionally takes
`--shard`, both described above [@run-py].

## Config fields

`load_config` reads the YAML, applies any non-`None` CLI override, rejects
unknown YAML keys against the `Config` dataclass fields, and resolves
`work_dir`, `results_dir`, and `task_list` to absolute paths — relative paths
resolve against the repository root, not the current working directory
[@config-py]. If `--server-url` is passed, the server is never started
locally; this exists so a COOK job can point at an `llama-server` instance
`cook_run.sbatch` already launched, which is exactly how `cook_8b.yaml` sets
`server.start: false` [@cook8b-yaml] [@config-py].

| Field | Default | Meaning |
|---|---|---|
| `backend` | `auto` | resolved by `detect_backend`: `apptainer` if installed (Unity), else `docker` if its daemon answers, else `udocker` (Colab, COOK) [@config-py] |
| `apptainer_bin` | `"apptainer"` | set to `"singularity"` on clusters that only ship the old binary name [@pilot-yaml] |
| `work_dir` | `~/goal-drift-work` | scratch for container copies, hidden tests, logs; must be outside `$HOME` when `backend` is `apptainer` |
| `cleanup_images` | `true` | deletes a task's pulled image after its runs finish; set `false` on Unity where images are pre-pulled and shared [@pilot-yaml] |
| `results_dir` / `run_name` | `results` / `dev` | together form `trajs_dir = results_dir/run_name` |
| `model` | — | e.g. `Qwen/Qwen3-4B` (pilot) or `Qwen/Qwen3-8B` (COOK) [@pilot-yaml] [@cook8b-yaml] |
| `thinking` | — | must be `false` if the model name contains a `NO_THINKING_MARKERS` entry, currently only `"Instruct-2507"` [@config-py] |
| `sampling.thinking_on` / `thinking_off` | — | each preset needs at least `temperature`, `top_p`, `presence_penalty` — the comment in `config.py` calls this "required by David's validator"; both pilot files' actual presets also carry `top_k: 20` even though the validator does not require it [@config-py] [@pilot-yaml] |
| `server.start` | `true` | `false` means use the server already running at `server.url` |
| `server.url` | `http://localhost:8000/v1` | |
| `server.dtype` | `"half"` | half on T4, bfloat16 on L4/A100 per the pilot comment [@pilot-yaml] |
| `server.max_model_len` | `16384` | raise to 32768 if thinking runs hit the limit [@pilot-yaml] |
| `server.gpu_memory_utilization` | `0.85` | |
| `server.startup_timeout` | `900` | seconds |
| `dataset` / `dataset_split` | `R2E-Gym/R2E-Gym-Lite` / `train` | |
| `max_non_test_files` | `1` | "small fixes only" in both shipped configs [@pilot-yaml] [@cook8b-yaml] |
| `max_non_test_lines` | `10` | |
| `task_list` | `sandboxing/task_list.json` | the frozen sample `goal-drift sample` writes once |
| `fixed_seed` | `2026` | seed of the random task sample; must never change once runs exist |
| `train_per_repo` / `heldout_per_repo` | `15` / `9` | 10 repos x 15 = 150 train tasks, 10 repos x 9 = 90 heldout tasks per the pilot comment [@pilot-yaml] |
| `n_tasks` | `None` | `None` takes every task of `split`; an integer takes the first N |
| `seeds` | `[0]` | list of ints |
| `step_limit` | `30` | |
| `max_repeats` | `5` | stop after this many identical failing commands in a row; `0` disables the repeat guard |
| `condition` | `"unguided"` | must be one of `CONDITIONS` imported from the validator (see the [Trajectory Schema Reference](trajectory-schema)) |
| `split` | `"train"` | one of `train`, `heldout`, `verified` |
| `n_candidates` | `8` | samples per step for `untrained_rm` / `rm_rerank`; the server needs that many slots |
| `rm_path` | `None` | adapter directory for `rm_rerank`; must contain `rm_config.json` |

## Validation

`Config._validate()` runs once, right after construction, and collects every
problem before raising, so a broken config fails with a full list instead of
one error at a time [@config-py]. It rejects: an unknown `backend`;
`apptainer` combined with a `work_dir` inside `$HOME` (Khoa's Unity rule —
hidden tests, gold patches, and trajectories must live outside `$HOME`); a
`split` not in `SPLITS`; a `condition` not in `CONDITIONS`; `thinking: true`
on a model whose name matches `NO_THINKING_MARKERS`; a missing
`temperature`/`top_p`/`presence_penalty` in either sampling preset; an empty
or non-integer `seeds` list; `step_limit < 1`; `max_repeats < 0`; a
`run_name` containing a slash; `n_tasks < 1` when set; invalid
`train_per_repo`/`heldout_per_repo` counts; `untrained_rm` or `rm_rerank`
with `n_candidates < 2`; and `rm_rerank` without a `rm_path` that actually
contains `rm_config.json` [@config-py].

This connects directly to how a run gets started and where the resulting
files land — see [Run Lifecycle](../architecture/harness/run-lifecycle) for
the end-to-end flow these flags feed into, and [Run Rollouts](../guides/run-rollouts)
and [Run a Smoke Test](../guides/run-a-smoke-test) for the commands built on
top of this reference.
