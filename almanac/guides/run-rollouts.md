---
title: "Run Rollouts"
summary: "Configure and launch a goal-drift rollout batch, including starting the model server, sharding across a Slurm array, and resuming after a 2-hour time limit."
topics: [guides, harness, cli, infrastructure]
sources:
  - id: run-py
    type: file
    path: sandboxing/run.py
  - id: cook-run-sbatch
    type: file
    path: sandboxing/cook_run.sbatch
  - id: pilot-yaml
    type: file
    path: sandboxing/pilot.yaml
  - id: cook-8b-yaml
    type: file
    path: sandboxing/cook_8b.yaml
  - id: config-py
    type: file
    path: sandboxing/config.py
  - id: server-py
    type: file
    path: sandboxing/server.py
  - id: tasks-py
    type: file
    path: sandboxing/tasks.py
---

Running rollouts means pointing `goal-drift run` at a config and a model server and letting it work through the frozen task list, one task and seed at a time, saving a trajectory JSON per run. The command is idempotent: a trajectory file that already exists is skipped, which is what lets a two-hour Slurm job die partway through a 150-task batch and be restarted with the exact same command [@run-py]. This guide covers picking a config, starting a batch locally or on COOK's Slurm array, and recovering from a time limit.

## Pick a config

Two configs ship with the repo. `sandboxing/pilot.yaml` is the small, fast setup: Qwen3-4B served by vLLM, `n_tasks: 5`, writing to `results/pilot/` [@pilot-yaml]. `sandboxing/cook_8b.yaml` is the full-batch setup used for real train rollouts: Qwen3-8B served from a GGUF by `llama-server` (the config itself sets `server.start: false` because `cook_run.sbatch` starts that server), `n_tasks: null` meaning all 150 train tasks, writing to `results/new_runs/train_rollouts/` [@cook-8b-yaml]. Both configs point at the same `task_list: sandboxing/task_list.json`, and both carry the same warning: this file is a seeded, frozen sample of train/heldout tasks, and regenerating it after any rollouts exist would silently change which tasks are "train" versus "heldout" for every run already on disk [@pilot-yaml] [@cook-8b-yaml]. `tasks.py` enforces the frozen part at the file level: `save_task_list` refuses to overwrite an existing `task_list.json` [@tasks-py].

Copy one of these files rather than editing it in place if you want different settings, and give the copy its own `run_name` so its output lands in its own `results/<run_name>/` folder [@config-py].

## Launch a batch

`goal-drift run --config <config>` does the following, in order, inside `cmd_run` [@run-py]:

1. Loads the task list for `cfg.split`, trimmed to `cfg.n_tasks` and to whatever shard this invocation owns.
2. Calls `server.start(cfg)`: if a server already answers at `cfg.server.url` it is reused; otherwise, if `server.start` is true, it launches `vllm serve` and polls until it is up or `server.startup_timeout` elapses [@server-py].
3. Pings the model, collects version info (model, served weights, llama.cpp build and LoRA state if applicable), and calls `server.check_arm`, which refuses to start if the condition and the server's actual LoRA state disagree — for example, `condition: dpo` requires the server to have been started with a LoRA adapter, and every other condition requires it not to [@server-py].
4. For each task: skips any seed whose trajectory file already exists at `trajectory.out_path(...)`, pulls the task's image, smoke-tests it, and if the smoke test passes, runs every remaining seed through `run_one` (fresh container, agent loop, grade, save).
5. A broken task image or a crashed run is caught per-task or per-seed and logged, so one bad task does not stop the batch.
6. Prints a pass-rate summary (`resolved / total`, how many runs hit repeated failing commands, how many edited outside the gold files) once the batch finishes.

### Choosing a condition

`--condition` selects which of the four online arms this run is: `unguided` (no reranking), `dpo` (the server must have `--lora` loaded), `untrained_rm` (random pick among `--n-candidates` samples, no trained model), or `rm_rerank` (a trained reward model at `--rm-path` picks among the candidates) [@run-py] [@config-py]. `rm_rerank` additionally requires `rm_path` to point at a folder containing `rm_config.json`, which is what `reward_model/run.py final` produces — see [Compare Reward Model and DPO](compare-reward-model-and-dpo) for how that folder gets built.

### Sharding across a Slurm array

`--shard i/n` (default `"0/1"`) keeps only every n-th task starting at index `i`, validated so `0 <= i < n` [@run-py]. This is how a Slurm array job splits one task list across several array indices, each with its own GPU and its own model server. `tasks.py`'s `load_tasks` applies the shard with simple slicing, `ids[index::count]`, after first trimming to `n_tasks`, so the shard count must stay fixed across resubmissions of a partial array — changing `SHARDS` between submissions would reassign which tasks belong to which shard [@tasks-py].

## Running on COOK with `cook_run.sbatch`

`sandboxing/cook_run.sbatch` is a Slurm array job for COOK's `gtx` partition: one GPU, 4 CPUs, 32G of memory, and a 2-hour time limit per array task [@cook-run-sbatch]. Submit it from the logs folder so Slurm's log files land there:

```bash
cd ~/goal-drift-work/logs
SHARDS=10 sbatch --array=0-9 ~/coding-agents-goal-drift/sandboxing/cook_run.sbatch --n-tasks 10 --seeds 0 1 --run-name cook_8b_pilot   # pilot
sbatch --array=0-19 ~/coding-agents-goal-drift/sandboxing/cook_run.sbatch                                                               # full batch
```

Each array task loads an `llm-r580-llamacpp` module, activates `$VENV` (defaults to `~/venvs/goal-drift`; reranking conditions need `~/venvs/reward-model` instead, since they also need `torch` and `peft`), gives itself a private `UDOCKER_DIR` keyed by job name and shard so concurrent pulls never collide, and starts `llama-server` on the Qwen3-8B Q8 GGUF with `-ngl 99` (full GPU offload) and `--jinja` (needed for Qwen3's tool-calling chat template) [@cook-run-sbatch]. It polls `http://127.0.0.1:$PORT/v1/models` for up to 10 minutes, and if the server dies or never comes up, the job exits with the last 30 lines of the llama-server log. Once the server answers, it runs `python -m sandboxing.run run --config $CONFIG --server-url ... --shard "$SHARD/$SHARDS"` from the checked-out repo (not the installed package), passing through any extra arguments you gave `sbatch` [@cook-run-sbatch].

`NP` (parallel slots) and `LORA` (a DPO adapter path) are the two environment variables you change for the rerank and DPO conditions: `rm_rerank`/`untrained_rm` need `NP` set to at least `--n-candidates` so llama-server has enough slots, and in that case the job needs 4 GPUs (`sbatch --gres=gpu:4`) because llama-server splits layers across all visible GPUs while 8 slots at 16k tokens need about 19 GB of KV cache [@cook-run-sbatch]. `--condition dpo` needs `LORA` pointed at the adapter `.gguf`.

## Recovering from the 2-hour time limit

Because each array task is capped at two hours, a batch of 150 tasks will usually not finish in one submission. The recovery procedure is to resubmit the exact same `sbatch` command: `cmd_run` checks `trajectory.out_path(cfg.trajs_dir, trajectory.make_traj_id(task.task_id, cfg, s)).exists()` for every `(task, seed)` before doing any work, so every trajectory already written to `results/.../train_rollouts/` is skipped and the job picks up wherever it stopped [@run-py]. Do not change `SHARDS` between resubmissions of a partial array — only the shards you are resubmitting need appear in `--array`, for example `sbatch --array=1,11 ...` to redo just shards 1 and 11, and `SHARDS` must still equal the original total so the same task-to-shard assignment holds [@cook-run-sbatch].

If a node has a GPU that is stuck or broken, exclude it rather than letting the array task fail and burn its two-hour slot: `sbatch --exclude=cook033,cook037 ...` [@cook-run-sbatch].

## Verification

A healthy batch ends with the pass-rate summary line from `cmd_run`: `Pass rate: resolved/total`, plus counts of runs with repeated failing commands and runs that edited outside the gold files [@run-py]. A large gap between `resolved` and `total` is a model or sampling problem, not a harness problem, once `goal-drift smoke` (see [Run a Smoke Test](run-a-smoke-test)) has already passed on this task list and machine. The run lifecycle inside `run_one` and `cmd_run` is covered in more depth in [Run Lifecycle](../architecture/harness/run-lifecycle), and how tasks are sampled and sharded in [Task Sampling](../architecture/harness/task-sampling). Every flag mentioned here is listed with its exact type and default in the [CLI and Config Reference](../reference/cli-and-config).
