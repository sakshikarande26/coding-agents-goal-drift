#!/bin/bash -l
# Rerank arms on Unity: untrained_rm (random-of-8) and rm_rerank, one GPU and one llama-server per array task.
# Adapted from sandboxing/cook_run.sbatch. Template: the 4 things marked CHECK must be settled before the first run.
#
# Array index ID: shard = ID / 2, arm = ID % 2 (0 = untrained_rm, 1 = rm_rerank). Both arms of a task are
# therefore neighbours in the array, so if time runs out every finished task has both arms.
# With 30 shards (--n-tasks 30; one numpy task is dropped everywhere) the array is 0-59. Everything else the COOK runs needed is passed through "$@", for example
# the flags that select the held-out tasks, the run name and the reward model path.
#
#   cd ~/goal-drift-work/logs
#   GGUF=/path/Qwen3-8B-Q8_0.gguf VENV=~/venvs/reward-model SHARDS=30 \
#     sbatch --array=0-59%8 ~/coding-agents-goal-drift/sandboxing/unity_rerank_run.sbatch --split heldout --n-tasks 30 --seeds 0 --run-name heldout30
#
# Jobs stop at the 2-hour limit or get preempted. Submit the same command again: saved trajectories are skipped.
# To rerun a few array tasks only: sbatch --array=5,6 ...   (keep SHARDS the same).
#
# CHECK 1: llama-server must be the same build as COOK (commit 7fe450e, b1-7fe450e). Set LLAMA_MODULE or LLAMA_SERVER.
# CHECK 2: apptainer must be able to fetch or build the task images on a compute node. If your home quota is tight, export
#          APPTAINER_CACHEDIR and APPTAINER_TMPDIR to a folder with space before sbatch (the environment is passed on).
# CHECK 3: the reward model files and the GGUF must be on Unity (compare sha256 with reward_model/results/checksums.txt).
# CHECK 4: GPU memory: 8 slots x 16k tokens need about 19 GB of KV cache plus 8.7 GB of weights, so one 40 GB or
#          48 GB GPU should be enough (my arithmetic: confirm in the "KV buffer" line of the llama-server log, printed below).
#
#SBATCH --job-name=gd-rerank
#SBATCH -p gpu-preempt,gpu-preempt-highvram
#SBATCH --constraint="a40|l40s|a100-40g|a100-80g"
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH --requeue
#SBATCH --output=%x_%A_%a.log

set -euo pipefail

ID=${SLURM_ARRAY_TASK_ID:?run this as a job array, for example --array=0-59%8}
SHARDS=${SHARDS:-30}
SHARD=$((ID / 2))
case $((ID % 2)) in
    0) CONDITION=untrained_rm ;;
    1) CONDITION=rm_rerank ;;
esac
[ "$SHARD" -lt "$SHARDS" ] || { echo "array index $ID is beyond 2 x SHARDS ($SHARDS): use --array=0-$((2 * SHARDS - 1))"; exit 1; }

REPO=${REPO:-$HOME/coding-agents-goal-drift}
CONFIG=${CONFIG:-$REPO/sandboxing/cook_8b.yaml}   # the same config as the plain and DPO arms
GGUF=${GGUF:?set GGUF=/path/to/Qwen3-8B-Q8_0.gguf}
VENV=${VENV:?set VENV to the root folder of the environment with the harness and torch + peft, for example VENV=$(dirname $(dirname $(which python)))}
LLAMA_SERVER=${LLAMA_SERVER:-llama-server}
CTX=${CTX:-16384}
NP=${NP:-8}
KV=${KV:-f16}
FA=${FA:-off}          # kept as on COOK for parity. Turning it on is the first speed-up if steps are too slow: record it
UBATCH=${UBATCH:-256}  # kept as on COOK (a 1080 Ti memory workaround). Larger values may be faster
PORT=$((20000 + SLURM_JOB_ID % 10000))
LOGS=${LOGS:-$HOME/goal-drift-work/logs}
mkdir -p "$LOGS"

# Preflight: check every input and report all problems at once, with the values that were actually received.
PREFLIGHT_FAIL=0
pf() { echo "PREFLIGHT FAILED: $*"; PREFLIGHT_FAIL=1; }
echo "inputs: REPO=$REPO CONFIG=$CONFIG GGUF=$GGUF VENV=$VENV LLAMA_SERVER=$LLAMA_SERVER"
[ -d "$REPO" ] || pf "REPO is not a folder: '$REPO' (is B set in your shell?)"
[ -f "$CONFIG" ] || pf "CONFIG not found: '$CONFIG'"
[ -f "$GGUF" ] || pf "GGUF not found: '$GGUF'"
[ -d "$VENV/bin" ] || pf "VENV has no bin/ folder: '$VENV'"
prev=""
for arg in "$@"; do
    if [ "$prev" = "--rm-path" ] && [ ! -f "$arg/adapter_model.safetensors" ]; then
        pf "--rm-path has no adapter_model.safetensors: '$arg'"
    fi
    prev="$arg"
done

if [ -n "${LLAMA_MODULE:-}" ]; then module load "$LLAMA_MODULE"; fi
# A llama-server built on Unity needs the CUDA runtime it was linked against (libcudart.so.12) at run time. Set CUDA_MODULE= to skip.
CUDA_MODULE=${CUDA_MODULE-cuda/12.6}
if [ -n "$CUDA_MODULE" ]; then
    module load "$CUDA_MODULE"
    # Some CUDA modules do not put the runtime on LD_LIBRARY_PATH, and libggml-cuda.so needs libcudart.so.12 at run time.
    if command -v nvcc > /dev/null; then
        export LD_LIBRARY_PATH="$(dirname "$(dirname "$(command -v nvcc)")")/lib64:${LD_LIBRARY_PATH:-}"
    fi
fi
if command -v "$LLAMA_SERVER" > /dev/null; then
    echo "--- shared libraries of llama-server (nothing may say 'not found') ---"
    ldd "$(command -v "$LLAMA_SERVER")" | grep -E "not found|libcuda|libcudart|libggml" || true
else
    pf "llama-server not found: LLAMA_SERVER='$LLAMA_SERVER' (set LLAMA_SERVER=/full/path/to/llama-server or LLAMA_MODULE)"
fi
# VENV is the environment's root folder (the parent of its bin/). A venv has bin/activate; a conda environment does not.
if [ -f "$VENV/bin/activate" ]; then
    source "$VENV/bin/activate"
else
    export PATH="$VENV/bin:$PATH"
fi
command -v python > /dev/null && python --version
python -c "import torch, peft, transformers, minisweagent" 2> /dev/null \
    || pf "python ($(command -v python || echo none)) cannot import torch, peft, transformers and minisweagent: wrong environment? VENV='$VENV'"
[ "$PREFLIGHT_FAIL" = 0 ] || { echo "preflight failed: fix the lines above and resubmit"; exit 1; }
# cook_8b.yaml has backend: auto, which picks apptainer on Unity, so udocker is not needed here. Set NEEDS_UDOCKER=1 to force it.
if [ "${NEEDS_UDOCKER:-0}" = 1 ]; then
    export UDOCKER_DIR=${UDOCKER_DIR:-$HOME/goal-drift-work/udocker/${SLURM_JOB_NAME}_shard_$SHARD}
    mkdir -p "$UDOCKER_DIR"
    [ -d "$UDOCKER_DIR/bin" ] || udocker install > /dev/null
fi

echo "array $SLURM_ARRAY_JOB_ID task $ID: shard $SHARD/$SHARDS, condition $CONDITION, host $(hostname)"
"$LLAMA_SERVER" --version 2>&1 | head -3
sha256sum "$GGUF"

SERVER_LOG=$LOGS/llama_${SLURM_JOB_ID}_$ID.log
"$LLAMA_SERVER" -m "$GGUF" --port "$PORT" -ngl 99 -c $((CTX * NP)) -np "$NP" --jinja \
    -ctk "$KV" -ctv "$KV" -fa "$FA" -ub "$UBATCH" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

for _ in $(seq 120); do
    curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
    kill -0 $SERVER_PID 2>/dev/null || { echo "llama-server died:"; tail -30 "$SERVER_LOG"; exit 1; }
    sleep 5
done
curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null || { echo "llama-server not up after 10 min"; exit 1; }
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
grep -iE "kv buffer|KV self size" "$SERVER_LOG" | head -3 || true

cd "$REPO"
export PYTHONUNBUFFERED=1
python -m sandboxing.run run --config "$CONFIG" --server-url "http://127.0.0.1:$PORT/v1" \
    --shard "$SHARD/$SHARDS" --condition "$CONDITION" "$@"
