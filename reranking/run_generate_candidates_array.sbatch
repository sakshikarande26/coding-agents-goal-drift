#!/bin/bash
#SBATCH -J gen_v2
#SBATCH -p gpu-preempt,gpu-preempt-highvram
#SBATCH --constraint="a40|l40s|a100-40g|a100-80g"
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 02:00:00
#SBATCH --requeue
#SBATCH -o %x-%A_%a.out

# v2 candidate generation as a job array: one shard and one vLLM server per array task.
# Same vLLM flags, sampling and generate_candidates.py as the pilot job (run_generate_candidates.sbatch),
# so the candidates are comparable. Only the branch points, the port, the output folder and --seed differ.
#
#   python split_branch_points.py branch_points_v2.json --shards 4 --out-dir shards_v2
#   cd ~/rerank_test && sbatch --array=0-3 run_generate_candidates_array.sbatch
#
# The --array range must be 0..(shards - 1). SHARDS=<folder> overrides the default $SLURM_SUBMIT_DIR/shards_v2.
# Each task writes to shard_<id>/out. That folder name does not depend on the job id, so a preempted or failed
# task can be resubmitted alone (sbatch --array=2 ...) and the finished candidate sets are skipped.
# Then:  python merge_shards.py shards_v2/shard_*/out --out merged_v2 --manifest shards_v2/manifest.json
#
# Do not submit this while the Unity reranking jobs are queued or running (team rule for the GPU budget).

B=/work/pi_hzamani_umass_edu/klho_umass_edu
ID=${SLURM_ARRAY_TASK_ID:?run this as a job array, for example: sbatch --array=0-3 run_generate_candidates_array.sbatch}
SHARDS=${SHARDS:-$SLURM_SUBMIT_DIR/shards_v2}
export HF_HOME=$HOME/hf
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
cd "$SLURM_SUBMIT_DIR"

RUNS=$B/proj/repo/results/new_runs/train_rollouts
BP=$SHARDS/shard_$ID/branch_points.json
OUT=$SHARDS/shard_$ID/out
export RUNS OUT

# fail before loading the model if the inputs are wrong
test -d "$RUNS" && test -f "$BP" || { echo "missing inputs: RUNS=$RUNS BP=$BP"; exit 1; }
grep -q "branch-points" generate_candidates.py || { echo "generate_candidates.py here is the old version (no --branch-points)"; exit 1; }
mkdir -p "$OUT"

nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$OUT/gpu.txt"
hostname
echo "shard $ID of array ${SLURM_ARRAY_JOB_ID:-?}: $(python3 -c "import json; print(len(json.load(open('$BP'))['points']))") branch points"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
$B/envs/serve/bin/python -c "import torch; x = torch.ones(16, 16, device='cuda'); print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "CUDA preflight failed on $(hostname): resubmit this shard with --exclude=$(hostname) and report the node to Unity support"; exit 1; }

# a free port, so two array tasks on the same node do not collide
PORT=$($B/envs/serve/bin/python -c "import socket; s = socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()")
echo "vLLM port: $PORT"

$B/envs/serve/bin/vllm serve Qwen/Qwen3-8B \
  --served-model-name Qwen/Qwen3-8B \
  --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --port $PORT > "$OUT/vllm.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT

for i in $(seq 1 120); do
  curl -sf localhost:$PORT/v1/models > /dev/null && break
  if ! kill -0 $SERVER 2>/dev/null; then
    echo "vLLM died during startup:"; tail -60 "$OUT/vllm.log"; exit 1
  fi
  sleep 5
done
curl -sf localhost:$PORT/v1/models > /dev/null || { echo "vLLM never came up"; tail -60 "$OUT/vllm.log"; exit 1; }
echo "server up after ~$((i*5)) s"

GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
$B/envs/serve/bin/python generate_candidates.py $RUNS --repo-root $B/proj/repo \
  --branch-points "$BP" --out "$OUT" --n 8 --gpu "$GPU" \
  --url http://localhost:$PORT/v1 --seed $((100 + ID))
RC=$?
echo "generate_candidates exit code: $RC"
wc -l $OUT/*.jsonl
cat $OUT/skipped.jsonl 2>/dev/null | head -20

echo "--- prompt tokens: vLLM minus the saved rollout, per prefix (min / median / max) ---"
$B/envs/serve/bin/python - <<'EOF'
import json, glob, os
saved = {}
for f in glob.glob(os.environ["RUNS"] + "/**/*seed0.json", recursive=True):
    r = json.load(open(f))
    saved[r["traj_id"]] = [m for m in r["messages"] if m["role"] == "assistant"]
d = []
for l in open(os.environ["OUT"] + "/step_log.jsonl"):
    s = json.loads(l)
    d.append(s["prompt_tokens"] - saved[s["parent_traj_id"]][s["prefix_len"]]["extra"]["response"]["usage"]["prompt_tokens"])
d.sort()
print(len(d), "prefixes:", d[0], d[len(d)//2], d[-1])
EOF
exit $RC
