#!/bin/bash
#SBATCH -J gen_candidates
#SBATCH -p gpu-preempt,gpu-preempt-highvram
#SBATCH --constraint="a40|l40s|a100-40g|a100-80g"
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out

# Submit from ~/rerank_test (holds the patched rerank.py and generate_candidates.py).
B=/work/pi_hzamani_umass_edu/klho_umass_edu
export HF_HOME=$HOME/hf
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
cd "$SLURM_SUBMIT_DIR"

RUNS=$B/proj/repo/results/new_runs/train_rollouts
BP=$B/proj/repo/results/new_runs/pilot30/branch_points_pilot.json
OUT=$SLURM_SUBMIT_DIR/out_pilot30_$SLURM_JOB_ID
export RUNS OUT

# fail before loading the model if the inputs are wrong
test -d "$RUNS" && test -f "$BP" || { echo "missing inputs: RUNS=$RUNS BP=$BP"; exit 1; }
grep -q "branch-points" generate_candidates.py || { echo "generate_candidates.py here is the old version (no --branch-points)"; exit 1; }

nvidia-smi --query-gpu=name,memory.total --format=csv | tee gpu_$SLURM_JOB_ID.txt
hostname
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
$B/envs/serve/bin/python -c "import torch; x = torch.ones(16, 16, device='cuda'); print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "CUDA preflight failed on $(hostname): resubmit with --exclude=$(hostname) and report the node to Unity support"; exit 1; }

# does the env have the harness's real tool schema?
$B/envs/serve/bin/python -c "import json; from minisweagent.models.utils.actions_toolcall import BASH_TOOL; print('BASH_TOOL from minisweagent:', json.dumps(BASH_TOOL))" \
  || echo "WARNING: minisweagent not importable in envs/serve; rerank.py will use its fallback BASH_TOOL"

$B/envs/serve/bin/vllm serve Qwen/Qwen3-8B \
  --served-model-name Qwen/Qwen3-8B \
  --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --port 8000 > vllm_$SLURM_JOB_ID.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT

for i in $(seq 1 120); do
  curl -sf localhost:8000/v1/models > /dev/null && break
  if ! kill -0 $SERVER 2>/dev/null; then
    echo "vLLM died during startup:"; tail -60 vllm_$SLURM_JOB_ID.log; exit 1
  fi
  sleep 5
done
curl -sf localhost:8000/v1/models > /dev/null || { echo "vLLM never came up"; tail -60 vllm_$SLURM_JOB_ID.log; exit 1; }
echo "server up after ~$((i*5)) s"

mkdir -p $OUT
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

# smoke test: first 2 branch points only (outputs are resumable, so the full run skips them)
$B/envs/serve/bin/python - <<EOF
import json
d = json.load(open("$BP")); d["points"] = d["points"][:2]
json.dump(d, open("$OUT/bp_smoke.json", "w"))
EOF
$B/envs/serve/bin/python generate_candidates.py $RUNS --repo-root $B/proj/repo \
  --branch-points $OUT/bp_smoke.json --out $OUT --n 8 --gpu "$GPU" || { echo "smoke test failed"; exit 1; }
test -s $OUT/candidate_sets.jsonl || { echo "smoke test produced no candidate sets"; cat $OUT/skipped.jsonl; exit 1; }
echo "smoke test ok"

# full pilot: all 60 branch points
$B/envs/serve/bin/python generate_candidates.py $RUNS --repo-root $B/proj/repo \
  --branch-points $BP --out $OUT --n 8 --gpu "$GPU"
echo "generate_candidates exit code: $?"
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

echo "--- prefix cache metric names ---"
curl -s localhost:8000/metrics | grep -i prefix_cache | head -20
echo "--- vLLM throughput log lines ---"
grep -i "throughput" vllm_$SLURM_JOB_ID.log | tail -10
