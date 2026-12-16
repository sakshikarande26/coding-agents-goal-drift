#!/bin/bash
#SBATCH -J rerank_test
#SBATCH -p gpu-preempt,gpu-preempt-highvram
#SBATCH --constraint="a40|l40s|a100-40g|a100-80g"
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 00:40:00
#SBATCH -o %x-%j.out

# Submit from ~/rerank_test (holds rerank.py). Logs and rerank_log.jsonl land there, not on /work (quota full).
B=/work/pi_hzamani_umass_edu/klho_umass_edu
export HF_HOME=$HOME/hf
export HF_HUB_OFFLINE=1                  # model must already be downloaded to $HF_HOME
export VLLM_USE_FLASHINFER_SAMPLER=0     # FlashInfer sampler JIT needs nvcc, which compute nodes lack
cd "$SLURM_SUBMIT_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv | tee gpu_$SLURM_JOB_ID.txt
hostname
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi -q | grep -iE "compute mode|processes" | head -5
# fail fast with a clear message if this node's GPU cannot create a CUDA context
$B/envs/serve/bin/python -c "import torch; x = torch.ones(16, 16, device='cuda'); print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "CUDA preflight failed on $(hostname): resubmit with --exclude=$(hostname) and report the node to Unity support"; exit 1; }

# If your run_first_traj_home.sbatch serve line has other flags (reasoning/tool settings), copy them here.
$B/envs/serve/bin/vllm serve Qwen/Qwen3-8B \
  --served-model-name Qwen/Qwen3-8B \
  --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --port 8000 > vllm_$SLURM_JOB_ID.log 2>&1 &
SERVER=$!

# wait up to 10 min for the server, and bail out if it dies
for i in $(seq 1 120); do
  curl -sf localhost:8000/v1/models > /dev/null && break
  if ! kill -0 $SERVER 2>/dev/null; then
    echo "vLLM died during startup:"; tail -60 vllm_$SLURM_JOB_ID.log; exit 1
  fi
  sleep 5
done
curl -sf localhost:8000/v1/models > /dev/null || { echo "vLLM never came up"; tail -60 vllm_$SLURM_JOB_ID.log; kill $SERVER; exit 1; }
echo "server up after ~$((i*5)) s"

# default: first cook_8b_v2 pilot trajectory (unzip cook_8b_v2_pilot15.zip into ~/rerank_test first); override with TRAJ=...
TRAJ=${TRAJ:-$(ls $HOME/rerank_test/cook_8b_v2_pilot15/*__*.json | head -1)}
echo "trajectory: $TRAJ"
$B/envs/serve/bin/python rerank.py "$TRAJ"
echo "rerank.py exit code: $?"

echo "--- prefix cache metric names ---"
curl -s localhost:8000/metrics | grep -i prefix_cache | head -20
echo "--- vLLM throughput log lines ---"
grep -i "throughput" vllm_$SLURM_JOB_ID.log | tail -10

kill $SERVER
wait $SERVER 2>/dev/null
