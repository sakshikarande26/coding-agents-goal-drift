#!/bin/bash
#SBATCH -J bench_serve
#SBATCH -p gpu-preempt,gpu-preempt-highvram
#SBATCH --constraint="a40|l40s|a100-40g|a100-80g"
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 01:00:00
#SBATCH -o %x-%j.out

B=/work/pi_hzamani_umass_edu/klho_umass_edu
export HF_HOME=$HOME/hf
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
cd "$SLURM_SUBMIT_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv | tee gpu_$SLURM_JOB_ID.txt
hostname
$B/envs/serve/bin/python -c "import torch; x = torch.ones(16, 16, device='cuda'); print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "CUDA preflight failed on $(hostname)"; exit 1; }

OUT=bench_$SLURM_JOB_ID
mkdir -p $OUT

$B/envs/serve/bin/vllm serve Qwen/Qwen3-8B \
  --served-model-name Qwen/Qwen3-8B \
  --max-model-len 32768 \
  --port 8000 > $OUT/vllm_server.log 2>&1 &
SERVER=$!

for i in $(seq 1 120); do
  curl -sf localhost:8000/v1/models > /dev/null && break
  if ! kill -0 $SERVER 2>/dev/null; then
    echo "vLLM died during startup:"; tail -60 $OUT/vllm_server.log; exit 1
  fi
  sleep 5
done
curl -sf localhost:8000/v1/models > /dev/null || { echo "vLLM never came up"; tail -60 $OUT/vllm_server.log; kill $SERVER; exit 1; }
echo "server up after ~$((i*5)) s"

for RATE in 0.1 0.15 0.2 0.25 0.3; do
  $B/envs/serve/bin/vllm bench serve --backend vllm --model Qwen/Qwen3-8B \
    --base-url http://localhost:8000 \
    --dataset-name random --random-input-len 12000 --random-output-len 256 \
    --num-prompts 40 --num-warmups 3 --request-rate $RATE \
    --percentile-metrics ttft,tpot,e2el --metric-percentiles 50,95,99 \
    --save-result --result-dir $OUT --result-filename rate_${RATE}.json \
    | tee $OUT/rate_${RATE}.txt
done

kill $SERVER
wait $SERVER 2>/dev/null