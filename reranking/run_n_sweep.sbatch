#!/bin/bash
#SBATCH -J n_sweep
#SBATCH -p gpu-preempt,gpu-preempt-highvram
#SBATCH --constraint="a40|l40s|a100-40g|a100-80g"
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out

# Submit from ~/rerank_test (holds rerank.py, generate_candidates.py, n_sweep.py, summarize_sweep.py).
# Runs the sweep with prefix caching on, restarts the server with caching off, runs it again, then summarizes.
# Both arms run on the same node inside this one job. Outputs go to home, not /work (quota full).
# 2 repeats so it fits a 2 h limit (~35 min per arm); add --repeats 3 later and only the missing sequences run.
# Prefill-only run (measures what caching saves, no decode noise): NS="1 8" REPEATS=3 MAXTOK=1 sbatch -t 01:00:00 --constraint=l40s run_n_sweep.sbatch
# Fewer N values: NS="1 8" REPEATS=3 sbatch -t 02:00:00 --constraint=l40s run_n_sweep.sbatch
# Resume after a timeout: OUT=<existing sweep_<jobid> folder> REPEATS=3 ARMS=cache_off sbatch run_n_sweep.sbatch
# (finished sequences are skipped; only the missing ones run).
B=/work/pi_hzamani_umass_edu/klho_umass_edu
export HF_HOME=$HOME/hf
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
cd "$SLURM_SUBMIT_DIR"
OUT=${OUT:-$SLURM_SUBMIT_DIR/sweep_$SLURM_JOB_ID}   # set OUT=<old folder> to resume an earlier sweep
mkdir -p "$OUT"

nvidia-smi --query-gpu=name,memory.total --format=csv | tee $OUT/gpu.txt
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
hostname
$B/envs/serve/bin/python -c "import torch; x = torch.ones(16, 16, device='cuda'); print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "CUDA preflight failed on $(hostname): resubmit with --exclude=$(hostname) and report the node to Unity support"; exit 1; }

start_server() {   # $1 = arm name, $2 = extra vllm flags
  $B/envs/serve/bin/vllm serve Qwen/Qwen3-8B \
    --served-model-name Qwen/Qwen3-8B \
    --max-model-len 32768 \
    --enable-auto-tool-choice --tool-call-parser hermes \
    --reasoning-parser qwen3 \
    --port 8000 $2 > $OUT/vllm_$1.log 2>&1 &
  SERVER=$!
  for i in $(seq 1 120); do
    curl -sf localhost:8000/v1/models > /dev/null && { echo "[$1] server up after ~$((i*5)) s"; return 0; }
    if ! kill -0 $SERVER 2>/dev/null; then echo "[$1] vLLM died during startup:"; tail -60 $OUT/vllm_$1.log; return 1; fi
    sleep 5
  done
  echo "[$1] vLLM never came up"; tail -60 $OUT/vllm_$1.log; kill $SERVER; return 1
}
stop_server() { kill $SERVER; wait $SERVER 2>/dev/null; sleep 15; }

run_arm() {        # $1 = arm name, $2 = extra vllm flags
  start_server "$1" "$2" || exit 1
  $B/envs/serve/bin/python n_sweep.py $HOME/rerank_test/cook_8b_v2_pilot15 \
    --arm "$1" --out $OUT --n-trajs 2 --repeats ${REPEATS:-2} --ns ${NS:-1 2 4 8 16} ${MAXTOK:+--max-tokens $MAXTOK} --steps 6 --gpu "$GPU"
  echo "[$1] n_sweep exit code: $?"
  stop_server
}

for ARM in ${ARMS:-cache_on cache_off}; do      # e.g. ARMS=cache_off to rerun only one arm
  case $ARM in
    cache_on)  run_arm cache_on  "" ;;
    cache_off) run_arm cache_off "--no-enable-prefix-caching" ;;
  esac
done

$B/envs/serve/bin/python summarize_sweep.py $OUT/sweep_cache_on.jsonl $OUT/sweep_cache_off.jsonl | tee $OUT/summary.txt
