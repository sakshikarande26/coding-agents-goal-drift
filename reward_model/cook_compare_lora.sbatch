#!/bin/bash
# GGUF DPO adapter (llama-server Q8 + --lora) vs the original PEFT adapter (HF fp16), same input token ids.
#   sbatch -p t4 --gres=gpu:3 --mem=64G reward_model/cook_compare_lora.sbatch hf
#   sbatch -p gtx --gres=gpu:1 --exclude=cook[033-034,037] reward_model/cook_compare_lora.sbatch llama
#SBATCH --job-name=lora-compare
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail
REPO=${REPO:-$HOME/rm-repo}
W=$HOME/goal-drift-work/lora_compare
mkdir -p $W && cd $W
export HF_HOME=$HOME/goal-drift-work/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source $HOME/venvs/reward-model/bin/activate
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ "$1" = hf ]; then
    python $REPO/reward_model/compare_lora.py hf --out hf.json
    exit
fi

module load llm-r580-llamacpp/2026.10
PORT=$((21000 + SLURM_JOB_ID % 5000))
llama-server -m $HOME/models/Qwen3-8B-Q8_0.gguf --lora $HOME/goal-drift-work/dpo_final/dpo_final-f16.gguf \
  --port $PORT -ngl 99 -c 8192 -np 1 -fa off -ub 256 > llama_server.log 2>&1 &
PID=$!; trap 'kill $PID 2>/dev/null || true' EXIT
for _ in $(seq 120); do curl -sf localhost:$PORT/v1/models >/dev/null && break; sleep 5; done
curl -s localhost:$PORT/lora-adapters; echo
python $REPO/reward_model/compare_lora.py llama --port $PORT --hf hf.json --out llama.json
python $REPO/reward_model/compare_lora.py report llama.json hf.json | tee report.txt
