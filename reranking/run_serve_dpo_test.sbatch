#!/bin/bash
#SBATCH -J serve_dpo_test
#SBATCH -p gpu-preempt,gpu-preempt-highvram
#SBATCH --constraint="a40|l40s|a100-40g|a100-80g"
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 00:30:00
#SBATCH -o %x-%j.out

# Submit from ~/rerank_test (holds rerank.py, pairs_labeled_draft.jsonl and the dpo_* run folder):
#   sbatch run_serve_dpo_test.sbatch
# Serves the base model plus the DPO LoRA adapter (as model name "dpo") and samples from both on one prefix.
# Never run `vllm serve` on a login node: it needs a GPU.
B=/work/pi_hzamani_umass_edu/klho_umass_edu
export HF_HOME=$HOME/hf
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
cd "$SLURM_SUBMIT_DIR"
ADAPTER=$SLURM_SUBMIT_DIR/dpo_2447648/adapter
ls $ADAPTER || { echo "adapter not found at $ADAPTER"; exit 1; }

nvidia-smi --query-gpu=name,memory.total --format=csv
$B/envs/serve/bin/python -c "import torch; x = torch.ones(16, 16, device='cuda'); print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "CUDA preflight failed on $(hostname): resubmit with --exclude=$(hostname) and report the node to Unity support"; exit 1; }

$B/envs/serve/bin/vllm serve Qwen/Qwen3-8B --served-model-name Qwen/Qwen3-8B \
  --enable-lora --max-lora-rank 16 --lora-modules dpo=$ADAPTER \
  --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 --port 8000 > vllm_$SLURM_JOB_ID.log 2>&1 &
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
curl -s localhost:8000/v1/models | $B/envs/serve/bin/python -c "import sys, json; print('served models:', [m['id'] for m in json.load(sys.stdin)['data']])"

$B/envs/serve/bin/python - <<'EOF'
import json, rerank
p = json.loads(open("pairs_labeled_draft.jsonl").readline())
prefix = rerank.clean_messages(p["prompt_messages"])
print("pair:", p["pair_id"])
print("  chosen  :", rerank.commands_of(p["chosen"]))
print("  rejected:", rerank.commands_of(p["rejected"]))
kw = dict(thinking=True, temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5)
for name in ("Qwen/Qwen3-8B", "dpo"):
    msgs, info = rerank.sample_candidates("http://localhost:8000/v1", name, prefix, 4, **kw)
    print(name, "| finish:", info["finish_reasons"], "| prompt tokens:", info["prompt_tokens"], "| completion tokens:", info["completion_tokens"])
    for m in msgs:
        print("    ", rerank.commands_of(m))
EOF
echo "--- LoRA lines in the vLLM log ---"
grep -iE "lora|adapter" vllm_$SLURM_JOB_ID.log | head -10
