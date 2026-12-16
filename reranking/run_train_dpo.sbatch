#!/bin/bash
#SBATCH -J dpo_lora
#SBATCH -p gpu-preempt,gpu-preempt-highvram
#SBATCH --constraint="a40|l40s|a100-40g|a100-80g"
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o %x-%j.out

# Smoke test (random winners, pipeline check, ~20-30 min incl. model load):
#   TRAIN_ARGS="--smoke-items out_pilot_2028624/pair_items.jsonl --max-steps 6 --eval-frac 0.2" sbatch run_train_dpo.sbatch
# Real run (override the time limit; ~10-15 s per pair per epoch, so 200 pairs x 3 epochs is about 2 h):
#   TRAIN_ARGS="--pairs pairs_labeled.jsonl" sbatch -t 03:00:00 run_train_dpo.sbatch
# Submit from ~/rerank_test (holds rerank.py and train_dpo.py). Outputs go to home, not /work (quota full).
B=/work/pi_hzamani_umass_edu/klho_umass_edu
export HF_HOME=$HOME/hf
export HF_HUB_OFFLINE=1
cd "$SLURM_SUBMIT_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv | tee gpu_$SLURM_JOB_ID.txt
hostname
$B/envs/train/bin/python -c "import torch; x = torch.ones(16, 16, device='cuda'); print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "CUDA preflight failed on $(hostname): resubmit with --exclude=$(hostname) and report the node to Unity support"; exit 1; }
$B/envs/train/bin/python -c "import trl, peft, transformers, torch; print('trl', trl.__version__, 'peft', peft.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__)"

$B/envs/train/bin/python train_dpo.py $TRAIN_ARGS --out $SLURM_SUBMIT_DIR/dpo_$SLURM_JOB_ID
echo "train_dpo exit code: $?"
