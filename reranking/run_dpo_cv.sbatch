#!/bin/bash
#SBATCH -J dpo_cv
#SBATCH -p gpu-preempt,gpu-preempt-highvram
#SBATCH --constraint="a40|l40s|a100-40g|a100-80g"
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH --array=0-4
#SBATCH -o %x-%A_%a.out

# 5-fold DPO cross-validation on Sakshi's task folds (one array task per fold).
# Submit from ~/rerank_test after checking out Sakshi's branch in the repo clone:
#   cd $B/proj/repo && git fetch && git checkout reward-model
#   cd ~/rerank_test && sbatch run_dpo_cv.sbatch
# Same recipe as the final adapter (3 epochs, grad-accum 4), so the CV measures the model we actually ship.
# Outputs go to $HOME/dpo_cv/fold_k/ (home, not /work: quota full).
B=/work/pi_hzamani_umass_edu/klho_umass_edu
REPO=${REPO:-$B/proj/repo}
export HF_HOME=$HOME/hf
export HF_HUB_OFFLINE=1
cd "$REPO" || { echo "repo not found: $REPO"; exit 1; }

test -f reward_model/data/annotated_pilot40.jsonl || { echo "missing reward_model/data/annotated_pilot40.jsonl (wrong branch?)"; exit 1; }
test -f reward_model/results/task_folds.json || { echo "missing reward_model/results/task_folds.json"; exit 1; }
echo "fold ${SLURM_ARRAY_TASK_ID} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
$B/envs/train/bin/python -c "import torch; x = torch.ones(16, 16, device='cuda'); print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "CUDA preflight failed on $(hostname): resubmit with --exclude=$(hostname) and report the node to Unity support"; exit 1; }

$B/envs/train/bin/python -m reward_model.dpo_cv train --fold ${SLURM_ARRAY_TASK_ID} \
  --out $HOME/dpo_cv --epochs 3 --grad-accum 4 --seed 0
echo "dpo_cv fold ${SLURM_ARRAY_TASK_ID} exit code: $?"

# After all five folds finish (on a login node, CPU only):
#   cd $B/proj/repo && $B/envs/train/bin/python -m reward_model.dpo_cv summarize --runs $HOME/dpo_cv
