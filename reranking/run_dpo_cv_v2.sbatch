#!/bin/bash
#SBATCH -J dpo_cv_v2
#SBATCH -p gpu-preempt,gpu-preempt-highvram
#SBATCH --constraint="a40|l40s|a100-40g|a100-80g"
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --array=0-4
#SBATCH -o %x-%A_%a.out

# 5-fold DPO cross-validation on the combined v1+v2 pairs (one array task per fold).
# Needs Sakshi's combined annotated pairs file and the matching combined task folds file
# (absolute paths, both on the branch checked out in the repo clone):
#   cd $B/proj/repo && git fetch && git checkout <her-v2-branch>
#   cd ~/rerank_test
#   PAIRS=/abs/path/combined_pairs.jsonl FOLDS=/abs/path/combined_task_folds.json sbatch --test-only run_dpo_cv_v2.sbatch
#   PAIRS=... FOLDS=... sbatch run_dpo_cv_v2.sbatch
# Same recipe as the v1 CV (3 epochs, grad-accum 4, seed 0) so the two results are comparable.
# Outputs go to $HOME/dpo_cv_v2/fold_k/ (separate from the v1 results in $HOME/dpo_cv).
# --array=0-4 assumes the folds file has 5 folds; change it if it does not.
PAIRS=${PAIRS:?set PAIRS to the absolute path of the combined pairs jsonl}
FOLDS=${FOLDS:?set FOLDS to the absolute path of the combined task folds json}
B=/work/pi_hzamani_umass_edu/klho_umass_edu
REPO=${REPO:-$B/proj/repo}
OUT=${OUT:-$HOME/dpo_cv_v2}
export HF_HOME=$HOME/hf
export HF_HUB_OFFLINE=1
cd "$REPO" || { echo "repo not found: $REPO"; exit 1; }

test -f "$PAIRS" || { echo "missing pairs file: $PAIRS"; exit 1; }
test -f "$FOLDS" || { echo "missing folds file: $FOLDS"; exit 1; }
echo "fold ${SLURM_ARRAY_TASK_ID} on $(hostname)"
echo "pairs: $PAIRS"
echo "folds: $FOLDS"
echo "out: $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv
$B/envs/train/bin/python -c "import torch; x = torch.ones(16, 16, device='cuda'); print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "CUDA preflight failed on $(hostname): resubmit with --exclude=$(hostname) and report the node to Unity support"; exit 1; }

$B/envs/train/bin/python -m reward_model.dpo_cv train --fold ${SLURM_ARRAY_TASK_ID} \
  --pairs "$PAIRS" --folds "$FOLDS" \
  --out "$OUT" --epochs 3 --grad-accum 4 --seed 0
echo "dpo_cv fold ${SLURM_ARRAY_TASK_ID} exit code: $?"

# After all five folds finish (on a login node, CPU only). Read the notes below first:
#   cd $B/proj/repo && $B/envs/train/bin/python -m reward_model.dpo_cv summarize --runs $OUT --pairs "$PAIRS" --folds "$FOLDS"
# summarize compares against results/cv_results.json (the reward model CV) and writes
# results/dpo_cv_results.json inside the repo, so back up the v1 versions before running it.
