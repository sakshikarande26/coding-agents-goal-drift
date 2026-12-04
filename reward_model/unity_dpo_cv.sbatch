#!/bin/bash
# DPO (Qwen3-8B + LoRA, Khoa's train_dpo.py settings) on the reward model's 5 task folds. One A100 per fold.
#
#   cd <logs folder> && VENV=<env with torch, trl, peft, datasets> sbatch --array=0-4 <repo>/reward_model/unity_dpo_cv.sbatch
#   then, once all 5 folds finished:  python -m reward_model.dpo_cv summarize --runs $OUT
# Each fold trains on 31-33 pairs and scores the 7-9 held-out pairs (~25 min on an A100, like the 36/4 draft run).
# Check partition/constraint names for your Unity account (e.g. `sinfo -o "%P %f"`); override on the command line.
#
#SBATCH --job-name=dpo-cv
#SBATCH --partition=gpu
#SBATCH --constraint=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x_%A_%a.log

set -euo pipefail

REPO=${REPO:-$HOME/coding-agents-goal-drift}
OUT=${OUT:-$HOME/goal-drift-work/dpo_cv}
FOLD=${SLURM_ARRAY_TASK_ID:?submit with --array=0-4}
: "${VENV:?set VENV to the Python env used for train_dpo.py}"

source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd "$REPO"
python -m reward_model.dpo_cv train --fold "$FOLD" --out "$OUT" "$@"
