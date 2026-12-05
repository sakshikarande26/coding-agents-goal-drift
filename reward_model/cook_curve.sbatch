#!/bin/bash
# Reward model learning curve on COOK: LoRA RM trained on 25/50/75% of each fold's training pairs, 3 seeds.
# Needs reward_model/results/cv_results.json and task_folds.json from the CV run (the 100% point is read from them).
#
#   cd ~/goal-drift-work/logs && sbatch --exclude=cook033,cook034,cook037 ~/coding-agents-goal-drift/reward_model/cook_curve.sbatch
# Extra arguments go to the script, e.g.:  sbatch ... cook_curve.sbatch --min-gain 0.05
# If the job hits the time limit, submit it again: it resumes from results/learning_curve/partial.json.
# Environment: ~/venvs/reward-model (set VENV=... to use another). Set REPO=... if the branch is elsewhere.
#
#SBATCH --job-name=rm-curve
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:55:00
#SBATCH --output=%x_%j.log

set -euo pipefail

REPO=${REPO:-$HOME/coding-agents-goal-drift}

source "${VENV:-$HOME/venvs/reward-model}/bin/activate"
export PYTHONUNBUFFERED=1
export HF_HOME=${HF_HOME:-$HOME/goal-drift-work/hf}
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

cd "$REPO"
python -m reward_model.learning_curve "$@"
