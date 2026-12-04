#!/bin/bash
# Reward model on COOK: smoke test, cross-validation, then the final model. One gtx GPU (1080 Ti or TITAN X), about 1 hour.
#
# The 40 training pairs are already in reward_model/data/. Submit from the logs folder:
#   cd ~/goal-drift-work/logs && sbatch --exclude=cook033,cook034,cook037 ~/coding-agents-goal-drift/reward_model/cook_rm.sbatch
# Run only some steps:  sbatch ... cook_rm.sbatch smoke
# Environment: ~/venvs/reward-model, see requirements.txt (set VENV=... to use another).
# Skip cook033, cook034, cook037: CUDA fails to start there (cuInit error 3 / broken GPU, checked 2026-12-03).
# Set REPO=... if the branch is checked out somewhere else (e.g. a git worktree).
#
#SBATCH --job-name=reward-model
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:55:00
#SBATCH --output=%x_%j.log

set -euo pipefail

REPO=${REPO:-$HOME/coding-agents-goal-drift}
OUT=${OUT:-$HOME/goal-drift-work/reward_model}
STEPS=${*:-smoke cv final}

source "${VENV:-$HOME/venvs/reward-model}/bin/activate"   # torch cu126 build: runs on the 1080 Ti (sm_61)
export PYTHONUNBUFFERED=1
export HF_HOME=${HF_HOME:-$HOME/goal-drift-work/hf}
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

cd "$REPO"
for step in $STEPS; do
    case $step in
        smoke) python -m reward_model.run smoke ;;
        cv)    python -m reward_model.run cv ;;
        final) python -m reward_model.run final --out "$OUT/final" ;;
        *)     echo "unknown step: $step"; exit 1 ;;
    esac
done
