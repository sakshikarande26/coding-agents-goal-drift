#!/bin/bash
# v2 reward model cross-validation (40 human + 53 v2 pairs). Works on any Slurm GPU cluster: nothing here is
# tied to COOK or Unity. Pick the partition and GPU when you submit, e.g.
#   sbatch --partition=gtx --exclude=cook033,cook034,cook037 reward_model/v2_cv.sbatch      # COOK
#   sbatch --partition=gpu --constraint=a100 reward_model/v2_cv.sbatch                     # Unity
# Without Slurm, run the same lines by hand: bash reward_model/v2_cv.sbatch
#
# Steps (default: v1_plus_v2 final):
#   smoke       4 human + 4 v2 pairs, 1 epoch: checks the GPU and the code path (about 2 min)
#   v1_plus_v2  CV on human + v2 pairs. The v1 tasks keep their v1 folds (reward_model/results/task_folds.json),
#               the v2 tasks are added to the same 5 folds, so the v1 CV results stay the baseline
#               -> reward_model/results/v2/v1_plus_v2/
#   final       final reward model on all 93 pairs (reward_model/data/annotated_v1_v2.jsonl), for reranking
#               -> reward_model/final_v1_v2/ (config copy in reward_model/results/v2/final_config.json)
# Only some steps:  sbatch ... reward_model/v2_cv.sbatch final
#
# Time limit: on a 1080 Ti, v1_plus_v2 takes about 2.5 h and final about 10 min. If the job hits the time limit,
# submit the same command again: each step resumes from partial.json in its output folder and skips what is done.
# To queue the follow-up job straight away:  sbatch --dependency=afterany:<job id> ... reward_model/v2_cv.sbatch
#
# Environment variables (all optional):
#   REPO     repository checkout (default: the folder this script is in, one level up)
#   VENV     Python venv with reward_model/requirements.txt (default: ~/venvs/reward-model)
#   HF_HOME  Hugging Face cache for Qwen3-0.6B (default: Hugging Face's own default)
#   V2_PAIRS v2 pairs file (default: results/v2/merged_v2/pairs_v2.jsonl)
#
#SBATCH --job-name=rm-v2-cv
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:55:00
#SBATCH --output=%x_%j.log

set -euo pipefail

if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -z "${REPO:-}" ]; then
    # Slurm copies the script elsewhere, so find the repo from where the job was submitted
    REPO=$(git -C "$SLURM_SUBMIT_DIR" rev-parse --show-toplevel 2>/dev/null || echo "$SLURM_SUBMIT_DIR")
fi
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
V2_PAIRS=${V2_PAIRS:-results/v2/merged_v2/pairs_v2.jsonl}
STEPS=${*:-v1_plus_v2 final}

VENV=${VENV:-$HOME/venvs/reward-model}
if [ -f "$VENV/bin/activate" ]; then
    source "$VENV/bin/activate"
else
    echo "no venv at $VENV: using $(command -v python)"
fi
export PYTHONUNBUFFERED=1
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

cd "$REPO"
echo "repo $REPO at $(git rev-parse --short HEAD 2>/dev/null || echo "no git") ($(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "-"))"
for step in $STEPS; do
    case $step in
        smoke)      python -m reward_model.run smoke --v2-pairs "$V2_PAIRS" ;;
        v1_plus_v2) python -m reward_model.run cv --v2-pairs "$V2_PAIRS" ;;
        final)      python -m reward_model.run final --pairs reward_model/data/annotated_v1_v2.jsonl \
                        --out reward_model/final_v1_v2 --config-out reward_model/results/v2/final_config.json ;;
        *)          echo "unknown step: $step"; exit 1 ;;
    esac
done
