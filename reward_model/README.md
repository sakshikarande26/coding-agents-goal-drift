# Reward model (method A)

Bradley–Terry reward model trained on the human-labeled pilot pairs, evaluated with task-grouped cross-validation.

## Files

| File | What it does |
|---|---|
| `data.py` | Loads pairs, `format_candidate()` (the one input format for training and reranking), task folds, bootstrap CI |
| `rm.py` | The three models (untrained head, frozen embeddings + logistic regression, LoRA + Bradley–Terry) and `RewardModel.score()` |
| `run.py` | `prepare`, `smoke`, `cv`, `final` commands |
| `dpo_cv.py` | Runs Khoa's DPO (`reranking/train_dpo.py` settings) on the same 5 folds and writes `results/dpo_vs_rm.md` |
| `unity_dpo_cv.sbatch` | One A100 per DPO fold on Unity |
| `cook_rm.sbatch` | Runs smoke → cv → final on one COOK 1080 Ti in under 2 hours |
| `annotations/` | The three human label sheets (no LLM sheet). David's `annotator_id` column was fixed to one value (`annotator_2`); labels unchanged |
| `data/` | `annotated_pilot40.jsonl` (output of `labels_to_pairs.py`), the exact command, per-pair agreement |
| `results/` | `cv_results.json`, `results.md`, `configs_tried.jsonl`, `final_config.json`, `dpo_vs_rm.md`, `dpo_cv_results.json`, `dpo_cv/` |

## Run (from the repo root)

```bash
python -m reward_model.run prepare --items <pilot30 pair_items.jsonl> --dpo-pairs <DPO pairs file>
python -m reward_model.run smoke    # 4 pairs, checks GPU and code path
python -m reward_model.run cv
python -m reward_model.run final --out ~/goal-drift-work/reward_model/final
```

The trained adapter is saved outside the repo. Reranking later:

```python
from reward_model.rm import RewardModel
rm = RewardModel("~/goal-drift-work/reward_model/final")
scores = rm.score(prefix_messages, candidate_messages)
```

## Input format

Task issue (up to 2,000 characters) + the last 3 steps (command + output clipped to 400 characters) + the candidate's command. No model reasoning, matching what we judged when labeling. Up to 2,048 tokens (the longest pilot input is about 1,500, so none is cut); if longer, the start is cut so the candidate command is always kept. Khoa's DPO uses the full history (up to 14,000 tokens) with the candidates' reasoning; this input is shorter by design so a 0.6B model fits on an 11 GB GPU.

## Fixed settings

One configuration, set before any results and not tuned on the eval folds (`rm.CONFIG`): Qwen3-0.6B, LoRA r=16 / alpha=32 / dropout 0.05 (same rank as DPO), lr 1e-4, 2 epochs, 4 pairs per step, fp16 autocast, gradient checkpointing. Logistic regression C=1.0. 5 folds grouped by task (seed 0), LoRA seeds 0, 1, 2. Every run is appended to `results/configs_tried.jsonl`.
