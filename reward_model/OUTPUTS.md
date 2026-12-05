# Outputs of the `reward-model` branch

What this branch produced, where each output lives, and what it is for.

## 1. Training data

| Output | Where | What |
|---|---|---|
| 40 human pairs | `reward_model/data/annotated_pilot40.jsonl` | Majority-vote pairs from the 3 human sheets. Same file DPO trains on |
| Agreement per pair | `reward_model/data/pair_agreement.csv` | 34 unanimous (3-0), 6 majority (2-1) |
| Label sheets | `reward_model/annotations/` | Sakshi, David, Khoa (no LLM labels) |

## 2. Reward model (offline)

5 folds split by task, Qwen3-0.6B, 3 seeds. Run on COOK (59 min).

| Model | Accuracy | 95% CI |
|---|---|---|
| Untrained | 50.0% | 33–66% |
| Frozen embeddings + logistic regression | 50.0% | 36–63% |
| **LoRA reward model** | **60.8%** | 49–72% |
| LoRA, unanimous pairs only | 58.3% | 46–70% |

- Beats both baselines by about 11 points, but the CI still includes 50% (40 pairs is small).
- Scoring cost: 280 ms per candidate, so reranking with N=8 adds about 2.2 s per step.

| Output | Where |
|---|---|
| Results table + notes | `reward_model/results/README.md`, `results.md` |
| All numbers, per-pair margins | `reward_model/results/cv_results.json` |
| Task folds (shared with DPO) | `reward_model/results/task_folds.json` |
| Every run's settings | `reward_model/results/configs_tried.jsonl` |
| Final model (all 40 pairs) | `reward_model/final/` (also on COOK: `~/goal-drift-work/reward_model/final/`) |

## 3. DPO adapter for the online test

Khoa's final adapter (job 2699851), trained on all 40 pairs: 3 epochs, lr 2e-5, beta 0.1, LoRA r=16, no eval split. Converted so it runs on the same engine as every other arm.

| Output | Where |
|---|---|
| Original adapter (fp32, 175 MB) | COOK: `~/goal-drift-work/dpo_final/adapter_model.safetensors` |
| GGUF adapter (f16, 87 MB) | COOK: `~/goal-drift-work/dpo_final/dpo_final-f16.gguf` |

Checksums are in `results/checksums.txt`. Each DPO run records `lora_adapter_sha256` and `lora_gguf_sha256` for the files the server actually loaded.

An earlier conversion used Khoa's 36-pair draft (job 2447648) by mistake. It is kept in `~/goal-drift-work/dpo_draft36/` and was never used for a run. The on/off log-prob check (adapter on vs off changes log-probs) passes for any trained adapter, so it can't catch this kind of mix-up. The checksums are the real check.

## 4. DPO vs reward model on the same folds

Khoa ran DPO (Qwen3-8B + LoRA, his training settings, revision `b968826d`) on the reward model's 5 folds.

| Method | Accuracy | 95% CI |
|---|---|---|
| LoRA reward model | 60.8% | 49–72% |
| DPO | 45.0% (18/40) | 32–58% |

- Reward model minus DPO: +15.8 points (95% CI -1.6 to +31.7). Likely better, not proven with 40 pairs.
- DPO fits its training pairs (loss 0.69 to 0.23–0.43) but its held-out margins stay near 0. TRL's own eval gives 14/40; the gap is bf16 noise on near-zero margins.

| Output | Where |
|---|---|
| Comparison table | `reward_model/results/dpo_vs_rm.md` |
| All numbers, per-pair margins | `reward_model/results/dpo_cv_results.json` |
| Per-fold outputs from Unity | `reward_model/results/dpo_cv/fold_0..4/` |
| Fold runner, Unity job | `reward_model/dpo_cv.py`, `reward_model/unity_dpo_cv.sbatch` |

## 5. Code

| File | Purpose |
|---|---|
| `data.py` | Input format, folds, confidence intervals |
| `rm.py` | The models, `RewardModel.score()`, `RerankScorer` for reranking |
| `run.py` | `prepare`, `smoke`, `cv`, `final` |
| `dpo_cv.py` | DPO on the same folds, and the comparison table |
| `cook_rm.sbatch` | Runs the reward model on COOK |
| `requirements.txt` | Pinned packages (transformers 4.57 for older GPUs) |

## Next

1. Wire reranking into the agent loop (`sandboxing/agent.py`): 8 samples from llama-server, reward model picks.
2. Time one step with N=8 on COOK, then choose how many held-out tasks to run.
3. Online arms on the same engine: plain, random-of-8, RM rerank, DPO (`--lora dpo_final-f16.gguf`).
