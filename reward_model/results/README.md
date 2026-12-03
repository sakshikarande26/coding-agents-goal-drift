# Reward model results

**Question:** does a reward model trained on our 40 human pairs pick the step we preferred, on tasks it never saw?

**Setup:** 40 pairs, 27 tasks, 5 folds split by task. Qwen3-0.6B. LoRA runs use 3 seeds. Run on COOK (job 4218, 59 min).

## Main result

| Model | Accuracy | 95% CI | Margin | Unanimous pairs (34) |
|---|---|---|---|---|
| Untrained (random head) | 50.0% | 33–66% | -0.17 | 52.9% |
| Frozen embeddings + logistic regression | 50.0% | 36–63% | 0.00 | 44.1% |
| **LoRA reward model** | **60.8%** (seeds 60.0–62.5%) | 49–72% | 0.40 | 63.7% |
| LoRA, unanimous pairs only | 58.3% (seeds 52.5–62.5%) | 46–70% | 0.58 | 61.8% |

- **Accuracy:** % of held-out pairs where the model scores our chosen step higher. 50% = coin flip.
- **95% CI:** bootstrap over tasks. `results.md` also has the Wilson interval.
- **Margin:** average `score(chosen) - score(rejected)`. Positive means it leans the right way.

## What it means

- The trained model beats both baselines by about **11 points**, and all 3 seeds land at 60–62.5%.
- The gain is **not yet significant**. The LoRA-minus-untrained gap is +10.8 points, but its 95% CI runs from -6 to +29, so it crosses zero. With 40 pairs, that's expected.
- **Training only on unanimous pairs didn't help** (58.3% vs 60.8%).
- Training loss falls to about 0.2 while held-out accuracy stays near 61%, so the model fits its training pairs far better than new ones. More pairs would help more than any setting change.

## For the next steps

| Output | Used for |
|---|---|
| `task_folds.json` | DPO cross-validation on the **same folds**, so the two methods are comparable. Compare DPO's `rewards/accuracies` to the accuracy column. |
| `~/goal-drift-work/reward_model/final/` (on COOK) | The trained model for reranking: `RewardModel(path).score(prefix, candidates)` |
| Cost: **280 ms per candidate** (TITAN X) | Reranking with N=8 adds about **2.2 s per agent step** |
| `cv_results.json` | Every number above, plus each pair's margin per model and seed |

## Files

- `results.md`: the generated table
- `cv_results.json`: settings, folds, metrics, per-pair margins, cost
- `task_folds.json`: task → fold (5 folds, seed 0)
- `final_config.json`: settings of the final model (trained on all 40 pairs)
- `configs_tried.jsonl`: every run. The first `smoke` line crashed on a bad node and produced no results.
