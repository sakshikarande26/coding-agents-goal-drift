# Reward model: held-out pairwise accuracy, v1 + v2 pairs

40 human pairs (34 unanimous), 27 tasks, 5 folds grouped by task (no task in both train and test). LoRA rows: mean over seeds [0, 1, 2], range in brackets. CI: 95% bootstrap over tasks. Margin: r(chosen) - r(rejected).

v2 pairs: 53 from `results/v2/merged_v2/pairs_v2.jsonl`, one rater each. The folds are made over the tasks of both files. Training uses the human pairs of the other folds plus their v2 pairs. The 'unanimous only' row filters the human pairs only.

## Test on held-out human pairs (main result)

| Model | Accuracy | 95% CI (tasks) | Wilson 95% | Mean margin | Unanimous-subset accuracy |
|---|---|---|---|---|---|
| Untrained RM | 50.0% | 33.3%–65.9% | 35.2%–64.8% | -0.173 | 52.9% |
| Frozen embeddings + logistic regression | 55.0% | 38.6%–71.4% | 39.8%–69.3% | -0.072 | 52.9% |
| LoRA RM | 70.0% [67.5%–72.5%] | 57.4%–81.3% | 54.6%–81.9% | 0.610 | 73.5% |
| LoRA RM, trained on unanimous pairs only | 70.8% [70.0%–72.5%] | 61.3%–80.0% | 55.4%–82.6% | 0.752 | 71.6% |

## Test on held-out v2 pairs (53, secondary)

| Model | Accuracy | 95% CI (tasks) | Wilson 95% | Mean margin |
|---|---|---|---|---|
| Untrained RM | 54.7% | 42.0%–67.3% | 41.5%–67.3% | 0.387 |
| Frozen embeddings + logistic regression | 52.8% | 38.8%–65.6% | 39.7%–65.6% | -0.080 |
| LoRA RM | 65.4% [62.3%–67.9%] | 54.4%–76.2% | 52.0%–76.8% | 0.567 |
| LoRA RM, trained on unanimous pairs only | 67.3% [64.2%–69.8%] | 58.8%–75.9% | 53.9%–78.4% | 0.485 |

Scoring cost: 275.8 ms per candidate on this GPU (reranking N=8 adds about 2.2 s per agent step).
