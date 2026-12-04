# Reward model: held-out pairwise accuracy

40 human pairs (34 unanimous), 27 tasks, 5 folds grouped by task (no task in both train and test). LoRA rows: mean over seeds [0, 1, 2], range in brackets. CI: 95% bootstrap over tasks. Margin: r(chosen) - r(rejected).

| Model | Accuracy | 95% CI (tasks) | Wilson 95% | Mean margin | Unanimous-subset accuracy |
|---|---|---|---|---|---|
| Untrained RM | 50.0% | 33.3%–65.9% | 35.2%–64.8% | -0.173 | 52.9% |
| Frozen embeddings + logistic regression | 50.0% | 35.7%–63.4% | 35.2%–64.8% | -0.003 | 44.1% |
| LoRA RM | 60.8% [60.0%–62.5%] | 48.8%–71.8% | 45.4%–74.4% | 0.396 | 63.7% |
| LoRA RM, trained on unanimous pairs only | 58.3% [52.5%–62.5%] | 46.3%–69.6% | 43.0%–72.2% | 0.583 | 61.8% |

Scoring cost: 280.5 ms per candidate on this GPU (reranking N=8 adds about 2.2 s per agent step).
