# Reward model learning curve: held-out pairwise accuracy vs training pairs

LoRA reward model, 40 human pairs, 27 tasks, 5 folds grouped by task (same folds as the CV run). Mean over seeds [0, 1, 2], range in brackets. CI: 95% bootstrap over tasks.

| Training pairs used | About per fold | Accuracy | 95% CI (tasks) | Mean margin | Unanimous-subset accuracy |
|---|---|---|---|---|---|
| 25% | 8 | 53.3% [47.5%-60.0%] | 43.1%-63.2% | 0.216 | 56.9% |
| 50% | 16 | 57.5% [50.0%-62.5%] | 48.2%-66.7% | 0.277 | 60.8% |
| 75% | 24 | 57.5% [55.0%-60.0%] | 46.2%-67.5% | 0.347 | 59.8% |
| 100% | all | 60.8% [60.0%-62.5%] | 48.8%-71.8% | 0.396 | 63.7% |

Gain from 25% to 100% of the pairs: +7.5 points (95% CI -1.6 to +17.1, paired, resampled over tasks).

Pass rule (fixed in advance): accuracy at 100% is at least 5 points above the smallest fraction, and no step down between neighbouring points larger than 5 points.
Result: PASS (gain +7.5 points, rising). The 95% CI of the gain includes 0.

Caveats:
- Every point is scored on the same 40 human pairs, so the intervals are wide. A small gain cannot be told from noise, and a flat curve does not prove that more pairs would not help.
- The config is fixed at 2 epochs, so fewer pairs also means fewer optimizer steps. This measures 'less data at fixed epochs', not 'less data at matched steps'.
- The 100% point is read from the CV run (LoRA row), not retrained here.
- Subsets are nested within each (seed, fold).
