# Reward model learning curve: held-out pairwise accuracy vs training pairs

LoRA reward model, 40 human pairs, 27 tasks, 5 folds grouped by task (same folds as the CV run). Mean over seeds [0], range in brackets. CI: 95% bootstrap over tasks.

| Training pairs used | About per fold | Accuracy | 95% CI (tasks) | Mean margin | Unanimous-subset accuracy |
|---|---|---|---|---|---|
| 50% | 16 | 50.0% | 35.7%-64.1% | 0.254 | 58.8% |
| 100% | all | 60.8% [60.0%-62.5%] | 48.8%-71.8% | 0.396 | 63.7% |

Gain from 50% to 100% of the pairs: +10.8 points (95% CI -4.0 to +26.0, paired, resampled over tasks).

Pass rule (fixed in advance): accuracy at 100% is at least 5 points above the smallest fraction, and no step down between neighbouring points larger than 2 points.
Result: PASS (gain +10.8 points, rising). The 95% CI of the gain includes 0.

Caveats:
- Every point is scored on the same 40 human pairs, so the intervals are wide. A small gain cannot be told from noise, and a flat curve does not prove that more pairs would not help.
- The config is fixed at 2 epochs, so fewer pairs also means fewer optimizer steps. This measures 'less data at fixed epochs', not 'less data at matched steps'.
- The 100% point is read from the CV run (LoRA row), not retrained here.
- Subsets are nested within each (seed, fold).
