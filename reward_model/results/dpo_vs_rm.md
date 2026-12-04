# DPO vs reward model on the same task folds

40 human pairs, 5 folds by task (`task_folds.json`). Accuracy = % of held-out pairs where the method prefers our chosen step. CI: 95% bootstrap over tasks.

| Method | Accuracy | 95% CI | Unanimous pairs |
|---|---|---|---|
| Untrained RM | 50.0% | 33.3%–65.9% | 52.9% |
| Frozen embeddings + logistic regression | 50.0% | 35.7%–63.4% | 44.1% |
| LoRA reward model (3 seeds) | 60.8% | 48.8%–71.8% | 63.7% |
| DPO (Qwen3-8B + LoRA) | 45.0% | 32.4%–57.5% | 44.1% |

- LoRA reward model minus DPO, same pairs: +15.8 points (95% CI -1.6 to +31.7, bootstrap over tasks).
- DPO accuracy is 18/40, scored per pair with the DPO implicit reward. TRL's own eval gives 14/40: most DPO margins are within ±0.1, so bf16 noise flips some pairs between the two scoring paths.
- DPO: Qwen/Qwen3-8B (revision `b968826d9c46dd6066d109eabc6255188de91218`), LoRA r=16, beta 0.1, lr 2e-05, 3 epochs, grad accum 4, seed 0, bf16, 1 seed. GPUs: NVIDIA A100-PCIE-40GB, NVIDIA A40.
- Reward model: Qwen3-0.6B, 3 seeds, fp32. Inputs differ by design (see README).
