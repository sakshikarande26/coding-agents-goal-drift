# Agent runs

One JSON file per run: `<task_id>__<setup>__Qwen3-8B__think1__seed<N>.json`.
All runs use Qwen3-8B (Q8 GGUF), thinking on, llama.cpp commit 7fe450e, 30-step limit.

| Folder | What | Tasks | Hardware |
|---|---|---|---|
| `pilot30/` | Plain agent, pilot runs | 30 train tasks | COOK 1080 Ti |
| `train_rollouts/` | Plain agent, source of the labeled pairs | 150 train tasks | COOK 1080 Ti |
| `heldout30/unguided/` | Plain agent | 29 held-out tasks | COOK 1080 Ti |
| `heldout30/dpo/` | DPO adapter (final, all 40 pairs) | 29 held-out tasks | COOK 1080 Ti |
| `heldout30/untrained_rm/` | Random pick of 8 samples | 15 of 29 (positions 0, 2, 4, 6, 8, 11, 13, 15, 17, 19, 20, 22, 24, 26, 28) | COOK Blackwell (RTX PRO 4500) |
| `heldout30/rm_rerank/` | Reward model picks the best of 8 | same 15 | COOK Blackwell (RTX PRO 4500) |

The other 14 held-out positions for the two rerank setups will run on Unity (A100).
numpy db1a3432 is skipped in all setups: its smoke test fails.
