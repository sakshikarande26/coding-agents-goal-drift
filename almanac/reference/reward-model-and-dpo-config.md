---
title: "Reward Model and DPO Config Reference"
summary: "Side-by-side lookup of the fixed hyperparameters for the two training methods under comparison: the reward model's CONFIG dict in rm.py and DPO's LoRA/DPOConfig settings in train_dpo.py."
topics: [reference, training, reward-model, dpo]
sources:
  - id: rm-py
    type: file
    path: reward_model/rm.py
  - id: final-config
    type: file
    path: reward_model/results/final_config.json
  - id: train-dpo
    type: file
    path: reranking/train_dpo.py
  - id: adapter-config
    type: file
    path: reranking/adapter_config.json
---

The reward model and DPO are two different ways of using the same 40
human-labeled step-level preference pairs, and both have one fixed set of
hyperparameters that was set before any cross-validation result existed: the
reward model's `CONFIG` dict in `reward_model/rm.py` [@rm-py], and the LoRA
and `DPOConfig` settings built inline in `reranking/train_dpo.py`
[@train-dpo]. This page lists both configurations side by side, so a reader
checking whether an observed accuracy difference could be a configuration
artifact can see exactly which settings are shared and which differ. The
architecture and consequences of each method are covered separately in
[Reward Model](../architecture/training/reward-model) and
[DPO Training](../architecture/training/dpo-training); this page is only the
exact values.

## Base model and context length

| Setting | Reward model | DPO |
|---|---|---|
| Base model | `Qwen/Qwen3-0.6B` [@rm-py] | `Qwen/Qwen3-8B` [@train-dpo] |
| Precision | fp16 autocast, `"auto"` (enabled only on GPUs with tensor cores, sm_70+) [@rm-py] | `bfloat16`, with `attn_implementation="sdpa"` [@train-dpo] |
| Max context | 2048 tokens (`max_tokens`); longest pilot input is about 1,500 tokens, so truncation is theoretical [@rm-py] | `max_prompt_length` 14000, `max_length` = `max_total_tokens` (14000 by default) + 512 [@train-dpo] |

The reward model is roughly thirteen times smaller and reads roughly seven
times less context than DPO. That gap is deliberate, not incidental: the
reward model scores a short judged-input format with no model reasoning so a
0.6B scorer stays cheap enough to call once per candidate during reranking,
while DPO trains on the full message history including reasoning because it
is updating the policy's own weights rather than scoring from the side.

## LoRA adapter shape

| Setting | Reward model (`CONFIG`) | DPO (`LoraConfig`) |
|---|---|---|
| Rank (`r`) | 16 [@rm-py] | 16 (`--lora-r`, default) [@train-dpo] |
| Alpha | 32 [@rm-py] | `2 * args.lora_r` = 32 [@train-dpo] |
| Dropout | 0.05 [@rm-py] | 0.05 [@train-dpo] |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (named explicitly) [@rm-py] | `"all-linear"` [@train-dpo] |
| `task_type` | `"SEQ_CLS"` (set in `train_lora()`, not in `CONFIG` itself) [@rm-py] | `"CAUSAL_LM"` [@train-dpo] |

A comment in `rm.py`'s `CONFIG` states that the reward model's rank and alpha
were deliberately set to match Khoa's DPO run, so neither method gets an
advantage from a larger adapter budget [@rm-py]. The actual PEFT adapter
config written for a trained DPO run, `reranking/adapter_config.json`,
confirms that `"all-linear"` expands to exactly the same seven projection
matrices the reward model names explicitly — `up_proj`, `k_proj`,
`gate_proj`, `down_proj`, `v_proj`, `q_proj`, `o_proj` — along with `r: 16`,
`lora_alpha: 32`, and `lora_dropout: 0.05` matching the reward model's values
exactly [@adapter-config]. The two methods are matched on LoRA capacity even
though one spells out target modules and the other relies on PEFT's
`"all-linear"` resolution to land on the same set.

## Optimization settings

| Setting | Reward model | DPO |
|---|---|---|
| Learning rate | 1e-4 [@rm-py] | 2e-5 (`--lr`, default) [@train-dpo] |
| Epochs | 2 [@rm-py] | 3 (`--epochs`, default) [@train-dpo] |
| Gradient accumulation | 4 pairs per optimizer step [@rm-py] | 8 (`--grad-accum`, default) [@train-dpo] |
| Gradient checkpointing | enabled, non-reentrant (`use_reentrant: False`) [@rm-py] | enabled, non-reentrant [@train-dpo] |
| LR schedule | not applicable (no scheduler; plain AdamW) [@rm-py] | cosine, `warmup_ratio=0.1` [@train-dpo] |
| Loss | Bradley-Terry: `-log sigmoid(r_chosen - r_rejected)` [@rm-py] | DPO loss, `beta=0.1` [@train-dpo] |

The reward model's learning rate is five times higher than DPO's, which
follows from the difference in what is being trained: the reward model only
updates a small LoRA adapter plus a scalar head from a random initialization
on top of a frozen 0.6B base, while DPO is nudging the full generative
behavior of an 8B policy and needs a far smaller step size to stay stable.

## Other fixed settings

The reward model additionally fixes `grad_checkpointing: True` and
`logreg_C: 1.0` (for the separate logistic-regression baseline, not the LoRA
model itself) [@rm-py]. DPO additionally fixes `per_device_train_batch_size=1`,
`per_device_eval_batch_size=1`, `eval_strategy="epoch"` when an eval split
exists, `save_strategy="no"`, and `seed=args.seed` (default 0) [@train-dpo].

`reward_model/results/final_config.json`, the config actually recorded for
the final reward model trained on all 40 pairs (seed 0), confirms every
`CONFIG` value above in practice and resolves the one `"auto"` setting:
`fp16: false`, because the run happened on a GPU below the sm_70 tensor-core
threshold [@final-config]. That same file records `epoch_losses:
[0.8523, 0.1737]` for the two training epochs, showing the Bradley-Terry
loss dropping sharply within two passes over 40 pairs [@final-config].

## Summary table

| | Reward model | DPO |
|---|---|---|
| Base model | Qwen3-0.6B | Qwen3-8B |
| Max context | 2048 tokens | 14000 (+512 total) tokens |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 | 16 / 32 / 0.05 |
| LoRA target modules | 7 named modules | `"all-linear"` (same 7 modules) |
| Learning rate | 1e-4 | 2e-5 |
| Epochs | 2 | 3 (default) |
| Precision | fp16 (resolved `false` on the training GPU) | bf16 |
