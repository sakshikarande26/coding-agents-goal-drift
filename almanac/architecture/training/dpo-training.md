---
title: "DPO Training"
summary: "reranking/train_dpo.py runs LoRA DPO on Qwen3-8B using the same 40 human-labeled pairs as the reward model, rendering prompts with the live inference tool schema so training and serving stay consistent; reward_model/dpo_cv.py reuses that script unchanged but swaps in the reward model's own five task folds, producing a head-to-head comparison where DPO's manually computed accuracy (45.0%) trails the LoRA reward model (60.8%) and even disagrees with TRL's own evaluation number because of bf16 noise on near-zero margins."
topics: [architecture, training, dpo]
sources:
  - id: train-dpo
    type: file
    path: reranking/train_dpo.py
  - id: dpo-cv
    type: file
    path: reward_model/dpo_cv.py
  - id: adapter-config
    type: file
    path: reranking/adapter_config.json
  - id: outputs
    type: file
    path: reward_model/OUTPUTS.md
---

`reranking/train_dpo.py` is method B in the training comparison: instead of
scoring candidate actions with a separate model, it fine-tunes the policy
itself so that the preferred action becomes more likely directly. It runs
TRL's `DPOTrainer` with a LoRA adapter on Qwen3-8B over the same
step-level preference pairs the reward model trains on, and
`reward_model/dpo_cv.py` is a second script that deliberately does not
change any of that training logic — it imports `train_dpo.py`'s
`build_example` and `filter_kwargs` and reuses them as-is, only substituting
a different train/eval split, so that any accuracy difference between DPO
and the reward model comes from the method, not from different code paths
or different data [@dpo-cv].

## Rendering prompts the way inference will see them

`build_example()` renders each pair's prompt history and both candidate
completions through the tokenizer's chat template together with the same
bash-tool schema (`rerank.BASH_TOOL`) used for live candidate sampling, so
the exact text DPO trains on matches what the model will see at inference
time [@train-dpo]. History messages drop their `reasoning_content` by
default, mirroring how candidate generation strips reasoning from earlier
turns, while the chosen and rejected completions themselves keep their
reasoning; a pair is dropped if the chosen and rejected completions render
to identical text [@train-dpo]. The completion text given to the trainer is
the rendered assistant turn minus the trailing end-of-sequence token, since
TRL appends that token itself [@train-dpo]. `group_split()` divides pairs
into train and eval sets by `task_id` or `parent_traj_id` rather than by
individual pair, so that no task ever has some of its steps in training and
others held out — the same task-grouping discipline the reward model's own
cross-validation folds use [@train-dpo].

## Model and LoRA settings

The base model is `Qwen/Qwen3-8B` loaded in `bfloat16` with
`attn_implementation="sdpa"` — a larger and more expensive model than the
reward model's Qwen3-0.6B, since DPO is updating the policy's own weights
rather than scoring with a small side model [@train-dpo]. The `LoraConfig`
uses rank 16 and `lora_alpha=2 * args.lora_r` (32), dropout 0.05, and
`target_modules="all-linear"` rather than an explicit module list
[@train-dpo]. `reranking/adapter_config.json`, the config PEFT actually
wrote out for a trained adapter, shows that `"all-linear"` resolves to the
same seven projection matrices — `q_proj`, `k_proj`, `v_proj`, `o_proj`,
`gate_proj`, `up_proj`, `down_proj` — that the reward model's `CONFIG`
names explicitly, with `lora_alpha` 32, `r` 16, and `lora_dropout` 0.05
matching exactly [@adapter-config]. That match is not an accident: the
reward model's config comments that its own rank and alpha were set to
mirror Khoa's DPO run, so neither method gets an advantage from a larger
adapter budget. `DPOConfig` sets `per_device_train_batch_size=1`,
`gradient_accumulation_steps=8` by default, `learning_rate=2e-5`,
`num_train_epochs=3` by default, `beta=0.1`, `bf16=True`,
`gradient_checkpointing=True`, a cosine learning-rate schedule with
`warmup_ratio=0.1`, and `max_prompt_length=14000` [@train-dpo]. That prompt
length is nearly seven times the reward model's 2,048-token cap, because DPO
trains on the full message history including reasoning, where the reward
model deliberately strips reasoning out — the two methods are matched on
LoRA capacity but not on context length.

## Reusing the script on the reward model's folds

`dpo_cv.py`'s `cmd_train()` loads the same pairs file
(`reward_model/data/annotated_pilot40.jsonl`) and the same
`task_folds.json` the reward model's cross-validation already produced, then
holds out whichever fold index was passed on the command line instead of
`train_dpo.py`'s own random 10% split [@dpo-cv]. Everything else —
`build_example`, the LoRA shape, the `DPOConfig` defaults — is copied
through unchanged, down to the same default learning rate, beta, and epoch
count [@dpo-cv]. After training, `completion_logp()` computes DPO's implicit
reward for each held-out pair directly: it sums the log-probabilities of the
completion's own tokens under the policy (LoRA adapter active) and under the
reference model (`policy.disable_adapter()`), giving
`r = beta * (logp_policy - logp_ref)` for the chosen and rejected completion
separately, and the margin `r_chosen - r_rejected` [@dpo-cv]. That margin is
then scored with `reward_model/data.py`'s own `metrics()` function — the
same bootstrap-over-tasks accuracy calculation the reward model's results
use — which is what makes the two methods' numbers directly comparable
rather than just superficially similar [@dpo-cv]. The script also runs
`trainer.evaluate()`, TRL's built-in evaluation, as an independent
cross-check of the hand-computed per-pair margins [@dpo-cv]. The whole
sweep runs as a five-element SLURM array job on Unity A100s
(`unity_dpo_cv.sbatch`), one fold per array task at about 25 minutes per
fold, and `cmd_summarize()` combines all five folds' results into
`results/dpo_vs_rm.md` and `results/dpo_cv_results.json` [@dpo-cv].

## The bf16 discrepancy

The manually computed DPO accuracy on these folds is 45.0% (18 of 40 pairs,
95% CI 32-58%), against the LoRA reward model's 60.8% — a 15.8-point gap
whose 95% confidence interval (-1.6 to +31.7) still crosses zero at this
sample size, so the comparison is suggestive rather than conclusive
[@outputs]. TRL's own `trainer.evaluate()`, computed inside the same
training run, gives a different number: 14 of 40 pairs correct pooled
across folds, rather than the 18 of 40 the manual `completion_logp()` path
finds [@dpo-cv]. `dpo_cv.py`'s own comment attributes this gap to bf16
numerical noise: DPO fits its training pairs well (loss drops from about
0.69 to between 0.23 and 0.43) but its held-out margins stay close to zero,
so most held-out pairs sit near the decision boundary where small
floating-point differences between the two computation paths are enough to
flip the sign of the margin [@dpo-cv]. In other words, DPO's training
objective is being satisfied, but the resulting policy barely discriminates
between the chosen and rejected action once it sees a task it was not
trained on — a much weaker held-out signal than the reward model's, even
though the two scored on the exact same 40 pairs split the exact same way.

This head-to-head result is specifically a proof-of-concept comparison, not
a claim that DPO cannot work at this scale; the decision to scope DPO down
to a proof of concept rather than a full matched-compute arm is recorded in
[DPO Proof-of-Concept Scope](../../decisions/dpo-proof-of-concept-scope).
The exact shared and differing hyperparameters named above are tabulated
alongside the reward model's own config in
[Reward Model and DPO Config Reference](../../reference/reward-model-and-dpo-config),
and the steps to reproduce this comparison from the pairs file onward are in
[Compare Reward Model and DPO](../../guides/compare-reward-model-and-dpo).
The reward-model side of this comparison, including why its input format
differs from DPO's, is covered in [Reward Model](reward-model).
