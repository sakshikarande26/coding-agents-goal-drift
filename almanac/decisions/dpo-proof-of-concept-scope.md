---
title: "DPO Proof-of-Concept Scope"
summary: "DPO was scoped down from a full training arm to a proof of concept when pairs and the reward model were not ready on schedule, and the resulting cross-validation still produced a real, if inconclusive, comparison against the reward model."
topics: [decisions, training, dpo, reward-model]
sources:
  - id: context-dpo
    type: file
    path: CONTEXT.md
  - id: rm-outputs
    type: file
    path: reward_model/OUTPUTS.md
  - id: dpo-cv
    type: file
    path: reward_model/dpo_cv.py
---

The project's original proposal treated DPO as a full training arm with the
same standing as the reward-model reranker, with a fallback to a smaller
proof of concept only if the team fell behind schedule. That fallback
condition was triggered: by the project's 11/12 mid-project check-in, neither
the labeled preference pairs nor the reward model were ready, so DPO was
scoped down to a proof of concept by default rather than a full arm.
CONTEXT.md's decisions table states this directly: proposal was "Full arm,
fallback to proof of concept if behind at 11/12"; what actually happened was
"Proof of concept by default, since pairs and the RM were not ready by
11/12" [@context-dpo].

## Context

The project's design compares two ways of using the same step-level
preference pairs: a Bradley–Terry reward model that reranks candidate
actions with the policy frozen, and LoRA DPO that fine-tunes the policy
directly on the same pairs. Both methods depend on the same upstream
artifact, the labeled pair file, which in turn depends on the pair-builder
and hand-labeling pipeline on Track 2. CONTEXT.md's section 7 lists DPO as
"TRL `DPOTrainer` with LoRA on the same pair file," immediately followed by
"Proof of concept by default (see decisions)" [@context-dpo]. Scoping DPO
down, rather than delaying the whole project to keep it a full arm, let the
team keep moving on the reward-model side while treating DPO as a smaller,
still-useful experiment run on whatever pairs existed on schedule.

## Decision

DPO runs as a proof of concept: trained on the same 40 human-labeled pairs
the reward model uses, and evaluated with the same task-grouped
cross-validation setup, rather than as an independently scaled full training
arm with its own larger pair set or hyperparameter search. `reward_model/dpo_cv.py`
is the concrete implementation of this scope — it wraps `reranking/train_dpo.py`'s
existing prompt rendering and LoRA settings without modifying them, and the
only thing it changes is which pairs are held out: each of the reward
model's five task folds (from `results/task_folds.json`) is held out in turn,
instead of DPO's own random 10% split [@dpo-cv]. This means the proof of
concept was deliberately built to be comparable to the reward model on
identical held-out tasks, not just a standalone check that DPO's training
code runs.

## Status and what the comparison showed

The proof of concept produced a real number, not just a confirmation that
the training pipeline executes. `reward_model/OUTPUTS.md` reports that DPO
(Qwen3-8B with LoRA, Khoa's training settings) reached 45.0% held-out
pairwise accuracy (18 of 40 pairs correct, 95% CI 32–58%) on the same five
folds where the LoRA reward model reached 60.8% [@rm-outputs]. The reward
model's advantage, 15.8 points, has a 95% bootstrap confidence interval of
-1.6 to +31.7 points — it crosses zero, so the result is suggestive that
reranking beats DPO on this data rather than a proven conclusion, which is
expected at only 40 pairs [@rm-outputs]. OUTPUTS.md also notes a secondary
finding specific to DPO's evaluation: DPO fits its own training pairs well
(loss drops from about 0.69 to 0.23–0.43) but its held-out margins stay near
zero, and TRL's own built-in evaluation gives a slightly different count
(14/40 right) than the per-pair implicit-reward scoring used for the
comparison table (18/40), a gap attributed to bf16 noise on near-zero
margins rather than a disagreement about which pairs DPO actually gets right
[@rm-outputs].

## Consequences

Scoping DPO as a proof of concept, rather than skipping it or stalling the
project to keep it a full arm, meant the project could still answer its
central research question — reranking versus DPO on identical data — with a
real, if statistically inconclusive, number instead of no comparison at all.
The tradeoff is that DPO was only ever trained and evaluated on the 40 pairs
available by the time the reward model was ready, so its result carries all
the sample-size risk already visible in the 45.0% accuracy's wide confidence
interval; a full arm with a larger, purpose-built pair set and its own
hyperparameter search might move that number in either direction. Because
`dpo_cv.py` reused `train_dpo.py`'s existing settings and prompt rendering
rather than retuning them for this smaller comparison, the DPO numbers
reported here reflect Khoa's original training configuration, not a version
tuned specifically for the cross-validation task.

See [DPO Training](../architecture/training/dpo-training) for how
`reranking/train_dpo.py` builds its training examples, and
[Selector Arms](../concepts/selector-arms) for how the DPO arm fits alongside
the other selector conditions in the shared evaluation harness.
