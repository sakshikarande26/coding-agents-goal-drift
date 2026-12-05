---
title: "Training"
summary: "The training subsystem turns the same 40 human-labeled step-level preference pairs into two competing mitigations for goal drift — a frozen-policy reward model that reranks candidate actions, and a LoRA DPO policy that is fine-tuned directly — and runs both through matched task-grouped cross-validation so their held-out accuracy can be compared head to head."
topics: [architecture, training]
sources:
  - id: context-track3
    type: file
    path: CONTEXT.md
  - id: outputs
    type: file
    path: reward_model/OUTPUTS.md
---

Track 3 of the project (`reward_model/` and `reranking/`) asks a narrow
question with the smallest dataset in the repository: given 40 human-labeled
pairs of "which agent action was better here," is it more effective to train
a separate reward model that reranks a frozen policy's candidate actions, or
to fine-tune the policy itself with DPO? The project plan frames this as the
two concrete items still open under "Track 3: Training and serving" — a
Bradley-Terry reward model with a scalar head, and DPO as a proof of concept
rather than a full arm, because the reward model and its pairs were not ready
at the project's midpoint [@context-track3]. Both methods train on the exact
same label file and are evaluated on the exact same five task-grouped folds,
which is what makes the comparison meaningful despite the small sample: the
reward model reaches 60.8% held-out pairwise accuracy against two untrained
baselines at 50%, while DPO on the identical folds reaches 45.0%, a gap whose
95% confidence interval still crosses zero at this sample size
[@outputs].

This area of the wiki covers three pieces of that comparison. [Reward Model](reward-model)
explains the three reward-model variants in `reward_model/rm.py`, the shared
input format that both training and reranking use, and the scoring interface
a reward model exposes once trained. [DPO Training](dpo-training) explains
the LoRA DPO training script and how a second script reuses it, unmodified,
on the reward model's own folds to produce the head-to-head numbers above.
[Reranking Loop](reranking-loop) explains the sample-score-argmax mechanism
that actually uses a trained reward model at inference time, both live in the
agent loop and offline when generating candidate pairs for labeling.
