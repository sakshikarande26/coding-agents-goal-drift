---
title: "Reward Model"
summary: "reward_model/rm.py trains three Bradley-Terry reward models of increasing complexity on the same 40 human-labeled pairs — an untrained head, frozen embeddings plus logistic regression, and a LoRA-tuned scalar head — scored on data.py's short judged-input format, and the trained LoRA model is the only one that beats chance, giving the RewardModel/RerankScorer interface the reranking loop actually calls at inference time."
topics: [architecture, training, reward-model]
sources:
  - id: rm-py
    type: file
    path: reward_model/rm.py
  - id: data-py
    type: file
    path: reward_model/data.py
  - id: rm-readme
    type: file
    path: reward_model/README.md
  - id: outputs
    type: file
    path: reward_model/OUTPUTS.md
---

`reward_model/rm.py` is the implementation of "method A" in the reward-model
versus DPO comparison: a Bradley-Terry reward model trained on step-level
preference pairs, with the policy itself left untouched. The module trains
three variants of increasing complexity on the same pairs and the same fixed
`CONFIG`, so that the project can report how much of the final accuracy
actually comes from training rather than from the base model's embeddings
alone: (a) an untrained scalar head on top of Qwen3-0.6B, used as a
chance-level baseline; (b) mean-pooled Qwen3-0.6B embeddings, frozen, with a
logistic regression fit on the difference between the chosen and rejected
embeddings; and (c) a LoRA adapter plus scalar head trained end to end with
the Bradley-Terry loss `-log sigmoid(r_chosen - r_rejected)`, the same loss
used for Assignment 3's `offline_reward_learning.py` but now applied to agent
steps instead of game states [@rm-py]. Only the third variant, the one that
actually updates weights against the loss, beats chance: cross-validated on
five task-grouped folds with three LoRA seeds, untrained scores 50.0% and
frozen-embeddings-plus-logistic-regression scores 50.0%, while the LoRA
reward model reaches 60.8% (95% CI 49-72%) — about eleven points above both
baselines, though the interval still touches 50% at only 40 pairs
[@outputs].

## The shared input format

Every variant scores the same formatted string, built by
`format_candidate()` in `reward_model/data.py`. The function concatenates
three pieces: the task's issue text pulled out of the `<pr_description>` tag
in the first user message and clipped to 2,000 characters by
`task_issue()`, the last three completed steps (`LAST_TURNS = 3`) with each
step's tool output clipped to 400 characters by `recent_turns()`, and the
candidate's own command [@data-py]. This is deliberately not the full agent
trajectory: it contains no model reasoning at all, because that is the same
information the three human annotators had in front of them when they
labeled the pilot pairs, and the format's docstring is explicit that this
match is intentional [@data-py]. `rm.py` tokenizes the formatted string with
`truncation_side = "left"` and a 2,048-token cap, so if an input ever needs
truncating it is the oldest task/step text that gets cut, never the
candidate command at the end — in practice this never happens, since the
longest pilot input is only about 1,500 tokens [@rm-py]. This input is much
shorter than what [DPO Training](dpo-training) trains on, because Khoa's DPO
script keeps the model's own reasoning and allows up to 14,000 tokens of
history; the reward model's narrower format is a deliberate size trade so a
0.6B-parameter scorer stays cheap enough to call once per candidate during
reranking [@rm-readme].

## Training mechanics

`load_scorer()` loads `AutoModelForSequenceClassification` with `num_labels=1`,
giving every variant the same scalar-output architecture regardless of how
(or whether) it is trained [@rm-py]. `train_lora()` wraps that scorer in a
PEFT `LoraConfig` with `task_type="SEQ_CLS"` and the fixed hyperparameters
from `CONFIG` — rank 16, alpha 32, dropout 0.05, targeting the seven
attention and MLP projection matrices (`q_proj`, `k_proj`, `v_proj`,
`o_proj`, `gate_proj`, `up_proj`, `down_proj`) — then runs one forward pass
each for the chosen and rejected candidate of every pair, with no batching
or padding since each call scores a single sequence, and accumulates
gradients over four pairs (`grad_accum`) before each optimizer step
[@rm-py]. A comment in `CONFIG` notes that the LoRA rank and alpha were
chosen to match Khoa's DPO run exactly, so the two methods use comparable
adapter capacity even though their target-module lists differ in how they
are specified [@rm-py]. This fixed configuration was set once, before any
cross-validation results existed, and `run.py` appends every run's settings
to `results/configs_tried.jsonl` so the config was never quietly re-tuned
against the eval folds afterward [@rm-readme]. `frozen_embeddings()` and
`logreg_margins()` implement variant (b): embeddings come from
`AutoModel`, not the sequence-classification head, mean-pooled over the last
hidden state and never updated, with only a small `sklearn` logistic
regression (`C=1.0`) fit on top of the chosen-minus-rejected difference
vectors [@rm-py].

## Scoring interface at inference time

Once trained, a LoRA adapter is saved by `save_lora()` alongside a
`rm_config.json` recording the exact config it was trained with, and loaded
back through the `RewardModel` class: `RewardModel(adapter_dir)` reads that
config, rebuilds the tokenizer and base scorer, and wraps it with
`PeftModel.from_pretrained` [@rm-py]. `RewardModel.score(prefix, candidates)`
is the general entrypoint — it builds the same item shape `format_candidate()`
expects and returns one float per candidate, higher meaning better
[@rm-py]. `score_command(prefix, command)` is a narrower convenience wrapper
for callers that only have a raw bash command string rather than a full
assistant message: it synthesizes a single-tool-call assistant message
around the command, which means it cannot represent a candidate that issues
multiple commands in one turn or that carries its own reasoning content
[@rm-py]. `RerankScorer` closes that gap for its one caller: it adapts
`RewardModel.score_command` to the exact `scorer.score(prefix, action) ->
float` interface that [Reranking Loop](reranking-loop)'s `select()` expects,
and its docstring calls itself out explicitly as a drop-in scorer for
`rerank_step(url, model, prefix, RerankScorer(rm), n=8)` [@rm-py]. This is
also the interface [Selector Arms](../../concepts/selector-arms) relies on:
`sandboxing/agent.py`'s `make_scorer()` constructs exactly this
`RerankScorer(RewardModel(...))` pair for the `rm_rerank` condition, loading
the trained model once per process rather than once per task [@rm-py].
Scoring one candidate costs about 280 ms, so reranking with eight candidates
per step adds roughly 2.2 seconds to that step compared with sampling alone
[@outputs].

The exact hyperparameters named above, along with the matching settings used
by DPO, are tabulated in
[Reward Model and DPO Config Reference](../../reference/reward-model-and-dpo-config).
The decision to keep the input format this short, rather than matching DPO's
full-history format, is recorded in
[Reward Model Input Format](../../decisions/reward-model-input-format). How
this trained model fares against DPO on the same held-out folds is covered in
[DPO Training](dpo-training).
