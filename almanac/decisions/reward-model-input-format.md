---
title: "Reward Model Input Format"
summary: "The reward model is given a short input, the issue plus the last three steps plus the candidate command with no reasoning, matching exactly what human raters saw when labeling, instead of DPO's long full-history input."
topics: [decisions, training, reward-model, dpo]
sources:
  - id: rm-readme
    type: file
    path: reward_model/README.md
  - id: rm-data
    type: file
    path: reward_model/data.py
  - id: train-dpo
    type: file
    path: reranking/train_dpo.py
---

The reward model and DPO train on the exact same 40 labeled preference
pairs, but they are shown very different amounts of information about each
candidate action. The reward model sees a short, no-reasoning summary: the
task issue, the last three steps, and the candidate's bash command, capped at
2,048 tokens. DPO sees the full conversation history, including the
candidates' own chain-of-thought reasoning, up to 14,000 tokens
[@rm-readme]. This was a deliberate choice for the reward model's input, not
an incidental difference between two training scripts written by different
people: the shorter format was chosen specifically because it matches what
the three human raters actually saw when they produced the labels the reward
model trains on.

## Decision

`reward_model/README.md`'s "Input format" section states the format
precisely: "Task issue (up to 2,000 characters) + the last 3 steps (command +
output clipped to 400 characters) + the candidate's command. No model
reasoning, matching what we judged when labeling" [@rm-readme]. The
implementation is `reward_model/data.py`'s `format_candidate()`, which the
file's module docstring calls "the ONE input format, used for training and
for reranking later" — the same function builds the text the reward model
sees during training and the text it sees later when it is actually scoring
candidates to rerank, so there is no separate "training format" and
"inference format" to keep in sync [@rm-data]. Its own docstring repeats the
anchor to the labeling protocol: "No model reasoning, matching what the
three of us judged when labeling" [@rm-data].

Concretely, `format_candidate()` builds its input from three pieces:
`task_issue()` extracts the PR description from the first user message,
clipped to 2,000 characters; `recent_turns()` collects the last three
assistant-plus-tool-output steps, with each step's output clipped to 400
characters; and the candidate's own command is appended under a
`NEXT COMMAND:` header [@rm-data]. None of this includes any
`reasoning_content` field — only commands and tool outputs are rendered.
`reward_model/README.md` adds that 2,048 tokens is generous relative to the
actual data: "the longest pilot input is about 1,500, so none is cut; if
longer, the start is cut so the candidate command is always kept"
[@rm-readme].

DPO's input, by contrast, is built by `reranking/train_dpo.py`'s
`build_example()`, which renders the model's own chat template over the
entire `prompt_messages` history (not just the last three steps) and keeps
the chosen and rejected completions' `reasoning_content` even when history
messages drop theirs, unless `--keep-history-reasoning` is set
[@train-dpo]. Its default token ceiling, `max_total_tokens`, is 14,000 —
almost seven times the reward model's 2,048 — specifically because DPO is
training the policy itself and needs the same prompt shape the policy sees
at inference time, not a judge's-eye summary of it [@train-dpo].

## Context

The reward model and DPO are not just two different training objectives in
this project; they are also conditioned on two different amounts of
information about each candidate, and that difference was not incidental.
The reward model's training labels come from three human raters judging
pairs of candidate actions, and `reward_model/README.md` is explicit that
the model's input should reproduce whatever the raters actually had in front
of them, not the full reasoning trace the policy model itself used to
produce the candidate [@rm-readme] [@rm-data]. DPO has no equivalent
constraint, since it fine-tunes the policy directly on its own completions
rather than training a separate judge, so it is free to use the policy's
full history and its own reasoning.

## Consequences

The short input keeps the reward model small enough to be practical on
constrained hardware: `reward_model/README.md` states this directly, "this
input is shorter by design so a 0.6B model fits on an 11 GB GPU"
[@rm-readme], which is the same 1080 Ti-class hardware constrained by
[Pinned Old-GPU Dependencies](pinned-old-gpu-dependencies). It also keeps the
reward model's training and evaluation faithful to the human labels it
learns from — the model is never asked to judge information the raters
themselves did not have.

The cost is that the reward model can never see or use a candidate's own
reasoning when scoring it, even when that reasoning is available in the
trajectory data; DPO's training signal does get to use it, since DPO trains
directly on the policy's own chosen and rejected completions, reasoning
included [@train-dpo]. This means a difference in reported performance
between the reward model and DPO is not purely a difference in training
objective (reranking versus direct fine-tuning) — it is also a difference in
how much information about each candidate each method is allowed to
condition on, which should be kept in mind when comparing their results in
[DPO Proof-of-Concept Scope](dpo-proof-of-concept-scope).

See [Reward Model](../architecture/training/reward-model) for how
`format_candidate()` fits into training, scoring, and reranking, and
[DPO Training](../architecture/training/dpo-training) for how
`build_example()` builds DPO's longer input.
