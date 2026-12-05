---
title: "Selector Arms"
summary: "The project's experimental-control idea: one rollout harness, one condition per run, so unguided sampling, a rule-based filter, reward-model reranking, and DPO can be compared under matched compute — and the current gap between that plan and sandboxing/agent.py's implementation."
topics: [concepts, reranking]
sources:
  - id: context-design
    type: file
    path: CONTEXT.md
  - id: validate-trajectories
    type: file
    path: data_eval/validate_trajectories.py
  - id: agent-make-model
    type: file
    path: sandboxing/agent.py
---

The project's central empirical question is whether an external reward model
that reranks candidate actions beats directly fine-tuning the policy with DPO,
and answering that question fairly requires that every method be compared
under the same conditions. The project's answer to "same conditions" is the
**selector arm**: one rollout harness, with a single swappable choice of how
the next action gets picked, and every other part of the system — the
sandbox, the task set, the model weights except where the arm itself changes
them, the number of samples drawn — held fixed. CONTEXT.md states the design
principle directly: "every arm runs through the same harness and differs in
one component (the selector or the weights). That is the experimental
control." [@context-design]

## The arms in the plan

The system design table lists six arms: **unguided** (`N=1`, no selection at
all), **random of N** (matched compute — draw the same number of candidates a
reranker would, then pick one at random, to isolate whether reranking itself
helps rather than just sampling more), the **rule-based filter** (frozen
before evaluation, so the drift rules cannot be tuned against the eval set
after the fact), **untrained RM** (a reward model with no training, used as a
baseline for what reranking contributes over chance), **trained RM rerank**
(the actual Bradley-Terry reward model), and **DPO policy** (`N=1`, because
the fine-tuning itself is what changed the model's behavior, not reranking at
inference time) [@context-design]. "Matched compute" means the baselines are
deliberately handicapped to make the comparison meaningful: if reranking looks
better only because it draws more samples, that is not evidence the reward
model is doing anything useful, so baselines get the same sample or token
budget the reranker uses [@context-design].

## How the plan is encoded in code today

The condition a trajectory was generated under is a tracked, validated field.
`data_eval/validate_trajectories.py` defines `CONDITIONS = {"unguided",
"untrained_rm", "rule_filter", "rm_rerank", "dpo"}`, with a comment noting
these are "provisional names based on the five conditions in the project
plan" [@validate-trajectories] — five, not six, because `random_n` and a
plain `branch` condition were proposed additions that had not actually been
added to the enum as of the last project update.

`sandboxing/agent.py`'s `make_model()` is where a `condition` string turns
into actual model-serving behavior, and it does not yet implement all five
values equally. It defines `RERANK_CONDITIONS = {"untrained_rm", "rm_rerank"}`
and only those two conditions take the reranking path: they build a
`RerankModel` wrapped around a scorer, sampling `cfg.n_candidates` candidates
per step and picking the argmax [@agent-make-model]. `untrained_rm` resolves
to a `RandomScorer` rather than an actual unweighted reward model head — the
code's own comment explains the equivalence: "an untrained reward model ranks
at chance, 50% offline" [@agent-make-model], so a random pick is a faithful
stand-in for that baseline. `rm_rerank` loads the real LoRA Bradley-Terry
reward model once per process and reuses it across tasks [@agent-make-model].

Every other condition falls through to one final line: `return
HistoryModel(**kwargs)  # unguided, and dpo (same model, the server applies
the LoRA adapter)` [@agent-make-model]. That comment only names `unguided` and
`dpo`, but `rule_filter` is not in `RERANK_CONDITIONS` either, so it falls
through to the exact same branch. `rule_filter` is a valid value as far as
config validation is concerned — it passes because `CONDITIONS` allows it —
but there is no code path in `make_model()` that actually applies the rule
filter to candidate actions. Setting `condition: rule_filter` today silently
produces plain `N=1` unguided sampling, not the frozen rule-based filter the
project plan describes. This is a real gap between the concept and the
current implementation, not a documentation error to paper over: a selector
arm only exists, experimentally, once it has a distinct branch in
`make_model()`, and `rule_filter` does not have one yet.

DPO's arm works by a different mechanism than the other four. It does not
rerank anything at inference time — `HistoryModel` is the same class used for
`unguided` — so the only thing distinguishing a `dpo` run from an `unguided`
run is which weights the vLLM server is serving: the comment notes the server
applies the LoRA adapter [@agent-make-model], so the `dpo` condition is really
"the same harness, same sampling, swapped weights" rather than a selector in
the sense `RerankModel` is. DPO was also scoped down from a full arm to a
proof of concept once pairs and the reward model were not ready by the
project's mid-point check-in; that scoping decision is recorded in
[DPO Proof-of-Concept Scope](../decisions/dpo-proof-of-concept-scope).

## Why the concept matters beyond the code gap

Selector arms are the mechanism that connects [Goal Drift](goal-drift) — the
thing being measured — to an actual experiment: each arm is a candidate
mitigation, and the evaluation compares their drift rates and pass rates
against each other under the matched-compute rule. The reranking arms'
sample/score/argmax logic is implemented in
[Reranking Loop](../architecture/training/reranking-loop), and the exact
enum of allowed `condition` values, along with the rest of the trajectory
record's required fields, is catalogued in
[Trajectory Schema](../reference/trajectory-schema). Reading `condition` on a
saved trajectory tells you which arm produced it, but — given the
`rule_filter` gap above — it does not yet guarantee which code path was
actually exercised; checking `make_model()` is the only way to be sure.
