---
title: "Reranking Loop"
summary: "reranking/rerank.py implements sample-score-argmax reranking as three free functions — sample_candidates, select, and rerank_step — and the same select() logic is wired into two different callers: sandboxing/agent.py's RerankModel runs it live inside the agent loop for the untrained_rm and rm_rerank conditions, while generate_candidates.py reuses it offline with a no-op scorer to build the candidate pools that get labeled into preference pairs."
topics: [architecture, training, reranking]
sources:
  - id: rerank-py
    type: file
    path: reranking/rerank.py
  - id: agent-py
    type: file
    path: sandboxing/agent.py
  - id: generate-candidates
    type: file
    path: reranking/generate_candidates.py
---

Reranking is the mechanism that actually turns a trained [Reward Model](reward-model)
into a change in agent behavior: instead of taking the single action a
policy samples, the agent draws several candidate actions for the same step
and picks the one a scorer ranks best. `reranking/rerank.py` implements that
pattern as three plain functions rather than a class hierarchy —
`sample_candidates()`, `select()`, and `rerank_step()`, which composes the
other two — and this file is the one place both the live agent loop and the
offline pair-generation pipeline import from, so a change to the selection
rule applies identically to both.

## Sampling, scoring, and picking one candidate

`sample_candidates(url, model, prefix, n, ...)` makes a single request to a
vLLM-compatible `/chat/completions` endpoint with `n` set to the desired
candidate count, so all N candidates for a step come back from one request
rather than N separate round trips [@rerank-py]. `select(prefix, messages,
scorer)` then does the actual reranking: for every candidate message it
extracts the bash commands with `commands_of()`, scores each command with
`scorer.score(prefix, c)` — caching identical commands within a turn so they
are only scored once — and takes the minimum score across a turn's commands
as that candidate's score, on the stated principle that "a turn is only as
good as its worst command" [@rerank-py]. The candidate with the highest
score wins, with ties broken toward the lowest index; if every candidate
turns out to have no valid tool call, `select()` falls back to the first
sampled candidate and flags the step as `no_valid` rather than failing the
step outright [@rerank-py]. `scorer` here is not a fixed type: it is any
object exposing `score(prefix, action) -> float`, which is what lets
[Reward Model](reward-model)'s `RerankScorer` and the two simpler scorers
defined in the same file, `RandomScorer` and `RepeatPenaltyScorer`, plug into
the exact same selection code [@rerank-py]. `RandomScorer` is the stand-in
for an untrained reward model, used for the `untrained_rm` condition, and
`RepeatPenaltyScorer` is explicitly labeled in its own docstring as a demo
stub — "not David's rules" — rather than the project's real rule-based
filter [@rerank-py]. `rerank_step(url, model, prefix, scorer, n=8, ...)`
wraps sampling and selection into one call for a single agent step and
returns the chosen message, a `StepLog` recording every candidate's commands
and scores, and the raw candidate messages themselves, which the docstring
notes are kept because they are "the raw material for pairs" used later in
labeling [@rerank-py].

This sample/score/argmax machinery is the concrete realization of what
[Selector Arms](../../concepts/selector-arms) calls a swappable selector:
the project's experimental control is that every arm runs the same harness
and differs only in which scorer (or which policy weights) is plugged in,
and `select()` is the place that swap actually happens in code.

## Wired live into the agent loop

`sandboxing/agent.py`'s `RerankModel`, part of the [Rollout Loop](../harness/rollout-loop),
is the online caller. For a step, it fires `n` parallel LiteLLM queries
against the serving model — one per sampling seed — and then calls
`reranking.rerank.select()` directly on the resulting candidate messages to
pick which one actually gets appended to the trajectory, recording every
candidate's commands and scores on the chosen message's `extra["rerank"]`
field [@agent-py]. Which scorer `RerankModel` is given comes from
`make_scorer(cfg, seed)`: for the `untrained_rm` condition it returns
`rerank.RandomScorer(seed)`, and for `rm_rerank` it lazily constructs a
`reward_model.rm.RewardModel` from the configured adapter path, wrapped in
`reward_model.rm.RerankScorer`, loading the model once per process rather
than once per task [@agent-py]. `make_model()` only takes this reranking
path when `cfg.condition` is one of `RERANK_CONDITIONS =
{"untrained_rm", "rm_rerank"}`; every other condition, including `unguided`
and `dpo`, falls through to a plain single-sample model, because DPO changes
behavior by swapping the policy's weights rather than by reranking anything
at inference time [@agent-py].

## Reused offline for pair generation

`reranking/generate_candidates.py` calls the same `rerank_step()` to build
the candidate pools that later get turned into labeled preference pairs, but
for a different purpose: it is not trying to pick the best action to execute
next, since generation is building a pool of options for a human to compare,
not advancing a real trajectory. It satisfies `rerank_step()`'s scorer
requirement with a `ConstantScorer` that returns `0.0` for every candidate,
and its own comment explains why that is fine here: "candidate generation
does not rank; `rerank_step` just needs some scorer" [@generate-candidates].
The function still saves every raw candidate it samples
(`candidate_sets.jsonl`) and turns pairs of them into unlabeled two-candidate
items (`pair_items.jsonl`), which is where the human-labeled pairs that both
[Reward Model](reward-model) and DPO train on originate; the full annotation
process after candidates are generated is covered in
[Labeling Pipeline](../evaluation/labeling-pipeline).

Because both callers share the exact same `select()` function, a bug fix or
a change to the tie-breaking or minimum-over-turn rule in `rerank.py`
automatically applies to every arm that reranks and to the candidate pools
used for labeling, which is also why `rerank.py`'s own `selftest()` function
exercises `select()` directly against hand-built fake candidates rather than
requiring a running server [@rerank-py].
