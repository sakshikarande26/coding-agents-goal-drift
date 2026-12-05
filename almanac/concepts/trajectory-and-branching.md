---
title: "Trajectory and Branching"
summary: "The trajectory/step/prefix/branch_step vocabulary the project uses to describe one agent run, and branching — replaying a saved prefix to sample alternative next actions — which is the mechanism that turns one trajectory into comparable preference pairs."
topics: [concepts, labeling]
sources:
  - id: context-terms
    type: file
    path: CONTEXT.md
  - id: branching-module
    type: file
    path: data_eval/branching.py
  - id: generate-candidates
    type: file
    path: reranking/generate_candidates.py
  - id: run-py
    type: file
    path: sandboxing/run.py
---

A **trajectory** is one full agent run: every message, every tool call, every
tool output, the final patch, and the test result [@context-terms]. A
**step** is one assistant turn — a thought plus one bash command — and the
tool output it gets back [@context-terms]. A **prefix** is everything in a
trajectory up to the step being judged [@context-terms]. These three terms
only matter together because of what the project does with them: it needs to
compare two different next actions from the *same* point in a trajectory, and
"the same point" has to be defined precisely enough that a fresh container can
be made to reach exactly that point again. That precise definition is
`branch_step`, and reproducing a point from it is called **branching**:
restarting from a saved prefix and sampling different next actions
[@context-terms].

## Why branch_step counts turns, not messages

`branch_step` is defined as the number of completed assistant+tool pairs in
the shared prefix [@context-terms], and `data_eval/branching.py` is where that
definition becomes exact. Its module docstring states the rule plainly:
`branch_step` counts completed assistant/tool *turns*, not raw assistant
messages [@branching-module]. Two consequences follow from that choice, and
both exist to avoid an ambiguous cut point:

- A single assistant turn can issue multiple tool calls at once. That turn
  only counts as one completed step once *all* of its tool responses have
  arrived — a turn is "half done" is not a valid branch point
  [@branching-module].
- An assistant reply that makes no tool call at all does not increment
  `branch_step` [@branching-module]. mini-SWE-agent sometimes represents a
  failed action-generation attempt as a synthetic tool-role message with no
  real tool call behind it, and the counting logic in
  `completed_step_endpoints` treats that case as not a turn boundary, so it is
  never silently counted as progress.

`shared_prefix(messages, branch_step)` is the function that turns a
`branch_step` integer back into an exact message-list slice: it walks the raw
`messages` list and returns everything up through the end of the `branch_step`-th
completed turn [@branching-module]. `branch_step == 0` is the base case — it
returns just the system and user context that exists before any assistant
turn has happened, i.e. the state before the agent has taken any action
[@branching-module]. Because `shared_prefix` operates on the raw message list
and not on some derived summary, replaying it in a fresh container reproduces
the exact conversation state the agent saw, token for token — which matters
later, because `messages[]` is saved untruncated, including thinking content
and the exact tool observations, specifically so that DPO training can use the
exact prompt and completions the policy actually produced [@context-terms].

## Branching is what makes a preference pair comparable

A **preference pair** is `(prefix, chosen action, rejected action)`, where
both actions share the same prefix [@context-terms]. The reason this
definition is useful — rather than just picking any two actions that look
different — is that sharing a prefix controls for everything *except* the one
decision being judged. Two actions sampled from unrelated points in two
different trajectories differ in a hundred confounded ways; two actions
sampled by branching from the same saved prefix differ in exactly one way: the
action itself. That is what lets a rater, or later a reward model, judge which
of two next actions is the better (or more drift-prone) choice without the
judgment being contaminated by "the two trajectories were just in different
situations."

In practice, this is exactly how the pair-generation script works today.
`reranking/generate_candidates.py` loads already-saved trajectories, rebuilds
a prefix at a chosen `branch_step` by calling
`data_eval.branching.shared_prefix(messages, prefix_len)`, and only once that
prefix is reconstructed does it sample new candidate next actions from the
policy at that exact point [@generate-candidates]. If `shared_prefix` returns
an error — for instance because the requested cut point does not correspond to
a valid turn boundary — that prefix is skipped and logged rather than silently
used [@generate-candidates]. The harness side of this is still catching up:
`sandboxing/run.py` already reserves `parent_traj_id` and `branch_step` fields
on every saved trajectory, with a comment noting they are "set by
`branch_from()`" [@run-py], but that convenience wrapper for branching live
during a rollout (as opposed to branching after the fact from a saved
trajectory, which `generate_candidates.py` already does) was still an open
item on Sakshi's v4 task list as of the last project update.

## Where this shows up elsewhere

The branch-and-compare pattern described here is implemented in
[Branching](../architecture/evaluation/branching), which is the architecture
page for `data_eval/branching.py` itself. The live rollout loop that a
trajectory passes through step by step — including where a future `branch_from`
would hook in — is described in [Rollout Loop](../architecture/harness/rollout-loop).
The exact fields a finalized pair record must carry, including `prefix_len`
and the optional `prefix_message_count` used to disambiguate no-tool-call
prefix boundaries, are listed in [Pair Schema](../reference/pair-schema). The
motivation for building pairs this way in the first place — localizing drift
to a single step instead of judging a whole trajectory at once — is the
subject of [Goal Drift](goal-drift).
