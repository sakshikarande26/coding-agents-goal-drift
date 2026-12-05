---
title: "Branching"
summary: "branching.py defines branch_step as completed assistant+tool turns rather than raw messages, and its shared_prefix function is the single slicing logic both the trajectory validator and pair generation call to agree on exactly where a branch starts."
topics: [architecture, evaluation, labeling]
sources:
  - id: branching-module
    type: file
    path: data_eval/branching.py
---

`data_eval/branching.py` answers one precise question: given a saved
trajectory and an integer `branch_step`, what exact slice of its `messages`
list is the shared prefix a branch replayed from? [Trajectory and
Branching](../../concepts/trajectory-and-branching) introduces why the
project needs that question answered precisely — reproducing a point in a
rollout in a fresh container requires an unambiguous cut point, not an
approximate one. This module is where that precision becomes code, and two
functions, `completed_step_endpoints` and `shared_prefix`, are the single
implementation that every other piece of code calling `branch_step` depends
on.

## branch_step counts turns, not messages

The module docstring states the rule directly: `branch_step` counts
completed assistant/tool *turns*, not assistant messages. A turn may make
multiple tool calls, and all of its tool responses must arrive before the
turn counts as complete; a no-tool-call assistant response does not
increment `branch_step` at all [@branching-module]. `completed_step_endpoints`
is the function that walks a raw `messages` list and enforces this: it tracks
a `pending` set of tool-call IDs opened by the most recent assistant turn,
and only appends a turn's end-of-slice index once every pending ID has been
matched by a `tool`-role response [@branching-module]. It is deliberately
strict about malformed histories along the way — a new assistant reply
arriving before the previous turn's tool calls all returned, a tool response
with no matching pending call, or a duplicate tool-call ID are all reported
as protocol issues rather than silently absorbed [@branching-module]. One
exception is carved out on purpose: mini-SWE-agent sometimes represents a
failed action-generation attempt as a synthetic `tool`-role message with no
real tool call behind it and no `tool_call_id`, and the function recognizes
that specific shape (`no_call_feedback_possible`) and skips it rather than
flagging it as an orphaned response [@branching-module].

## shared_prefix: turning the count into an exact slice

`shared_prefix(messages, branch_step, prefix_message_count=None)` turns a
`branch_step` integer back into a concrete list slice. `branch_step == 0` is
the base case: it returns everything before the first assistant message,
and treats any non-context role (not `system`, `user`, or `developer`)
appearing before that first assistant message as an error, since nothing
should have happened yet [@branching-module]. For `branch_step > 0`, it calls
`completed_step_endpoints` with `stop_after=branch_step` and slices the
message list up to the end of the Nth completed turn [@branching-module].

The turn-counting rule has a known blind spot the function itself documents:
a no-tool-call assistant reply does not move `branch_step` forward, so
`branch_step` alone cannot locate a prefix boundary that falls immediately
after one [@branching-module]. `prefix_message_count` is the escape hatch —
an optional, end-exclusive raw-message index that, when supplied,
`shared_prefix` uses directly, but only after independently re-counting
completed turns in that exact slice and confirming the count matches
`branch_step` [@branching-module]. That cross-check means
`prefix_message_count` cannot be used to silently claim a different
`branch_step` than the messages actually support — the two fields have to
agree, or `shared_prefix` returns an error instead of a slice.

## One function, two independent consumers that must agree

`shared_prefix` is called from two places that need to agree on exactly the
same boundary for different reasons. [Trajectory
Validator](trajectory-validator)'s `create_manifest` calls it twice per
branch record — once on the parent's `messages`, once on the child's — and
requires the two resulting slices to be identical before accepting the
branch as valid [@branching-module]. [Labeling Pipeline](labeling-pipeline)'s
candidate-generation step calls the same function to rebuild the exact
prefix a set of candidate next actions was sampled from, so that the prompt
shown to human annotators is provably the same history the policy model saw.
Because both call sites share this one implementation rather than each
maintaining their own prefix logic, a change to how turns are counted
automatically stays consistent between validating a branch after the fact and
generating one in the first place.
