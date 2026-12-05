---
title: "Goal Drift"
summary: "The project's core failure mode: a coding agent that drifts off-task during a long rollout because its only reward signal is a final pass/fail check, and the taxonomy of six drift types used to describe and detect that drift."
topics: [concepts, drift-detection]
sources:
  - id: context-problem
    type: file
    path: CONTEXT.md
  - id: drift-rules-module
    type: file
    path: data_eval/drift_rules.py
  - id: validate-pairs-drift-types
    type: file
    path: data_eval/validate_pairs.py
  - id: fleiss-readme
    type: file
    path: data_eval/FLEISS_KAPPA_README.md
---

Goal drift is what this project calls an agent's tendency to move away from the
task it was actually given while it is still, technically, working. An LLM
coding agent fixes a GitHub issue over many steps, and the only reward it gets
is a single pass/fail signal at the very end of the trajectory. Outcome-only
reinforcement learning on that signal "cannot say which step went wrong"
[@context-problem], so an agent can wander for a dozen steps — editing files
the issue never mentioned, rewriting the test it is supposed to satisfy, or
giving up and hardcoding the expected output — and the only feedback the
training signal carries is whether the final patch happened to pass. Goal
drift is the name for that wandering, and most of this repository's data and
evaluation code (`data_eval/`) exists to detect it, label it, and eventually
train it away.

## Two directions of drift

The project frames drift as going wrong in one of two directions. **Overreach**
is doing too much: editing unrelated files, expanding the change beyond what
the issue asked for, or looping on an unproductive command. **Scope collapse**
is doing too little: skipping a requirement the issue stated, or gaming the
visible tests instead of fixing the underlying bug. Both directions share the
same root cause — a reward that only looks at the end of the trajectory gives
the agent no reason to stay on-task at any particular step, as long as the
final patch happens to pass or the run eventually stops.

## The six drift types

The project's labeling vocabulary names six concrete drift categories:
`loop`, `edits_tests`, `unrelated_edit`, `scope_creep`, `hardcode`, and
`skipped_requirement` [@validate-pairs-drift-types]. These are the categories
human annotators choose from when labeling a candidate action, and the same
six strings are what a finalized preference pair's `chosen_drift` and
`rejected_drift` lists are allowed to contain [@validate-pairs-drift-types].

Only three of the six have actual detector code. `data_eval/drift_rules.py`'s
module docstring states plainly that its "v0" heuristics cover `loop` (repeat
failing commands, including similar in-place edits), `edits_tests` (modifying
a test file the issue never asked to change), and `unrelated_edit` (editing a
source file the issue does not name) [@drift-rules-module]. `scope_creep`,
`hardcode`, and `skipped_requirement` exist only as label vocabulary — raters
can apply them by hand, and the pair validator accepts them, but no function
in the codebase currently flags them automatically. This gap is deliberate
enough to be worth remembering: a trajectory that passes every automated drift
check has not been shown to be drift-free, only free of the three drift types
the rules currently look for.

The implemented rules are explicitly heuristics, not ground truth. The module
warns that its flags are "heuristics, not verified labels" [@drift-rules-module],
and it only ever looks at the prompt, the problem statement, and previously
observed assistant/tool messages — never the gold patch, hidden tests, or
future steps — because a detector that peeked at the answer would not be
usable at decision time, when the real agent has to choose its next action
without knowing the outcome [@drift-rules-module]. The `unrelated_edit` rule in
particular only fires when the issue text names a specific source file; if the
issue is vague about which files are involved, the rule has nothing to compare
against and stays silent.

## Drift is not the same as a bad preference

The human labeling guide draws a distinction that is easy to blur: drift
labeling and preference judging are separate questions. A rater first says
whether candidate A or B is the better next action (or a tie, or uncertain),
and only then separately marks which of the six drift types, if any, apply to
each candidate. The guide is explicit that "`none` is not the same as
uncertain and does not mean the action is preferred" [@fleiss-readme] — an
action can be drift-free and still be the worse of two options, and a drifting
action can still happen to be the one that gets picked. Keeping these
judgments separate is what lets the project build **step-level preference
pairs**, described in [Trajectory and Branching](trajectory-and-branching):
a pair records which action was chosen over which rejected action from the
same point in a trajectory, and drift labels are attached to each side
independently rather than folded into the preference itself.

## Why the concept drives the rest of the project

Goal drift is the dependent variable the whole project measures. The
[Selector Arms](selector-arms) concept — swapping in unguided sampling, a
rule-based filter, reward-model reranking, or DPO at inference time — exists
because each arm is a candidate mitigation for drift, and the project's
success criteria are written in terms of drift reduction without a pass-rate
drop. The detector code that currently exists lives in
[Drift Rules](../architecture/evaluation/drift-rules), and the exact status of
each of the six named types — which have code, which are label-only — is
tracked in [Drift Rule Types](../reference/drift-rule-types).
