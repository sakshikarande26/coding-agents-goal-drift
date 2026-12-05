---
title: "Schema Is the Contract"
summary: "The trajectory validator in data_eval is the single source of truth for the schema; other packages import its enums and validator instead of redefining them."
topics: [decisions, schema, harness, evaluation]
sources:
  - id: context-schema
    type: file
    path: CONTEXT.md
  - id: sandboxing-config
    type: file
    path: sandboxing/config.py
  - id: sandboxing-trajectory
    type: file
    path: sandboxing/trajectory.py
  - id: pyproject
    type: file
    path: pyproject.toml
---

Two packages in this repo touch the trajectory format: `sandboxing/`, which
generates trajectories, and `data_eval/`, which analyzes and validates them.
Rather than let each package carry its own copy of the field list and allowed
values, the project decided that `data_eval`'s validator is the one
authoritative definition of the schema, and every other package imports it
instead of redefining it. The decision is stated directly in `CONTEXT.md`'s
section 6: "The validator is the contract. The generating script conforms to
it through `finalize()`. Put the field list and types in one shared
`schema.py` that both import, so they cannot drift apart" [@context-schema].
In the actual code there is no file literally named `schema.py` — the shared
object is `data_eval/validate_trajectories.py`'s `CONDITIONS`, `SPLITS`, and
`validate_trajectory` function — but the substance of the decision, that
`sandboxing/` must import rather than copy, is exactly what was built.

## Context

Before this decision, the project had gone through three notebook versions
(v1 through v3) that each grew the trajectory format informally. David, who
owns [Trajectory Validator](../architecture/evaluation/trajectory-validator),
was building drift-detection rules and a schema validator on Track 2 at the
same time Sakshi was rewriting the rollout harness into the `sandboxing/`
package for Track 3. If each side kept its own list of allowed `condition`
values, `split` values, and required fields, a change on one side (adding a
drift category, for instance) could silently leave the other side's writer
producing records the validator would reject, or its validator accepting
records the writer never actually produces. CONTEXT.md records that the v1
trajectory format already failed this validator on ten missing fields before
v3/v4 added them [@context-schema], which is the kind of drift this decision
was meant to prevent for good.

## Decision

`sandboxing/` imports its allowed values and its validation function directly
from `data_eval`, instead of maintaining parallel definitions. `config.py`
imports `CONDITIONS` and `SPLITS` from `data_eval.validate_trajectories` with
a comment making the intent explicit: "David's validator is the contract:
take the allowed values from it, never copy them" [@sandboxing-config]. These
values gate every run before it starts — `load_config` rejects a config whose
`split` or `condition` is not in David's sets, and rejects a `sampling` block
missing the keys David's validator requires [@sandboxing-config].

`trajectory.py` goes further and imports the validator function itself,
`validate_trajectory`, again with a comment pointing back to the same rule:
"David's validator is the contract. `finalize()` calls it; never copy its
field list" [@sandboxing-trajectory]. `finalize()` is the function every
generated trajectory passes through before it is written to disk: it fills
in defaults, reconciles old field names from earlier notebook versions, then
calls `validate_trajectory(t)` and raises `InvalidTrajectory` if the result
has any errors [@sandboxing-trajectory]. This makes the contract enforced,
not just documented — a trajectory that does not pass David's validator is
never saved, regardless of what the harness code believes a valid trajectory
looks like.

The import itself is possible only because of a packaging choice:
`pyproject.toml`'s `[tool.setuptools]` block lists `packages = ["sandboxing",
"data_eval"]` with the comment "data_eval installed so we can import his
validator" [@pyproject]. This is the literal mechanism that turns "don't copy
the schema" from a convention into something Python can actually do: both
packages are installed into the same environment so one can import from the
other. The dependency runs one way only — `sandboxing` imports from
`data_eval`, never the reverse — so the harness depends on the evaluation
package's contract, not the other way around.

## Consequences

Because the validator is the single place the schema lives, adding or
changing an allowed value (a new `condition`, for example) requires a change
in exactly one file, `data_eval/validate_trajectories.py`, and both packages
pick it up automatically. This is why CONTEXT.md's open items list adding
`random_n` and `branch` to `CONDITIONS` as a one-line ask for David rather
than a change that also needs to be mirrored in `sandboxing/` [@context-schema].
It also means `sandboxing/` cannot run at all if `data_eval` is not
installed in the same environment, which is a real coupling between the two
tracks' packages, not just a documentation convention.

The decision only binds the code path that actually imports the validator.
CONTEXT.md's own section 8 sketch of the trajectory schema lists fields such
as `tools`, `candidates_per_step`, and top-level `model_revision` and
`chat_template_hash` that the validator does not actually require
[@context-schema] [@sandboxing-trajectory]. The "import, don't copy" rule
held at the code level — `sandboxing/config.py` and `trajectory.py` never
redefine the validator's field list — but it did not stop the narrative
documentation from describing a schema that has since drifted out of sync
with what the validator enforces. The contract that matters for whether a
trajectory gets saved is the imported validator, not the prose description
of it.

See [Trajectory Validator](../architecture/evaluation/trajectory-validator)
for how the validator itself is structured, [Trajectory Persistence](../architecture/harness/trajectory-persistence)
for how `finalize()` and `save()` fit into the harness's write path, and
[Trajectory Schema Reference](../reference/trajectory-schema) for the exact
fields the validator checks.
