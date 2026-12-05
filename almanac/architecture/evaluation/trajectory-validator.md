---
title: "Trajectory Validator"
summary: "validate_trajectories.py defines the trajectory schema other packages import rather than copy, and create_manifest cross-checks every branch's prefix against its parent's using the same branching logic the harness and pair generation rely on."
topics: [architecture, evaluation, schema]
sources:
  - id: validator
    type: file
    path: data_eval/validate_trajectories.py
  - id: manifest-v1
    type: file
    path: data_eval/manifest_test.json
  - id: manifest-v2
    type: file
    path: data_eval/manifest_test2.json
  - id: sample-traj
    type: file
    path: data_eval/traj_fca11627_seed0.json
  - id: context
    type: file
    path: CONTEXT.md
---

`data_eval/validate_trajectories.py` is the schema contract for a saved
rollout. CONTEXT.md states the project's decision plainly: "the validator is
the contract," and other code is expected to conform to it rather than
maintain its own idea of what a trajectory record looks like [@context].
That is why `TRAJECTORY_SCHEMA`'s structure, not a shared `schema.py`, ends up
being the actual source of truth — the harness's trajectory-writing code
imports this module's enums and validation function directly instead of
re-declaring them. [Trajectory Persistence](../harness/trajectory-persistence)
is the harness-side consumer of that contract, and
[Schema Is the Contract](../../decisions/schema-is-the-contract) records the
decision that put the validator in this position.

## CONDITIONS and SPLITS

`CONDITIONS` is the enum of experiment arms a trajectory's `condition` field
must belong to: `unguided`, `untrained_rm`, `rule_filter`, `rm_rerank`, `dpo`
[@validator]. A comment directly above the set calls these names
"provisional... based on the five conditions in the project plan" and asks
two specific teammates to confirm the exact strings before production runs
[@validator] — this enum is still treated as unsettled, not finalized. Two
further condition names, `random_n` and `branch`, were proposed additions in
CONTEXT.md but have not been added to the set the validator actually enforces
[@context]. `SPLITS` is smaller and more settled: `train`, `heldout`,
`verified` [@validator].

## The required and optional field lists

`TRAJECTORY_SCHEMA["required_fields"]` is the schema's real body, currently at
version `"1.3-audited"` [@validator]. It requires identity fields (`traj_id`,
`task_id`, `split`, `repo`, `docker_image`), run configuration
(`condition`, `model`, nested `sampling` with `temperature`, `top_p`,
`presence_penalty`, `seed`, plus `thinking` and `step_limit`), a nested
`versions` object with `model_revision` and `chat_template_hash`, outcome
fields (`finished_at`, `exit_status`, `steps`, `resolved`, `tests_matched`,
`test_summary`, `patch`, `files_touched`, `ref_patch_files`), and the branch
identity fields `parent_traj_id`, `branch_step`, and the verbatim `messages`
array [@validator]. `optional_fields` holds `prefix_message_count`, for
disambiguating a prefix boundary when a no-tool-call reply makes the cut
point ambiguous, and `decision_steps`, described in the schema itself as
"optional, provisional candidate/scores/chosen_idx logging; needs Track 1
contract" [@validator] — reranking's per-step logging has not yet been folded
into a required field.

What the schema does *not* require is as informative as what it does. It has
no `sampling.top_k`, `max_repeats`, `seconds`, `error`, or `tools` fields,
all of which CONTEXT.md's own trajectory-schema sketch lists [@context] —
the validator and that narrative document have already diverged. It also
checks `model_revision` and `chat_template_hash` only nested under
`versions`, never as top-level fields, even though the harness mirrors them
to the top level as well; the validator tolerates that as an unchecked extra
field rather than rejecting it [@validator]. [Trajectory Schema
Reference](../../reference/trajectory-schema) lists the full field table.

## create_manifest and the branch-prefix cross-check

`create_manifest(source, allow_missing_parents=False)` is the batch entry
point: it validates every record's own fields with `validate_trajectory`,
then, for any record with a non-null `parent_traj_id`/`branch_step`, cross-
checks it against its parent [@validator]. The cross-check requires the
child's `task_id` and `split` to match the parent's, then calls
`shared_prefix` from [Branching](branching) independently on the parent's and
the child's `messages`, using the same `branch_step`, and raises an error if
the two resulting slices are not byte-for-byte identical [@validator]. This
is the concrete form of the invariant Branching describes in the abstract:
a branch's prefix is not allowed to silently diverge from the history it
claims to have replayed. A missing parent is a hard error by default; passing
`--allow-missing-parents` downgrades it to a warning for validating a partial
batch that does not yet include every branch's parent file [@validator].

## The stale sample manifests

`manifest_test.json` and `manifest_test2.json` are checked-in sample outputs
from an older run of this tool, and both embed schema version `"1.1"` with a
shorter, looser required-fields list than the current `"1.3-audited"` schema
[@manifest-v1] [@manifest-v2]. `manifest_test2.json` records validating
`traj_fca11627_seed0.json` and lists exactly ten missing-field errors:
`traj_id`, `problem_statement`, `split`, `thinking`, `parent_traj_id`,
`branch_step`, `versions.model_revision`, `versions.chat_template_hash`,
`files_touched`, `ref_patch_files` [@manifest-v2] — this is the "10 missing
fields" result CONTEXT.md's Track 2 section references for the first version
of the trajectory format [@context]. Running the current validator against
the actual `traj_fca11627_seed0.json` file still in the repository reproduces
the identical ten errors, plus one new warning for a `finished_at` timestamp
with no UTC offset [@sample-traj] [@validator]. The sample file was never
regenerated to pass even the schema it is checked in next to, which is worth
treating as a known gap in the repository's fixtures rather than glossing
over: a reader should not assume this file demonstrates a valid trajectory.
