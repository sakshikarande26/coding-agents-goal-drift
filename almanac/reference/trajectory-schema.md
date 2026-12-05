---
title: "Trajectory Schema Reference"
summary: "Exact lookup for the trajectory JSON's required and optional fields, the CONDITIONS/SPLITS enums, and where saved trajectories differ from CONTEXT.md's schema sketch."
topics: [reference, evaluation, schema]
sources:
  - id: validator
    type: file
    path: data_eval/validate_trajectories.py
  - id: trajectory-py
    type: file
    path: sandboxing/trajectory.py
  - id: context-md
    type: file
    path: CONTEXT.md
---

Every rollout the harness runs is saved as one trajectory JSON. The schema
that decides whether that JSON is valid lives in
`data_eval/validate_trajectories.py`, version `"1.3-audited"` of the
`TRAJECTORY_SCHEMA` dict, and `sandboxing/trajectory.py`'s `finalize()` is the
only code path allowed to call it before a file is written to disk
[@validator] [@trajectory-py]. This page is the exact lookup for that
schema's required and optional fields, the `CONDITIONS` and `SPLITS` enums it
enforces, and the places where the schema the code actually checks differs
from the field list `CONTEXT.md` section 8 sketched out as the "agreed
fields" [@context-md].

## CONDITIONS and SPLITS

`CONDITIONS = {"unguided", "untrained_rm", "rule_filter", "rm_rerank", "dpo"}`
and `SPLITS = {"train", "heldout", "verified"}` [@validator]. The module
docstring calls the condition names "provisional... based on the five
conditions in the project plan" and asks for confirmation before production
runs [@validator]. `rule_filter` passes schema validation but has no matching
branch in the harness's model/scorer selection, so setting `condition:
rule_filter` runs silently as plain `unguided` sampling (N=1) rather than
actually filtering with the drift rules — see the
[Drift Rule Types Reference](drift-rule-types) for what those rules can and
cannot detect. `CONTEXT.md` section 8 proposes adding `random_n` and `branch`
to this enum (`branch_from()` needs `branch`), but neither name is in the
`CONDITIONS` set the validator actually enforces [@context-md] [@validator].

## Required fields

`validate_trajectory()` requires: `traj_id`, `task_id`, `split`, `repo`,
`docker_image`, `problem_statement`, `condition`, `model`,
`sampling` (an object with `temperature`, `top_p`, `presence_penalty`, and
`seed`), `thinking`, `step_limit`, `versions` (an object with
`model_revision` and `chat_template_hash`), `finished_at`, `exit_status`,
`steps`, `resolved`, `tests_matched`, `test_summary`, `patch`,
`files_touched`, `ref_patch_files`, `parent_traj_id`, `branch_step`, and
`messages` [@validator]. A few of these carry extra contract rules worth
knowing before writing new code against them:

- `steps` is an integer count of assistant messages, not an array, and the
  validator warns (does not error) if that count disagrees with the number
  of assistant-role messages actually found in `messages` [@validator].
- `parent_traj_id` and `branch_step` must both be null or both be set
  together; a branch's `branch_step` counts completed assistant+matching-
  tool-response turns in the shared parent prefix, which can differ from a
  raw assistant-message count [@validator].
- `tests_matched` must match the pattern `matched/total`, e.g. `"13/14"`,
  with `matched <= total` [@validator].
- `versions.model_revision` and `versions.chat_template_hash` are required
  only nested under `versions`, not as top-level fields [@validator].

## Optional fields

Two fields are explicitly optional: `prefix_message_count` (an exact,
end-exclusive prefix boundary used to disambiguate branches when no-tool-call
replies make the boundary ambiguous) and `decision_steps`, which the schema
dict itself marks "optional, provisional candidate/scores/chosen_idx
logging; needs Track 1 contract" [@validator]. No trajectory in the current
harness populates a top-level `decision_steps` array; reranking data is
instead stored per-message, under each assistant message's own `extra.rerank`
key, not as a separate array.

## Where the real schema differs from CONTEXT.md's sketch

`CONTEXT.md` section 8 lists an "agreed fields" sketch for the trajectory
schema that does not exactly match what `validate_trajectories.py` checks
or what `trajectory.py`'s `finalize()` actually saves [@context-md]
[@validator] [@trajectory-py]. Treat `CONTEXT.md` as stated intent, not
current behavior, here:

| CONTEXT.md section 8 names it | What the validator actually requires/knows about |
|---|---|
| `sampling.top_k` | Not required and not checked. `SAMPLING_KEYS` only covers `temperature`, `top_p`, `presence_penalty`, plus `seed` separately [@validator]. The YAML presets in `pilot.yaml` and `cook_8b.yaml` do carry a `top_k`, but the validator never looks at it — see the [CLI and Config Reference](cli-and-config). |
| `max_repeats` | Not part of the trajectory schema at all; it is a `Config` field (see the [CLI and Config Reference](cli-and-config)), not a required trajectory field [@validator]. |
| `model_revision`, `chat_template_hash` (top level) | The validator checks these only nested under `versions{}`. `finalize()` does mirror them to the top level of the saved JSON anyway, "as in CONTEXT.md section 8," but the validator tolerates that top-level copy as an extra field rather than requiring it [@trajectory-py] [@validator]. |
| `seconds` | Not required and not checked by the validator, though `run_one()` computes and stores it and `drift_indicators()` reads it back for the summary table [@trajectory-py]. |
| `error` | Not required and not checked; `finalize()` defaults it to `null` via `setdefault` before validation [@trajectory-py]. |
| `tools` | Not part of the checked schema at all. |
| `candidates_per_step` | No such field exists anywhere in the actual schema. The closest analog is the optional, explicitly provisional `decision_steps` field, and in practice the harness stores this kind of per-decision data under each assistant message's `extra.rerank` key instead of as a top-level array [@validator]. |

One field moves the other way: `files_created` (computed from
`grading.new_files(patch)`) is present in real saved trajectories via
`run_one()` and is sorted/deduplicated by `finalize()` alongside
`files_touched` and `ref_patch_files`, but it appears in neither
`CONTEXT.md`'s sketch nor the validator's required or optional field lists
[@trajectory-py] [@context-md] [@validator]. It is tolerated by the validator
as an unrecognized extra key, the same way the mirrored top-level
`model_revision`/`chat_template_hash` are.

## finalize() as the save-time gate

`finalize()` is the only place a trajectory is checked before it reaches
disk: it serializes the draft through `json.loads(json.dumps(..., default=str))`
to validate the exact JSON form that will be saved, fills `parent_traj_id`,
`branch_step`, and `error` with `None` defaults when absent, renames the
old `chat_template_sha256` notebook-era key to `chat_template_hash`, mirrors
`model_revision`/`chat_template_hash` to the top level, recomputes `steps`
from the assistant-message count, and only then calls `validate_trajectory()`
— raising `InvalidTrajectory` on any error and printing any warnings
[@trajectory-py]. This makes the schema the actual save-time contract rather
than a convention; see [Schema Is the Contract](../decisions/schema-is-the-contract)
for why the project chose to enforce it this way, [Trajectory Validator](../architecture/evaluation/trajectory-validator)
for how the validator itself is structured, and
[Trajectory Persistence](../architecture/harness/trajectory-persistence) for
how `run_one()` builds the draft dict that `finalize()` checks.
