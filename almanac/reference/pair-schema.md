---
title: "Pair Schema Reference"
summary: "Exact field list and validation rules for finalized chosen/rejected preference pairs, as enforced by data_eval/validate_pairs.py's PAIR_SCHEMA (version \"0.3-multilabel\")."
topics: [reference, evaluation, labeling]
sources:
  - id: validate-pairs
    type: file
    path: data_eval/validate_pairs.py
  - id: fleiss-readme
    type: file
    path: data_eval/FLEISS_KAPPA_README.md
---

`data_eval/validate_pairs.py` defines `PAIR_SCHEMA`, the exact shape a
finalized `chosen`/`rejected` preference pair must have before it can be used
to train the reward model or DPO. The schema is versioned `"0.3-multilabel"`:
every pair carries `chosen_drift` and `rejected_drift` as lists of drift-type
strings rather than a single pair-level label, and `validate_pair()` actively
rejects two older, now-redundant shapes — a single `drift_type` field and a
separate `preference` field — so a pair produced against an outdated
convention fails loudly instead of silently losing information
[@validate-pairs]. This page is the field-by-field lookup for that schema;
the workflow that produces pairs in this shape is covered in
[Labeling Pipeline](../architecture/evaluation/labeling-pipeline) and
[Label Preference Pairs](../guides/label-preference-pairs).

## Required fields

`validate_pair()` requires all of the following on every pair record
[@validate-pairs]:

| Field | Expected value |
|---|---|
| `pair_id` | non-empty string, unique within the batch |
| `task_id` | non-empty string |
| `parent_traj_id` | non-empty string linking to the parent trajectory |
| `prefix_len` | integer >= 0; completed assistant+tool turns in the parent |
| `prompt_messages` | verbatim array of raw shared-history message objects |
| `chosen` | non-empty assistant completion (string, or an assistant message object) |
| `rejected` | non-empty assistant completion (string, or an assistant message object) |
| `chosen_drift` | list of distinct drift-type strings; `[]` means no identified drift |
| `rejected_drift` | list of distinct drift-type strings; `[]` means no identified drift |
| `label_source` | `"auto"` or `"human"` |
| `split` | `"train"`, `"heldout"`, or `"verified"` |

`chosen` and `rejected` cannot be identical, and when either is given as a
message object it must have `role: "assistant"` and at least one of
`content`, `tool_calls`, or `reasoning_content` [@validate-pairs].

## Optional fields

| Field | Expected value |
|---|---|
| `chosen_idx` | integer >= 0; must accompany `rejected_idx` |
| `rejected_idx` | integer >= 0; must accompany `chosen_idx`, and must differ from it |
| `prefix_message_count` | integer >= 0; disambiguates prefix boundaries when a turn has no tool call |
| `chosen_traj_id` | non-empty string, for provenance |
| `rejected_traj_id` | non-empty string, for provenance |

## The drift-type lists

`chosen_drift` and `rejected_drift` are validated by `_validate_drift_list()`
against a fixed vocabulary, `DRIFT_TYPES`: `loop`, `edits_tests`,
`unrelated_edit`, `scope_creep`, `hardcode`, and `skipped_requirement`
[@validate-pairs]. Each entry must be a string from that set, and duplicate
entries within one list are rejected — the list only records which distinct
drift types are confirmed present, not how many raters flagged them
[@validate-pairs]. An empty list is a legitimate value: it is how a pair
records that no drift was identified for that candidate, not an omission.
`PAIR_SCHEMA`'s own notes are explicit that the strings `"none"` and
`"uncertain"` must never appear in a finalized drift list; unresolved
judgments belong in annotation data, not in a pair that is being treated as
final [@validate-pairs].

## Rejected legacy fields

Two fields cause an unconditional validation error if present at all, not
just if malformed [@validate-pairs]:

- **`drift_type`** — the deprecated single pair-level label. The error
  message is explicit: `"deprecated single pair label; use chosen_drift and
  rejected_drift lists"`. A pair producer that still emits one string per
  pair instead of the two per-candidate lists will fail validation outright.
- **`preference`** — rejected because preference is already encoded by which
  candidate is `chosen` and which is `rejected`; a separate `A`/`B`/`tie`/
  `uncertain` field would be redundant at best and contradictory at worst.
  Ties and uncertain judgments stay in annotation data and never reach a
  finalized pair.

`data_eval/FLEISS_KAPPA_README.md` claims that `validate_pairs.py` "still
expects a single string `drift_type`" [@fleiss-readme]. That claim is stale:
the code in this repository requires the `chosen_drift`/`rejected_drift` list
schema and explicitly rejects a `drift_type` field if one is supplied
[@validate-pairs]. Treat the code, not that README line, as the current
contract.

## Cross-checking against the parent trajectory

`validate_pairs(source, trajectories=None)` can optionally verify a pair
against its parent trajectory instead of validating it in isolation. When a
`trajectories` path is supplied, it loads every parent trajectory by
`traj_id`, then for each pair checks that `task_id` and `split` match the
parent record, and reconstructs the expected prompt prefix with
`shared_prefix(parent_messages, prefix_len, prefix_message_count=...)` to
confirm that `prompt_messages` is exactly the parent history at that prefix
length — not a paraphrase or a re-derived approximation [@validate-pairs].
This check only runs when a trajectory source is passed on the command line
(`--trajectories`); without it, `validate_pairs` checks the pair schema alone.

## Running the validator

```bash
python -m data_eval.validate_pairs pairs/final/ --trajectories rollouts/
```

The validator never assigns a preference or converts raw annotations into
pairs itself — it only checks pairs that have already been finalized
[@validate-pairs]. It writes a `pair_manifest.json` report with per-record
errors and warnings, plus aggregate counts by drift type and split, and exits
non-zero if any pair is invalid [@validate-pairs].
