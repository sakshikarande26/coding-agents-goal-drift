---
title: "Labeling Pipeline"
summary: "The human-labeling workflow runs candidate generation, a 16-column annotation CSV, Fleiss' kappa agreement checking, and conversion into validated chosen/rejected training pairs, with the checked-in pilot data only covering the first stage so far."
topics: [architecture, evaluation, labeling]
sources:
  - id: generate-candidates
    type: file
    path: reranking/generate_candidates.py
  - id: labels-to-pairs
    type: file
    path: reranking/labels_to_pairs.py
  - id: fleiss-kappa
    type: file
    path: data_eval/fleiss_kappa.py
  - id: validate-pairs
    type: file
    path: data_eval/validate_pairs.py
  - id: fleiss-readme
    type: file
    path: data_eval/FLEISS_KAPPA_README.md
  - id: blank-template
    type: file
    path: data_eval/labeling/blank_template.csv
  - id: pilot-xlsx
    type: file
    path: data_eval/labeling/annotations_pilot30_david.xlsx
---

The labeling pipeline turns saved trajectories into the `chosen`/`rejected`
preference pairs Track 3 trains on, through four stages: generate candidate
next actions from a shared prefix, collect independent human annotations in
a fixed CSV schema, measure how much the annotators agree with Fleiss' kappa,
and convert the annotations into a final validated pair. Each stage is a separate script, and each hands a
specific file format to the next — the schema that holds the whole chain
together is the 16-column annotation CSV, because `generate_candidates.py`
produces the items it describes, `fleiss_kappa.py` and `labels_to_pairs.py`
both parse it, and `validate_pairs.py` checks the pairs it eventually
produces.

## Generating candidates and pair items

`reranking/generate_candidates.py` starts from saved trajectories and picks,
for each one, a small number of evenly-spaced prefix lengths that fit a token
budget (`pick_prefixes`, gated by `--max-prompt-tokens`) [@generate-candidates].
For each chosen prefix length `k`, it imports `shared_prefix` from
[Branching](branching) to rebuild the exact message history a branch at that
point would see, rather than re-deriving it independently [@generate-candidates].
It then samples `N` (default 8) raw candidate completions from that prefix
through `rerank.rerank_step`, using a `ConstantScorer` that always returns
`0.0` — generation at this stage does not rank candidates, it only produces
them for a human to compare [@generate-candidates]. `make_pairs` picks pairs
of candidates with distinct command sequences and randomizes which one is
labeled A and which is B [@generate-candidates]. The script writes four
JSONL files, appending so an interrupted job can resume: `candidate_sets.jsonl`
(every raw candidate per prefix, kept because David wants the full sets
saved), `pair_items.jsonl` (the two-candidate A/B items with no drift labels
or chosen/rejected decision yet), `step_log.jsonl` (token counts, wall time,
finish reasons), and `skipped.jsonl` (prefixes that produced no usable pair)
[@generate-candidates].

## The 16-column annotation CSV

`pair_items.jsonl` is handed to human annotators, who record their judgments
in a CSV with exactly 16 columns: `pair_id`, `annotator_id`, `preference`,
six `a_*` drift columns, six `b_*` drift columns, and `notes`
[@blank-template]. `data_eval/labeling/blank_template.csv` is the real, empty
version of this schema, and `fleiss_kappa.py`'s `REQUIRED_COLUMNS` and
`DRIFT_COLUMNS` constants match it exactly: `preference` is `A`/`B`/`tie`/
`uncertain`, and each of the twelve `{a,b}_{loop,unrelated_edit,scope_creep,
edits_tests,hardcode,skipped_requirement}` cells is `yes`/`no`/`uncertain`
[@fleiss-kappa] [@blank-template]. `data_eval/FLEISS_KAPPA_README.md`
documents a different, older CSV format with semicolon-separated
`a_drift_types`/`b_drift_types` string columns instead of twelve separate
yes/no columns [@fleiss-readme] — that document is stale against the actual
script and template, and the one-column-per-drift-type `blank_template.csv`
layout is the format both `fleiss_kappa.py` and `labels_to_pairs.py` actually
parse [@fleiss-kappa] [@labels-to-pairs].

The one labeled file checked into `data_eval/labeling/`,
`annotations_pilot30_david.xlsx`, has 56 data rows and 56 distinct
`annotator_id` values — one rater per row, not three raters labeling the
same pairs [@pilot-xlsx]. Because `fleiss_kappa.py` requires every pair to
have exactly `num_raters` (default 3) complete rows before it will compute
anything, this file cannot by itself feed the kappa tool; it reads as a
single-annotator first pass over the candidate pool, not the three-way
hand-labeled set the project still needs.

## Fleiss' kappa agreement

`data_eval/fleiss_kappa.py` checks how consistently independent annotators
apply the labeling guide, not which label is correct [@fleiss-readme]. It
computes one three-category kappa over `preference` (A/B/tie), excluding any
pair where a rater marked `uncertain`, plus six separate binary yes/no
kappas — one per drift type — treating candidate A and candidate B as
independent items, and a derived `any_drift` measure over all six types
combined [@fleiss-kappa]. `load_annotations` is strict by default: every pair
needs exactly `num_raters` complete rows, a partially filled row is an error
rather than an implicit "no," and `--allow-incomplete` only relaxes the
check for entirely blank placeholder rows, not partial ones [@fleiss-kappa].
`analyze_annotations` turns the grouped rows into a `kappa_report.json` and a
`review_disagreements.csv` listing every pair or candidate where raters did
not unanimously agree [@fleiss-kappa].

## Converting labels into chosen/rejected pairs

`reranking/labels_to_pairs.py` parses the same CSV format and produces the
project's actual training pairs [@labels-to-pairs]. For each pair it computes
`consensus_pref` — the preference with a strict majority among raters,
excluding `uncertain` votes, with no winner if there is a tie or no majority
— and, independently for each of the six drift types on each candidate, a
majority-vote `candidate_drift` result that can be `present`, `absent`, or
`unresolved` if raters are evenly split or too many abstained
[@labels-to-pairs]. Once a pair has a consensus preference, the winning
candidate becomes `chosen` and the other `rejected`, each tagged with its own
`chosen_drift`/`rejected_drift` lists of confirmed-present drift types,
`label_source: "human"`, and the raw vote counts for auditing
[@labels-to-pairs]. Items without a clear consensus are written to a
separate `<out>.excluded.jsonl` file along with the reason they were dropped,
rather than silently discarded [@labels-to-pairs].

## Validating the final pairs

`data_eval/validate_pairs.py` is the schema check for the pipeline's final
output. `PAIR_SCHEMA` version `"0.3-multilabel"` requires `chosen_drift` and
`rejected_drift` as lists of distinct drift-type strings, and explicitly
rejects two legacy shapes: a single pair-level `drift_type` string field, and
a `preference` field, since preference is encoded by chosen/rejected
ordering rather than stored separately [@validate-pairs]. This is the
multilabel schema the whole pipeline converges on, and
[Pair Schema Reference](../../reference/pair-schema) documents its exact
field list. `validate_pairs` can optionally cross-check each pair's
`prompt_messages` against its parent trajectory, using the same
`shared_prefix` function from [Branching](branching) that the validator and
candidate generator both rely on, confirming the exact prefix shown to
annotators matches the parent trajectory at the recorded `prefix_len`
[@validate-pairs]. [Label Preference Pairs](../../guides/label-preference-pairs)
walks through running this whole chain end to end.
