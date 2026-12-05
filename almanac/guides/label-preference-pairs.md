---
title: "Label Preference Pairs"
summary: "Run the three-way human labeling workflow for candidate-pair preferences and drift types: fill the 16-column CSV, check agreement with fleiss_kappa.py, then convert consensus labels into validated training pairs."
topics: [guides, evaluation, labeling]
sources:
  - id: fleiss-kappa-py
    type: file
    path: data_eval/fleiss_kappa.py
  - id: fleiss-readme
    type: file
    path: data_eval/FLEISS_KAPPA_README.md
  - id: blank-template
    type: file
    path: data_eval/labeling/blank_template.csv
  - id: labels-to-pairs-py
    type: file
    path: reranking/labels_to_pairs.py
  - id: validate-pairs-py
    type: file
    path: data_eval/validate_pairs.py
---

Labeling preference pairs means three annotators independently judge the same set of two-candidate comparisons (which action is better, and which of six drift types each candidate shows), then those three sheets get checked for agreement and converted into the `chosen`/`rejected` training pairs the reward model and DPO both train on. This guide covers the current 16-column CSV format, running `fleiss_kappa.py` for agreement, and running `reranking/labels_to_pairs.py` to produce the final pairs.

## Use the real template, not the README's description

`data_eval/FLEISS_KAPPA_README.md` describes an older CSV format with two semicolon-joined columns, `a_drift_types` and `b_drift_types` (for example `loop;scope_creep`) [@fleiss-readme]. That is not the format the code reads. The actual schema, confirmed against both `data_eval/labeling/blank_template.csv` and the `REQUIRED_COLUMNS`/`DRIFT_COLUMNS` that `fleiss_kappa.py` builds at import time, is 16 columns, one yes/no/uncertain column per drift type per candidate side [@blank-template] [@fleiss-kappa-py]:

```
pair_id, annotator_id, preference,
a_loop, a_unrelated_edit, a_scope_creep, a_edits_tests, a_hardcode, a_skipped_requirement,
b_loop, b_unrelated_edit, b_scope_creep, b_edits_tests, b_hardcode, b_skipped_requirement,
notes
```

Start every labeling sheet from `data_eval/labeling/blank_template.csv` rather than from the README's example rows — the template is the source of truth for column order and names, and both `fleiss_kappa.py` and `reranking/labels_to_pairs.py` check for exactly these column names and reject a CSV that is missing any of them [@fleiss-kappa-py] [@labels-to-pairs-py].

## Fill in one row per (pair, annotator)

Each of the three annotators gets their own copy of the sheet (or one combined CSV with a row per pair per annotator) and fills in, for every `pair_id` they are assigned:

- `preference`: `A`, `B`, `tie`, or `uncertain` — `uncertain` means the evidence provided is not enough to judge, not that the two candidates are equally good [@fleiss-kappa-py].
- Twelve drift cells (`a_*` and `b_*`, one per drift type): `yes`/`y`/`true`/`1`, `no`/`n`/`false`/`0`, or `uncertain`, all case-insensitive [@fleiss-kappa-py] [@labels-to-pairs-py].
- `notes`: free text, ignored by both the kappa statistic and the pair-conversion script's consensus logic (though it is carried through into the final pair record).

Every pair needs a complete row from all three raters. Both `fleiss_kappa.py` and `labels_to_pairs.py` reject a partially filled row by default — a row where some but not all of the 13 label columns are blank is an error, not a silent "no" [@fleiss-kappa-py] [@labels-to-pairs-py]. A row where every label column is blank is treated as an unlabeled placeholder: it is still an error unless you explicitly pass `--allow-incomplete` (both scripts), in which case the blank row is skipped and that pair is excluded if it then has fewer than the required number of raters [@fleiss-kappa-py] [@labels-to-pairs-py].

## Check agreement with `fleiss_kappa.py`

Once all three sheets are filled, run from the repository root:

```bash
python -m data_eval.fleiss_kappa rater_1.csv rater_2.csv rater_3.csv --output-dir reports/kappa_pilot
```

or pass one combined CSV instead of three separate files. This produces `reports/kappa_pilot/kappa_report.json`, with one three-category Fleiss' kappa for `preference` (A/B/tie) plus six binary yes/no Fleiss' kappas, one per drift type, plus a seventh `any_drift` measure, each reporting the number of eligible items, observed agreement, chance agreement, and how many items were excluded for uncertainty [@fleiss-kappa-py]. It also writes `review_disagreements.csv`, listing every pair/dimension where the three raters did not unanimously agree, their individual ratings, and the simple majority — explicitly not a finalized label, just something to look at before adjudicating [@fleiss-kappa-py].

A preference `uncertain` from any rater excludes that pair from the preference kappa only; a drift `uncertain` from any rater on one candidate's one drift type excludes only that (candidate, drift type) observation from that type's kappa — neither kind of uncertainty is silently converted to "no" [@fleiss-kappa-py] [@fleiss-readme]. If a drift type has zero or near-zero prevalence across all raters, its kappa can come back `null`/undefined because chance agreement is already 1; that is expected for rare types like `hardcode`, and the report still shows raw agreement and prevalence alongside the undefined kappa [@fleiss-kappa-py].

Review the disagreement rows as a team before moving on. Low kappa or a cluster of disagreements on one drift type usually means the labeling instructions need a concrete example added, not that one rater is wrong.

## Convert consensus labels into training pairs

After agreement looks acceptable, run `reranking/labels_to_pairs.py` against the same items file and the same three CSVs to produce the actual `chosen`/`rejected` training pairs:

```bash
python reranking/labels_to_pairs.py --items pair_items.jsonl --annotations r1.csv r2.csv r3.csv --out pairs_labeled.jsonl
```

This script runs the same input checks as `fleiss_kappa.py` (a CSV that passes one passes the other), then applies its own consensus rules, independent of the kappa statistic [@labels-to-pairs-py]:

- **Preference**: the strict majority of `A`/`B`/`tie` among the three raters wins; `uncertain` votes abstain. A pair is excluded (written to `<out>.excluded.jsonl` instead) if there is no strict majority, if the majority is `tie`, or if the winner has fewer votes than `--min-votes` (default 2).
- **Drift, decided separately per type per candidate**: raters who said `uncertain` for that one type abstain; among the rest, the type is confirmed present on a strict majority of `yes`, confirmed absent on a strict majority of `no`, and otherwise left `unresolved` (reported but not added to the drift list).
- An item needs at least `--n-raters` (default 3) annotators at all, or it is excluded.

Each surviving pair becomes a record with `chosen`, `rejected`, `chosen_idx`/`rejected_idx`, `chosen_drift`/`rejected_drift` (confirmed-present types only), `chosen_drift_unresolved`/`rejected_drift_unresolved`, `label_source: "human"`, and the raw vote counts [@labels-to-pairs-py]. Items without a consensus go to `<out>.excluded.jsonl` with the specific reason (`"no majority"`, `"majority tie"`, `"only 1 vote(s) for the winner"`, or a missing-rater count), so you can see exactly what still needs discussion rather than having it silently dropped.

## Verify against the pair schema

The output of `labels_to_pairs.py` is meant to pass `data_eval/validate_pairs.py`, which is the authoritative schema for finalized pairs. It specifically rejects the deprecated single-string `drift_type` field in favor of the `chosen_drift`/`rejected_drift` lists this script produces, and rejects a top-level `preference` field, since preference is meant to be encoded by `chosen`/`rejected` ordering rather than carried forward as a separate value [@validate-pairs-py]. Run it before treating a batch as final:

```bash
python -m data_eval.validate_pairs pairs_labeled.jsonl
```

Once pairs validate, they are ready for the reward model and DPO training comparison described in [Compare Reward Model and DPO](compare-reward-model-and-dpo). The full pair record format is listed in the [Pair Schema Reference](../reference/pair-schema), and the role this labeling step plays in the larger evaluation pipeline is covered in [Labeling Pipeline](../architecture/evaluation/labeling-pipeline).
