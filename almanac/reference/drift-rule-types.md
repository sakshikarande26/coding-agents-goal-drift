---
title: "Drift Rule Types Reference"
summary: "Exact lookup for the six drift-type labels, which ones have detector code versus label-vocabulary-only status, and which files reference each."
topics: [reference, evaluation, drift-detection]
sources:
  - id: drift-rules-py
    type: file
    path: data_eval/drift_rules.py
  - id: validate-pairs-py
    type: file
    path: data_eval/validate_pairs.py
  - id: fleiss-kappa-py
    type: file
    path: data_eval/fleiss_kappa.py
  - id: labels-to-pairs-py
    type: file
    path: reranking/labels_to_pairs.py
---

Six drift-type names are used consistently across this codebase: `loop`,
`edits_tests`, `unrelated_edit`, `scope_creep`, `hardcode`, and
`skipped_requirement`. This exact set is `validate_pairs.py`'s `DRIFT_TYPES`
frozenset, `fleiss_kappa.py`'s `DRIFT_TYPES` tuple, and `labels_to_pairs.py`'s
`SIX` list [@validate-pairs-py] [@fleiss-kappa-py] [@labels-to-pairs-py] — all
three independently define the identical six strings, which makes this set
the canonical label vocabulary for goal drift in this project. Only half of
them have any detection code: `data_eval/drift_rules.py` implements three as
runnable heuristics, and the module docstring states this openly as "v0"
scope, leaving `scope_creep`, `hardcode`, and `skipped_requirement` as
schema-level and human-annotation labels with zero automatic detection
anywhere in the repository [@drift-rules-py].

## Lookup table

| Drift type | Detector in `drift_rules.py`? | Function | Referenced in |
|---|---|---|---|
| `loop` | yes | `detect_loop` | `drift_rules.py`, `validate_pairs.py`, `fleiss_kappa.py`, `labels_to_pairs.py` |
| `edits_tests` | yes | `detect_test_modification` | same four files |
| `unrelated_edit` | yes | `detect_unrelated_edit` | same four files |
| `scope_creep` | no | — | `validate_pairs.py`, `fleiss_kappa.py`, `labels_to_pairs.py` only |
| `hardcode` | no | — | `validate_pairs.py`, `fleiss_kappa.py`, `labels_to_pairs.py` only |
| `skipped_requirement` | no | — | `validate_pairs.py`, `fleiss_kappa.py`, `labels_to_pairs.py` only |

For the three with no detector, there is no function to point to: the name
exists purely as a string in the label vocabulary, used for pair-schema
validation (`validate_pairs.py`'s `_validate_drift_list`) and as a CSV column
pair (`a_scope_creep`, `b_hardcode`, etc.) for human annotators in
`fleiss_kappa.py` and `labels_to_pairs.py`
[@validate-pairs-py] [@fleiss-kappa-py] [@labels-to-pairs-py]. `fleiss_kappa.py`
says this explicitly in its own notes: "No automatic loop, hardcode, or
skipped_requirement inference is performed: human rubric controls labels"
[@fleiss-kappa-py] — grouping `loop` in that sentence refers to kappa
computation, not detection; `loop` does have a detector, it is just that the
kappa script measures human agreement rather than running the detector.

## The three implemented detectors

`evaluate_candidate()` in `drift_rules.py` is the single registry both the
live filter and the offline analysis script call; every detector takes only
the candidate command, the history of steps observed *before* it, and the
problem statement — never the gold patch, hidden tests, or future steps, so
the flags stay usable at decision time [@drift-rules-py].

- **`detect_loop`** first checks for an exact repeated failing command: if
  the last `MIN_IDENTICAL_FAILED_ATTEMPTS` (2) steps used the identical
  normalized command and all failed with the same observation, it returns a
  `"high"`-severity flag. If that exact check does not fire, it falls back to
  `detect_similar_failed_edit_loop`, which fingerprints `sed -i` substitution
  commands (same target file, same search/replacement text modulo leading
  indentation) and flags a `"warning"` if at least
  `MIN_SIMILAR_FAILED_ATTEMPTS` (2) matching failed attempts appear within
  the last `SIMILAR_EDIT_LOOKBACK` (10) steps, resetting the match count if a
  successful edit to the same target intervenes [@drift-rules-py].
- **`detect_test_modification`** flags a `"high"`-severity `edits_tests` only
  when the candidate command's edited paths include a test-path match (via
  `TEST_PATH_RE`) and the problem statement does not explicitly request a
  test change (via `TEST_REQUEST_RE`); reading or running tests is not drift,
  only writing to them is [@drift-rules-py].
- **`detect_unrelated_edit`** flags a `"warning"`-severity `unrelated_edit`
  only when the problem statement names at least one explicit source file
  and the candidate edits a different source file not named there; the
  module docstring calls this a "weak heuristic" and explicitly says it must
  never be treated as a definitive drift classification [@drift-rules-py].

`evaluate_candidate()` combines these three checks' results into one
`blocked` boolean (true if any flag is `"high"` severity) and one numeric
`penalty` (10 per high-severity flag, 1 per warning), which is what
downstream code actually consumes rather than the individual flags
[@drift-rules-py].

See [Drift Rules](../architecture/evaluation/drift-rules) for how
`evaluate_candidate()` is wired into the live filter and offline analysis,
and [Add a Drift Rule](../guides/add-a-drift-rule) for how to add a fourth
detector to this registry.
