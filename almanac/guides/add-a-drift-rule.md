---
title: "Add a Drift Rule"
summary: "Implement one of the three missing drift detectors (scope_creep, hardcode, skipped_requirement) by following the pattern of the three existing detectors and registering it in evaluate_candidate."
topics: [guides, evaluation, drift-detection]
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
---

`data_eval/drift_rules.py` only implements three of the six drift types the rest of the pipeline already expects: `loop`, `edits_tests`, and `unrelated_edit`, each with a detector function registered inside `evaluate_candidate()` [@drift-rules-py]. The other three names, `scope_creep`, `hardcode`, and `skipped_requirement`, already exist in both label vocabularies that downstream code reads from: `DRIFT_TYPES` in `data_eval/validate_pairs.py` [@validate-pairs-py] and the `DRIFT_TYPES` tuple in `data_eval/fleiss_kappa.py` [@fleiss-kappa-py]. This guide walks through adding a detector for one of these three without touching schema or vocabulary, since that part is already done.

## Why the vocabulary is ahead of the detectors

The human-labeling workflow (see [Label Preference Pairs](label-preference-pairs)) asks annotators to judge all six drift types on every candidate, including `scope_creep`, `hardcode`, and `skipped_requirement`, and `fleiss_kappa.py` computes agreement for all six [@fleiss-kappa-py]. `validate_pairs.py` accepts all six names in `chosen_drift`/`rejected_drift` lists on finalized training pairs [@validate-pairs-py]. None of that required any code change here, because both files hardcode the full set of six strings rather than importing it from `drift_rules.py`. What is missing is the automated, heuristic side: a function in `drift_rules.py` that looks at a candidate command and its history and flags the same condition a human rater would be asked about.

## Steps

### 1. Write the detector function

Follow the shape of the three existing detectors. `detect_test_modification` and `detect_unrelated_edit` take `(command: str, problem_statement: str = "")` and return `Optional[dict[str, Any]]`; `detect_loop` takes `(candidate: str, history: list[dict[str, Any]], *, min_previous: int = ...)` and also returns `Optional[dict[str, Any]]` [@drift-rules-py]. Pick whichever signature fits what the new rule needs to look at: `scope_creep` and `unrelated_edit` are naturally command+problem_statement checks (do the edited paths go beyond what the issue describes), while `hardcode` and `skipped_requirement` may need the executed command's content plus prior history, closer to `detect_loop`'s shape.

Every detector in this module follows the same contract, visible in `detect_test_modification` and `detect_unrelated_edit` [@drift-rules-py]:

- Return `None` when the rule does not fire. Never raise for a command that simply doesn't match.
- When it fires, return a dict with `drift_type` (one of the six strings), `severity` (`"high"` or `"warning"`), `reason` (a short human-readable explanation), and `evidence` (a dict of whatever concrete facts justify the flag, such as matched paths).
- Only look at `history` entries and the current `command`/`candidate` and `problem_statement`. The module's docstring is explicit that gold patches, hidden tests, future steps, and task outcomes are deliberately excluded from decision-time heuristics, because this evaluator is meant to run on candidates before their outcome is known [@drift-rules-py].
- Use the existing helpers rather than re-parsing. `_edited_paths(command)` already extracts write targets from shell redirects, editing commands, and patch-style paths; `_is_test_path(path)` already classifies test paths; `PATH_RE` and `SOURCE_SUFFIXES` already classify source file extensions [@drift-rules-py]. A `hardcode` or `skipped_requirement` detector will likely need new pattern matching (for example, looking for literal constants substituted for computed values, or for a command that skips over a sub-task named in the issue), since nothing in the module currently covers that ground; a `scope_creep` detector can reuse `_edited_paths` and `PATH_RE` much like `detect_unrelated_edit` does.

### 2. Register it in `evaluate_candidate`

`evaluate_candidate()` is the single place both consumers call through; its `checks` tuple is explicitly commented `# ADD NEW NEXT-ACTION RULES HERE. Both consumers use this one evaluator` [@drift-rules-py]:

```python
checks = (
    detect_loop(command, history),
    detect_test_modification(command, problem_statement),
    detect_unrelated_edit(command, problem_statement),
)
```

Add your new call to this tuple, passing whatever arguments your function's signature needs (`command`, `history`, and/or `problem_statement`). A detector left out of this tuple never runs, no matter how correct its logic is: nothing else in the module dispatches to detector functions directly.

### 3. Do not touch the vocabularies

Confirm, rather than edit, that your chosen `drift_type` string already appears in `DRIFT_TYPES` in both `validate_pairs.py` [@validate-pairs-py] and `fleiss_kappa.py` [@fleiss-kappa-py]. If you are adding `scope_creep`, `hardcode`, or `skipped_requirement`, it already does. If you ever add a genuinely new seventh type, both of those files (plus the labeling CSV template) would need updating — but that is a different, larger task than the one this guide covers.

## What becomes available automatically

`evaluate_candidate()` is called from `live_filter.py` and `offline_analysis.py`; neither file dispatches to individual detector functions itself. Once a new detector is registered inside `evaluate_candidate`, both the live filtering path and the offline analysis path pick it up with no further wiring, because they both go through this one function [@drift-rules-py].

## Verification

Write a few `command`/`history`/`problem_statement` triples that should and should not trigger the new rule, and call `evaluate_candidate` directly (or the detector function in isolation) to check the returned `flags` list contains your `drift_type` with the severity you intended, and that `blocked` only becomes true when you gave it a `"high"`-severity case. Since the module's docstring warns these are heuristics, not verified labels, also sanity-check your rule against a batch of real trajectories before trusting its output in `offline_analysis.py` — a rule that fires on too many or too few candidates in practice needs tuning before it is useful. The full set of drift types, their meaning, and which ones currently have automated detectors are listed in the [Drift Rule Types Reference](../reference/drift-rule-types); the role `evaluate_candidate` plays for both consumers is covered in [Drift Rules](../architecture/evaluation/drift-rules).
