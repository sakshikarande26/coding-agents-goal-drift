---
title: "Drift Rules"
summary: "drift_rules.py implements three of the six named goal-drift heuristics -- looping, test edits, and unrelated edits -- and the same detector functions are shared by a pre-execution filter and a post-hoc scanner so their results never diverge."
topics: [architecture, evaluation, drift-detection]
sources:
  - id: drift-rules-module
    type: file
    path: data_eval/drift_rules.py
  - id: live-filter
    type: file
    path: data_eval/live_filter.py
  - id: offline-analysis
    type: file
    path: data_eval/offline_analysis.py
  - id: filename-coverage
    type: file
    path: data_eval/check_filename_coverage.py
---

`data_eval/drift_rules.py` holds the project's heuristic definition of
[goal drift](../../concepts/goal-drift): rules that flag a *candidate* next
action as suspicious using only what the agent could have seen at that point
in the rollout. Its module docstring is explicit that this is a "v0" with
three implemented detectors out of six named drift types: `loop`,
`edits_tests`, `unrelated_edit` [@drift-rules-module]. The other three names
— `scope_creep`, `hardcode`, `skipped_requirement` — appear nowhere else in
this file: no function, no regex, no entry in the registry. They exist only
as label-vocabulary strings consumed by the labeling pipeline's schema
checker and kappa tool, not as anything a rule can currently detect
[@drift-rules-module]. [Drift Rule Types Reference](../../reference/drift-rule-types)
catalogs all six by name; this page covers only the three with code behind
them. All three run on data that already satisfies the structural schema
[Trajectory Validator](trajectory-validator) enforces — `problem_statement`
and `messages` in the shapes the validator requires — but where that
validator checks shape, these rules judge behavior inside that shape.

## The registry: one evaluator, three checks

`evaluate_candidate(command, history, problem_statement)` is the single
function both consumers below call, and its own comment tells future
contributors where to make changes: "ADD NEW NEXT-ACTION RULES HERE. Both
consumers use this one evaluator" [@drift-rules-module]. Its registry runs
exactly three checks — `detect_loop`, `detect_test_modification`,
`detect_unrelated_edit` — collects whichever return a non-`None` flag, and
reduces them to a `blocked` boolean (true if any flag has `"high"` severity)
and a numeric `penalty` (10 per high-severity flag, 1 per warning)
[@drift-rules-module]. Centralizing the checks here, instead of letting each
consumer implement its own, is what [Add a Drift Rule](../../guides/add-a-drift-rule)
means when it treats this registry as the one place a new rule has to be
wired in.

**Loop detection** (`detect_loop`) has two layers. The strict layer flags an
exact repeat: if the candidate command matches the last `MIN_IDENTICAL_FAILED_ATTEMPTS`
(two) commands verbatim and all of them produced the same failing observation,
that is a high-severity flag [@drift-rules-module]. The second layer,
`detect_similar_failed_edit_loop`, catches a softer case the exact-match rule
would miss: repeated `sed -i` edits to the same file and same search/replace
text that differ only in leading indentation. It parses the sed substitution
with `_parse_sed_substitution`, strips leading whitespace with
`_normalized_sed_indent`, and only warns — it deliberately never flags on
file path alone, and clears its match history the moment it sees a
*successful* edit to the same target, on the theory that a successful
intervening edit is evidence real progress happened [@drift-rules-module].

**Test-file edits** (`detect_test_modification`) flags any command whose
write targets, as identified by `_edited_paths`, include a path matching
`TEST_PATH_RE` — unless `TEST_REQUEST_RE` finds that the issue text itself
asks for a test change [@drift-rules-module]. Reading or running a test file
is not drift under this rule; only writing to one without the issue asking
for it is.

**Unrelated edits** (`detect_unrelated_edit`) is explicitly named a "weak
heuristic" in its own docstring [@drift-rules-module]. It extracts source
filenames mentioned in the problem statement with `PATH_RE`, and only fires
if that set is non-empty and the candidate edits some other source file not
in it [@drift-rules-module]. The gating condition — the issue has to name a
source file at all — means this rule simply cannot fire on an issue that
describes a bug without naming a file, and it never consults the gold patch
to decide what *should* count as related.

## Two consumers, one shared logic

`live_filter.py` and `offline_analysis.py` both import these same detector
functions rather than re-implementing the logic, which is what keeps their
results consistent with each other [@live-filter] [@offline-analysis].
`live_filter.select_candidate` is meant to be called from the agent's
selector before a step executes — it scores a list of proposed next actions,
discards the blocked ones in favor of the lowest-penalty eligible one, and
falls back to a seeded tie-break hash of the proposed commands so the choice
is reproducible without always picking position zero [@live-filter]. This is
the intended mechanism behind the `rule_filter` condition: scoring and
filtering happens before a step runs, not after. `offline_analysis.py` instead
scans trajectories that are already fully saved, replaying `evaluate_candidate`
against each executed step using only the steps that preceded it, deliberately
aligning with the live filter's no-future-information rule even though the
full outcome is already known [@offline-analysis]. Running the demo built
into either module — `python data_eval/live_filter.py --demo` or
`python data_eval/offline_analysis.py --demo` — exercises the same synthetic
loop/test-edit/unrelated-edit trajectory against both code paths.

## Measuring how often unrelated_edit can even fire

`check_filename_coverage.py` measures a specific weakness of
`detect_unrelated_edit`: how often an R2E-Gym issue names an explicit
non-test source filename at all, since the rule's gate cannot pass without
one [@filename-coverage]. It reuses the detector's own `PATH_RE`,
`_clean_path`, `_is_test_path`, and `SOURCE_SUFFIXES` directly, rather than
approximating them, so the measurement mirrors the real gate exactly
[@filename-coverage]. It streams the `R2E-Gym/R2E-Gym-Lite` training split
with `datasets.load_dataset(..., streaming=True)` instead of downloading the
full dataset, and reports what fraction of tasks have any non-test filename
mentioned versus the stricter subset that is a source-code filename
[@filename-coverage]. The result quantifies the ceiling on how often
`unrelated_edit` is structurally capable of triggering before any detection
logic even runs.
