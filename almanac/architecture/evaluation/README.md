---
title: "Evaluation"
summary: "The data/evaluation subsystem (data_eval/, Track 2) owns the trajectory schema contract, the heuristic drift-rule library, the shared-prefix branching helper, and the human-labeling pipeline that turns rollouts into validated preference pairs."
topics: [architecture, evaluation]
sources:
  - id: context
    type: file
    path: CONTEXT.md
---

# Evaluation

The evaluation package, `data_eval/`, is Track 2 of the project and the one
piece of the codebase both other tracks depend on without depending back.
Track 1's rollout harness imports its trajectory validator as the schema
contract a saved rollout must satisfy; Track 3's reranking code imports its
branching helper to rebuild the exact prefix a candidate action was sampled
from. The package's own job, in CONTEXT.md's framing, is to turn raw
trajectories into labeled, schema-checked preference pairs: validate the data
coming out of the harness, flag heuristic signs of goal drift, and run the
human-labeling workflow that produces the `chosen`/`rejected` pairs Track 3
trains on [@context].

Four pages cover that job. [Trajectory Validator](trajectory-validator)
explains `validate_trajectories.py`, the schema every saved rollout is
checked against and the one other packages import rather than re-implement.
[Drift Rules](drift-rules) explains the three heuristic detectors that exist
today — out of six named drift types — and how a pre-execution filter and a
post-hoc scanner both call the same detector functions so their results never
diverge. [Branching](branching) explains `branching.py`'s exact definition of
a completed step, the unit both the validator and the pair-generation code
use to agree on where a branch starts. [Labeling Pipeline](labeling-pipeline)
traces the full human-labeling workflow end to end, from candidate generation
through Fleiss' kappa agreement checking to the final validated pair schema.
