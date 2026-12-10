# Online results with the v1+v2 reward model (13 of 15 tasks, preliminary)

Same 13 held-out tasks for every setup, 1 seed. The last 2 tasks (positions 2 and 15) were still running.
Drift flags come from data_eval/offline_analysis.py (automatic checks, not human labels);
exact-repeat loop rates come from per_step_loops.py.

| Setup | Solved | Flagged commands | Loop flags | Test-file edits | Mean steps |
|---|---|---|---|---|---|
| Reward model v1+v2 | 2 | 12.7% | 3 | 27 | 21.2 |
| Reward model v1 | 2 | 14.4% | 0 | 40 | 21.4 |
| DPO v1 | 0 | 18.0% | 6 | 38 | 20.1 |
| Plain agent | 0 | 20.0% | 5 | 34 | 21.9 |
| Random pick of 8 | 1 | 23.4% | 0 | 59 | 19.6 |

Per reranked step (exact repeat of a failed command):

| | Chosen command repeats a failure | Scores the non-repeat higher (chance 50%) |
|---|---|---|
| Reward model v1+v2 | 9.5% (95% CI 2.6–17.3%) | 37% (95% CI 20–66%) |
| Reward model v1 | 10.8% (95% CI 5.3–16.4%) | 38% (95% CI 29–51%) |
| Random pick of 8 | 7.1% (95% CI 3.5–10.4%) | – |

Notes: one v1+v2 run stopped at the context limit (no v1 run did). With 13 tasks and 1 seed,
differences of 1–2 solved tasks are noise.
