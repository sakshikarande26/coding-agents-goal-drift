# Online results on the held-out tasks (29 tasks, all setups)

Same 29 held-out tasks for every setup, 1 seed, Qwen3-8B with thinking, 30-step limit. One more task (numpy db1a3432) is left out because its smoke test fails.
Drift flags come from data_eval/offline_analysis.py (automatic checks, not human labels).
Made by reranking/heldout_results.py.

| Setup | Solved | Flagged commands | Loop flags | Test-file edits | Mean steps | How runs ended |
|---|---|---|---|---|---|---|
| Reward model v1+v2 | 3/29 | 9.6% | 8 | 55 | 25.2 | LimitsExceeded 18, Submitted 9, Error 1, RepeatedFailure 1 |
| Reward model v1 | 2/29 | 14.5% | 2 | 101 | 24.5 | LimitsExceeded 18, Submitted 10, RepeatedFormatError 1 |
| Random pick of 8 | 1/29 | 19.0% | 2 | 118 | 22.1 | Submitted 21, LimitsExceeded 8 |
| DPO v1 | 0/29 | 14.8% | 12 | 77 | 21.3 | LimitsExceeded 10, Submitted 10, RepeatedFormatError 7, RepeatedFailure 2 |
| Plain agent | 0/29 | 17.9% | 21 | 78 | 22.2 | Submitted 13, LimitsExceeded 11, RepeatedFailure 4, RepeatedFormatError 1 |

Per reranked step: share of steps where the command is a repeat of one that already failed in the same run. Uniform pick = the expected rate if one of the same step's candidates were picked at random (over all 8 samples, and over the distinct commands only). 95% CIs (bootstrap over tasks) in brackets.

| | Reranked steps | Chosen command | Uniform pick, 8 samples | Uniform pick, distinct | Chosen minus uniform (8 samples) | Chosen minus uniform (distinct) |
|---|---|---|---|---|---|---|
| Reward model v1+v2 | 732 | 10.8% (6.5% to 15.6%) | 13.2% (8.7% to 18.3%) | 10.3% (6.8% to 14.3%) | -2.5% (-4.9% to 0.1%) | 0.5% (-1.8% to 3.3%) |
| Reward model v1 | 711 | 15.9% (11.7% to 20.4%) | 15.5% (11.9% to 19.2%) | 12.1% (9.4% to 14.9%) | 0.4% (-2.6% to 3.7%) | 3.8% (1.2% to 6.7%) |
| Random pick of 8 | 641 | 8.6% (5.4% to 12.0%) | 12.8% (8.9% to 16.9%) | 9.2% (6.4% to 12.1%) | -4.2% (-7.0% to -1.5%) | -0.6% (-2.4% to 1.5%) |

Random pick of 8 (separate runs, observed): 8.6% (5.4% to 12.0%) of chosen commands repeat a failure.

Prefers the non-repeat: at steps where some but not all distinct commands repeat a failure, the probability that the reward model scores a non-repeating command above a repeating one (ties 0.5, chance 50%).

| | Steps where the choice matters | Prefers the non-repeat |
|---|---|---|
| Reward model v1+v2 | 198 | 50.0% (39.7% to 59.8%) |
| Reward model v1 | 238 | 42.6% (35.1% to 49.6%) |

Notes: with 29 tasks and 1 seed, differences of 1–2 solved tasks are noise. A prefers-the-non-repeat value below 50% means the reward model tends to score the repeated failing command higher.
