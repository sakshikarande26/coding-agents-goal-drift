# Source of annotated_pilot40.jsonl

Khoa's `pairs_labeled_draft.jsonl` (sent 2026-12-03), the output of `reranking/labels_to_pairs.py` on the pilot30
pair items and the three human sheets. This is the same file the DPO run uses.

Checked before adding:
- 40 pairs, 27 tasks; the same pair_ids as the majority vote of the three sheets in `../annotations/`
- chosen side and vote counts match the sheets for every pair; 34 unanimous (3-0), 6 majority (2-1)
- label_source human and n_raters 3 on all pairs (no LLM labels)
- `python -m data_eval.validate_pairs`: 40 valid, 0 invalid, 0 warnings

`run.py prepare` was not run because the pilot30 pair_items.jsonl is not in the repo.
