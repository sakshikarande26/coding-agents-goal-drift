---
title: "Compare Reward Model and DPO"
summary: "Reproduce the head-to-head comparison between the LoRA reward model trained on COOK and DPO trained on Unity on the same five task folds, then summarize both into dpo_vs_rm.md."
topics: [guides, training, reward-model, dpo]
sources:
  - id: cook-rm-sbatch
    type: file
    path: reward_model/cook_rm.sbatch
  - id: unity-dpo-cv-sbatch
    type: file
    path: reward_model/unity_dpo_cv.sbatch
  - id: run-py
    type: file
    path: reward_model/run.py
  - id: dpo-cv-py
    type: file
    path: reward_model/dpo_cv.py
  - id: outputs-md
    type: file
    path: reward_model/OUTPUTS.md
  - id: requirements-txt
    type: file
    path: reward_model/requirements.txt
---

Comparing the reward model and DPO means training both on the same 40 human-labeled pairs, scoring both on identical held-out task folds, and producing one table that says which one actually predicts the human preference better. The two methods train on different clusters (the reward model on COOK, DPO on Unity, because DPO on Qwen3-8B needs an A100) and the comparison only works if both read `task_folds.json`, the fold assignment the reward model's cross-validation run produces first. This guide reproduces that pipeline end to end and explains what the resulting numbers mean.

## Precondition: the COOK environment needs exact package pins

The reward model's COOK GPUs are 1080 Ti and TITAN X cards (compute capability sm_50/sm_60), which rules out whatever the latest PyPI releases of `torch` and `transformers` happen to support. `reward_model/requirements.txt` pins `torch==2.13.0` (the cu126 build, which still ships sm_50/sm_60 kernels) and `transformers==4.57.6` specifically because transformers 5.x loads a prebuilt rotary-embedding kernel that needs sm_70 or newer [@requirements-txt]. Build the COOK virtualenv from this exact file, not from "install the latest reward-model dependencies":

```bash
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r reward_model/requirements.txt
```

## Step 1: train and evaluate the reward model on COOK

Submit `reward_model/cook_rm.sbatch` from the logs folder. It requests one `gtx`-partition GPU for just under two hours and, by default, runs three steps in order [@cook-rm-sbatch]:

```bash
cd ~/goal-drift-work/logs
sbatch --exclude=cook033,cook034,cook037 ~/coding-agents-goal-drift/reward_model/cook_rm.sbatch
```

1. `python -m reward_model.run smoke` — trains on 4 pairs for 1 epoch, just to confirm the GPU is usable and the code path runs, before committing to the full job [@run-py].
2. `python -m reward_model.run cv` — 5-fold cross-validation over the 40 pairs, folds grouped by task so no task appears in both train and test, with 3 LoRA seeds per fold for the trained scorer [@run-py]. This step is the one that writes `task_folds.json`, the fold assignment DPO must reuse.
3. `python -m reward_model.run final --out $OUT/final` — trains one final LoRA reward model on all 40 pairs (no held-out split), for later use in the `rm_rerank` online condition [@run-py].

You can run a subset of steps by passing them as extra arguments, e.g. `sbatch cook_rm.sbatch smoke cv` to skip `final` [@cook-rm-sbatch]. `cv` and `final` both append their configuration to `reward_model/results/configs_tried.jsonl` via `record_config`, so every attempt is logged even if you rerun with different settings [@run-py]. `cv` writes `reward_model/results/cv_results.json` (all per-fold margins, costs, and metrics), `reward_model/results/task_folds.json` (the fold assignment DPO needs), and a human-readable `results.md` printed at the end of the job [@run-py]. `final` writes the adapter and `rm_config.json` to `$OUT/final` and copies the config to `reward_model/results/final_config.json` [@run-py].

Exclude nodes with known-broken GPUs before submitting — `cuInit error 3` on `cook033`, `cook034`, `cook037` was observed as of this writing [@cook-rm-sbatch].

## Step 2: train DPO on Unity, on the same folds

`reward_model/dpo_cv.py` wraps `reranking/train_dpo.py` without changing it: same prompt rendering (`build_example`), same DPO and LoRA hyperparameters, same base model (Qwen3-8B) [@dpo-cv-py]. The only thing that differs from a normal DPO training run is the split — instead of a random 10% held out, fold `k` of `reward_model/results/task_folds.json` is held out, so DPO sees exactly the same held-out tasks the reward model's cross-validation used for that fold [@dpo-cv-py].

Submit the Slurm array, one A100 per fold, after copying `task_folds.json` from the COOK output:

```bash
cd <logs folder>
VENV=<env with torch, trl, peft, datasets> sbatch --array=0-4 <repo>/reward_model/unity_dpo_cv.sbatch
```

The sbatch script requests the `gpu` partition with `--constraint=a100`, a 1.5-hour time limit, and runs `python -m reward_model.dpo_cv train --fold "$FOLD" --out "$OUT"` for the array index `$SLURM_ARRAY_TASK_ID` [@unity-dpo-cv-sbatch]. Each fold trains on the other 31-33 pairs and scores the 7-9 held-out pairs for that fold, taking about 25 minutes on an A100 [@unity-dpo-cv-sbatch]. For each held-out pair, `dpo_cv.py` computes the DPO implicit reward `r = beta * (log p_policy(completion | prompt) - log p_ref(completion | prompt))` for both the chosen and rejected completion, using the trained LoRA adapter as the policy and the same model with the adapter disabled as the reference, and saves the margin `r_chosen - r_rejected` to `per_pair.jsonl` inside `fold_<k>/` [@dpo-cv-py].

## Step 3: summarize both into one table

Unlike the training steps, the summary is not part of either sbatch script — run it by hand once all 5 array tasks have finished:

```bash
python -m reward_model.dpo_cv summarize --runs $OUT
```

This reads the 5 `per_pair.jsonl` files, combines them into one DPO accuracy figure, reads the reward model's `cv_results.json` for comparison, computes a paired bootstrap difference (reward model accuracy minus DPO accuracy, bootstrapped over tasks so the resampling respects which pairs share a task), and writes `reward_model/results/dpo_vs_rm.md` and `reward_model/results/dpo_cv_results.json` [@dpo-cv-py].

## What you should see

The last run of this comparison found the LoRA reward model at 60.8% held-out pairwise accuracy versus DPO at 45.0% (18 of 40 pairs), a +15.8 point gap whose 95% bootstrap confidence interval (-1.6 to +31.7) still crosses zero — a real-looking difference that 40 pairs is not enough to call statistically conclusive [@outputs-md]. If you reproduce this and get a similar gap with a CI that still straddles zero, that matches expectations; it does not mean the comparison failed.

Expect TRL's own `trainer.evaluate()` to report a different DPO accuracy than the per-pair scoring in `dpo_cv.py` does — 14/40 in the run recorded in `OUTPUTS.md`, versus 18/40 from the per-pair implicit-reward calculation [@outputs-md] [@dpo-cv-py]. `dpo_cv.py`'s own summary note explains this: most DPO margins end up within ±0.1 of zero, so bf16 numerical noise flips a handful of close pairs between TRL's internal accumulation and this script's separately recomputed per-pair margins [@dpo-cv-py]. Do not treat this discrepancy as a bug to chase down; it is an expected consequence of training and scoring in bf16 on near-zero margins, and it is why `dpo_cv.py` reports both numbers side by side rather than only one.

## Verification

After `summarize` finishes, `reward_model/results/dpo_vs_rm.md` should contain a four-row table (untrained RM, frozen-embedding logistic regression, the trained LoRA reward model, and DPO) with accuracy and 95% CI columns, plus the paired-difference line and the TRL-vs-per-pair accuracy note described above. Compare the fold counts in the printed summary against `task_folds.json`'s `k` value; a `summarize` run that reports "note: N pairs have no DPO result" means one or more folds are missing `per_pair.jsonl`, which usually means an array task did not finish within its 1.5-hour limit and needs resubmitting for that fold only. For the training mechanics behind each method, see [Reward Model](../architecture/training/reward-model) and [DPO Training](../architecture/training/dpo-training); for where every output file in this pipeline lives, see the [Results Directory Layout Reference](../reference/results-directory-layout).
