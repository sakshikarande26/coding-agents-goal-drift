"""DPO on the same task folds as the reward model, so both methods are compared on identical held-out tasks.

Wraps Khoa's reranking/train_dpo.py WITHOUT changing it: same prompt rendering (build_example), same DPO and
LoRA settings (defaults copied from train_dpo.py). Only the split differs: fold k of results/task_folds.json is
held out instead of train_dpo's random 10%. For each held-out pair it saves the DPO implicit rewards
  r = beta * (log p_policy(completion | prompt) - log p_ref(completion | prompt))
so the margin r_chosen - r_rejected is scored with the same metrics as the reward model.

  python -m reward_model.dpo_cv train --fold 0 --out ~/dpo_cv            # one fold (A100: ~25 min)
  python -m reward_model.dpo_cv summarize --runs ~/dpo_cv                 # all folds -> one table with the RM
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reranking"))   # train_dpo.py does `from rerank import BASH_TOOL`

from .data import agreement, bootstrap_ci, load_jsonl, metrics   # noqa: E402

PAIRS = HERE / "data" / "annotated_pilot40.jsonl"
FOLDS = HERE / "results" / "task_folds.json"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def completion_logp(model, tok, prompt, completion):
    """Sum of log-probs of the completion tokens (+ EOS, which TRL appends), given the prompt.
    Prompt and completion are tokenized separately, as TRL does. Only the completion's logits are kept."""
    import torch
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    c_ids = tok(completion, add_special_tokens=False).input_ids
    if tok.eos_token_id is not None:
        c_ids = c_ids + [tok.eos_token_id]
    ids = torch.tensor([p_ids + c_ids], device=model.device)
    logits = model(input_ids=ids, logits_to_keep=len(c_ids) + 1).logits[0, :-1].float()
    logp = torch.log_softmax(logits, dim=-1)
    target = torch.tensor(c_ids, device=logp.device)
    return float(logp.gather(1, target[:, None]).sum())


def cmd_train(args):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer
    from train_dpo import build_example, filter_kwargs

    pairs = [p for p in load_jsonl(args.pairs) if p.get("split", "train") == "train"]
    folds = json.loads(Path(args.folds).read_text())["task_fold"]
    tok = AutoTokenizer.from_pretrained(args.model)

    train_rows, eval_rows, eval_ids, dropped = [], [], [], {}
    for p in pairs:
        ex, why = build_example(tok, p, keep_history_reasoning=args.keep_history_reasoning)
        if ex is None:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        n = max(len(tok(ex["prompt"] + ex[k], add_special_tokens=False).input_ids) for k in ("chosen", "rejected"))
        if n > args.max_total_tokens:
            dropped["too long"] = dropped.get("too long", 0) + 1
            continue
        if folds[p["task_id"]] == args.fold:
            eval_rows.append(ex)
            eval_ids.append(p["pair_id"])
        else:
            train_rows.append(ex)
    log(f"fold {args.fold}: train {len(train_rows)}, eval {len(eval_rows)}; dropped {dropped}")
    if not train_rows or not eval_rows:
        sys.exit(f"ERROR: fold {args.fold} has {len(train_rows)} train / {len(eval_rows)} eval pairs after "
                 f"dropping (max_total_tokens={args.max_total_tokens})")

    out = Path(args.out).expanduser() / f"fold_{args.fold}"
    out.mkdir(parents=True, exist_ok=True)
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, attn_implementation="sdpa")
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, target_modules="all-linear",
                      task_type="CAUSAL_LM")
    # Same DPOConfig as train_dpo.py, except eval runs once at the end (scored per pair below).
    cfg = DPOConfig(**filter_kwargs(DPOConfig, dict(
        output_dir=str(out), per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, num_train_epochs=args.epochs,
        max_steps=args.max_steps, beta=args.beta, bf16=not args.fp32, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, lr_scheduler_type="cosine", warmup_ratio=0.1,
        logging_steps=1, eval_strategy="no", save_strategy="no", report_to="none",
        max_length=args.max_total_tokens + 512, max_prompt_length=args.max_total_tokens, seed=args.seed,
        **({"use_logits_to_keep": True} if args.low_memory else {}))))
    kw = dict(model=model, args=cfg, train_dataset=Dataset.from_list(train_rows),
              eval_dataset=Dataset.from_list(eval_rows), peft_config=lora)
    try:
        trainer = DPOTrainer(processing_class=tok, **kw)
    except TypeError:
        trainer = DPOTrainer(tokenizer=tok, **kw)
    t0 = time.time()
    trainer.train()
    train_s = time.time() - t0
    trl_eval = trainer.evaluate()   # TRL's own averages, as a cross-check of the per-pair numbers

    policy = trainer.model.eval()
    rows = []
    with torch.no_grad():
        for pid, ex in zip(eval_ids, eval_rows):
            lp = {k: completion_logp(policy, tok, ex["prompt"], ex[k]) for k in ("chosen", "rejected")}
            with policy.disable_adapter():          # reference = base model without LoRA
                ref = {k: completion_logp(policy, tok, ex["prompt"], ex[k]) for k in ("chosen", "rejected")}
            r_c, r_r = (args.beta * (lp[k] - ref[k]) for k in ("chosen", "rejected"))
            rows.append({"pair_id": pid, "reward_chosen": r_c, "reward_rejected": r_r, "margin": r_c - r_r,
                         "logp_chosen": lp["chosen"], "logp_rejected": lp["rejected"],
                         "ref_logp_chosen": ref["chosen"], "ref_logp_rejected": ref["rejected"]})
    with open(out / "per_pair.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    acc = sum(r["margin"] > 0 for r in rows) / max(1, len(rows))
    losses = [e["loss"] for e in trainer.state.log_history if "loss" in e]
    summary = {"fold": args.fold, "n_train": len(train_rows), "n_eval": len(rows), "dropped": dropped,
               "per_pair_accuracy": acc, "trl_eval": trl_eval,
               "first_train_loss": losses[0] if losses else None, "last_train_loss": losses[-1] if losses else None,
               "train_seconds": round(train_s), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "args": {k: v for k, v in vars(args).items() if k != "func"}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    log(f"fold {args.fold}: per-pair accuracy {acc:.3f} | TRL eval_rewards/accuracies "
        f"{trl_eval.get('eval_rewards/accuracies')} | saved {out}")
    if args.save_adapter:
        trainer.save_model(str(out / "adapter"))


def cmd_summarize(args):
    pairs = load_jsonl(args.pairs)
    runs = Path(args.runs).expanduser()
    margins, missing = {}, []
    for k in range(json.loads(Path(args.folds).read_text())["k"]):
        f = runs / f"fold_{k}" / "per_pair.jsonl"
        if not f.exists():
            missing.append(k)
            continue
        margins.update({r["pair_id"]: r["margin"] for r in load_jsonl(f)})
    if missing:
        sys.exit(f"ERROR: folds without results: {missing}")
    scored = [p for p in pairs if p["pair_id"] in margins]
    if len(scored) != len(pairs):
        print(f"note: {len(pairs) - len(scored)} pairs have no DPO result (dropped as too long?)")
    dpo = metrics(scored, [margins])
    rm = json.loads((HERE / "results" / "cv_results.json").read_text())["metrics"]

    def pct(x):
        return f"{100 * x:.1f}%"

    lines = ["# DPO vs reward model on the same task folds", "",
             f"{len(scored)} human pairs, 5 folds by task (`task_folds.json`). Accuracy = % of held-out pairs "
             "where the method prefers our chosen step. CI: 95% bootstrap over tasks.", "",
             "| Method | Accuracy | 95% CI | Unanimous pairs |", "|---|---|---|---|"]
    rows = [("Untrained RM", rm["untrained"]), ("Frozen embeddings + logistic regression", rm["frozen_logreg"]),
            ("LoRA reward model (3 seeds)", rm["lora"]), ("DPO (Qwen3-8B + LoRA)", dpo)]
    for name, m in rows:
        a, u = m["all"], m["unanimous"]
        lines.append(f"| {name} | {pct(a['accuracy'])} | {pct(a['ci95'][0])}–{pct(a['ci95'][1])} | "
                     f"{pct(u['accuracy']) if u.get('n') else 'n/a'} |")

    # Paired difference on the same pairs: RM (fraction of seeds right) minus DPO (right or not), bootstrap over tasks.
    rm_margins = json.loads((HERE / "results" / "cv_results.json").read_text())["margins"]["lora"]
    diff = [sum(s[p["pair_id"]] > 0 for s in rm_margins) / len(rm_margins) - (margins[p["pair_id"]] > 0)
            for p in scored]
    diff_ci = bootstrap_ci(diff, [p["task_id"] for p in scored])
    # TRL's own eval accuracy, pooled over folds (same pairs, computed inside DPOTrainer.evaluate()).
    summaries = [json.loads((runs / f"fold_{k}" / "summary.json").read_text())
                 for k in range(json.loads(Path(args.folds).read_text())["k"])]
    trl_right = sum(round(s["trl_eval"]["eval_rewards/accuracies"] * s["n_eval"]) for s in summaries)
    n_eval = sum(s["n_eval"] for s in summaries)
    dpo_right = sum(margins[p["pair_id"]] > 0 for p in scored)
    a0 = summaries[0]["args"]
    lines += ["",
              f"- LoRA reward model minus DPO, same pairs: {100 * sum(diff) / len(diff):+.1f} points "
              f"(95% CI {100 * diff_ci[0]:+.1f} to {100 * diff_ci[1]:+.1f}, bootstrap over tasks).",
              f"- DPO accuracy is {dpo_right}/{len(scored)}, scored per pair with the DPO implicit reward. "
              f"TRL's own eval gives {trl_right}/{n_eval}: most DPO margins are within ±0.1, so bf16 noise flips "
              "some pairs between the two scoring paths.",
              f"- DPO: {a0['model']}" + (f" (revision `{args.base_revision}`)" if args.base_revision else "") +
              f", LoRA r={a0['lora_r']}, beta {a0['beta']}, lr {a0['lr']}, {a0['epochs']:g} epochs, "
              f"grad accum {a0['grad_accum']}, seed {a0['seed']}, bf16, 1 seed. GPUs: "
              f"{', '.join(sorted({s['gpu'] for s in summaries}))}.",
              "- Reward model: Qwen3-0.6B, 3 seeds, fp32. Inputs differ by design (see README)."]
    out = HERE / "results" / "dpo_vs_rm.md"
    out.write_text("\n".join(lines) + "\n")
    (HERE / "results" / "dpo_cv_results.json").write_text(json.dumps(
        {"metrics": dpo, "rm_minus_dpo": {"mean": sum(diff) / len(diff), "ci95": diff_ci},
         "trl_eval_correct": trl_right, "base_revision": args.base_revision,
         "fold_summaries": summaries, "margins": margins,
         "agreement": {p["pair_id"]: agreement(p) for p in scored}}, indent=2))
    print(out.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train DPO on all folds but one, score the held-out pairs")
    t.add_argument("--fold", type=int, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--pairs", default=PAIRS)
    t.add_argument("--folds", default=FOLDS)
    # defaults copied from reranking/train_dpo.py
    t.add_argument("--model", default="Qwen/Qwen3-8B")
    t.add_argument("--keep-history-reasoning", action="store_true")
    t.add_argument("--max-total-tokens", type=int, default=14000)
    t.add_argument("--epochs", type=float, default=3)
    t.add_argument("--max-steps", type=int, default=-1)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--beta", type=float, default=0.1)
    t.add_argument("--grad-accum", type=int, default=8)
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--fp32", action="store_true", help="for GPUs without bf16 (smoke tests on COOK only)")
    t.add_argument("--low-memory", action="store_true",
                   help="TRL use_logits_to_keep: logits only for completion tokens (same math, less memory)")
    t.add_argument("--save-adapter", action="store_true")
    s = sub.add_parser("summarize", help="combine the 5 folds and compare with the reward model")
    s.add_argument("--runs", required=True)
    s.add_argument("--pairs", default=PAIRS)
    s.add_argument("--folds", default=FOLDS)
    s.add_argument("--base-revision", help="Hugging Face commit of the base model the folds were trained on")
    args = ap.parse_args()
    {"train": cmd_train, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
