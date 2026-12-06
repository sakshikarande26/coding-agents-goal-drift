"""Check that the GGUF DPO adapter in llama-server acts like the original PEFT adapter in Hugging Face.

Same input token ids on both engines. For each prompt: take 8 greedy tokens from HF base + adapter, then score each
position with the adapter off and on, in both engines. Compare top-1 tokens and the sign of the log-prob shift
(adapter on minus off) for the chosen token.

On COOK (outputs in ~/goal-drift-work/lora_compare):
  sbatch reward_model/cook_compare_lora.sbatch hf      # HF fp16 + PEFT on 3 T4s (the venv's torch has no Blackwell kernels)
  sbatch reward_model/cook_compare_lora.sbatch llama   # llama-server Q8 + --lora on a 1080 Ti (no T4 kernels), then the report
Result: reward_model/results/lora_compare/ (report.txt, plus the raw hf.json and llama.json)
"""
import argparse
import json
import math
import sys
from pathlib import Path

PAIRS = Path(__file__).parent / "data" / "annotated_pilot40.jsonl"
ADAPTER = Path("~/goal-drift-work/dpo_final").expanduser()
BASE = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
N_PROMPTS, N_TOKENS, TOP = 6, 8, 20  # 6: longer prompts (> 5.2k tokens) run out of memory on the T4s


def prompts(tok):
    """The shortest N distinct branch-point prefixes, as token ids from the HF chat template."""
    seen, out = set(), []
    for line in PAIRS.read_text().splitlines():
        msgs = json.loads(line)["prompt_messages"]
        key = json.dumps(msgs)
        if key in seen:
            continue
        seen.add(key)
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True, tokenize=True)
        out.append(list(ids))
    return sorted(out, key=len)[:N_PROMPTS]


def run_hf(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION, dtype=torch.float16, device_map="auto",
                                                max_memory={i: "7GiB" for i in range(torch.cuda.device_count())})  # spread evenly: leave room for attention
    model = PeftModel.from_pretrained(base, ADAPTER).eval()
    results = []
    for ids in prompts(tok):
        x = torch.tensor([ids], device=model.device)
        with torch.no_grad():
            gen = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=N_TOKENS, do_sample=False)[0, len(ids):].tolist()
            full = torch.tensor([ids + gen], device=model.device)
            keep = len(gen) + 1  # only the last positions: full logits over a 3k-token prompt don't fit in memory
            on = torch.log_softmax(model(full, logits_to_keep=keep).logits[0].float(), -1)
            with model.disable_adapter():
                off = torch.log_softmax(model(full, logits_to_keep=keep).logits[0].float(), -1)
            del full
            torch.cuda.empty_cache()
        steps = []
        for t, chosen in enumerate(gen):
            pos = t  # kept logits start at prompt position len(ids) - 1, which predicts gen[0]
            steps.append({"chosen": chosen,
                          "off": {"top1": int(off[pos].argmax()), "lp": float(off[pos, chosen])},
                          "on": {"top1": int(on[pos].argmax()), "lp": float(on[pos, chosen])}})
        results.append({"prompt_ids": ids, "gen": gen, "steps": steps})
        print(f"hf: prompt {len(results)} ({len(ids)} tokens) done", flush=True)
    Path(args.out).write_text(json.dumps(results))


def run_llama(args):
    import requests
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    url = f"http://127.0.0.1:{args.port}/completion"
    hf = json.loads(Path(args.hf).read_text()) if args.hf else None

    def score(ids, scale):
        body = {"prompt": ids, "n_predict": 1, "n_probs": TOP, "temperature": 0, "cache_prompt": True,
                "lora": [{"id": 0, "scale": scale}]}
        p = requests.post(url, json=body, timeout=1200).json()["completion_probabilities"][0]
        return {t["id"]: t["logprob"] for t in p["top_logprobs"]}, p["id"]

    results = []
    for i, ids in enumerate(prompts(tok)):
        gen = hf[i]["gen"] if hf else None  # score the same continuation HF chose
        assert hf is None or hf[i]["prompt_ids"] == ids, "prompt mismatch with the HF run"
        steps = []
        for t in range(N_TOKENS):
            ctx = ids + (gen[:t] if gen else [])
            off, off_top = score(ctx, 0.0)
            on, on_top = score(ctx, 1.0)
            chosen = gen[t] if gen else on_top
            steps.append({"chosen": chosen,
                          "off": {"top1": off_top, "lp": off.get(chosen)},
                          "on": {"top1": on_top, "lp": on.get(chosen)}})
        results.append({"prompt_ids": ids, "gen": gen, "steps": steps})
        print(f"llama: prompt {i + 1} ({len(ids)} tokens) done", flush=True)
    Path(args.out).write_text(json.dumps(results))


def report(args):
    llama = json.loads(Path(args.llama).read_text())
    hf = json.loads(Path(args.hf).read_text())
    top_off = top_on = n = 0
    signs_agree = signs_n = 0
    shifts = []
    for a, b in zip(llama, hf):
        for sl, sh in zip(a["steps"], b["steps"]):
            n += 1
            top_off += sl["off"]["top1"] == sh["off"]["top1"]
            top_on += sl["on"]["top1"] == sh["on"]["top1"]
            if sl["off"]["lp"] is None or sl["on"]["lp"] is None:
                continue  # chosen token outside llama's top-20
            dl = sl["on"]["lp"] - sl["off"]["lp"]
            dh = sh["on"]["lp"] - sh["off"]["lp"]
            shifts.append((dh, dl))
            if abs(dh) > 1e-3:  # skip positions where HF sees no shift
                signs_n += 1
                signs_agree += (dl > 0) == (dh > 0)
    mh = sum(h for h, _ in shifts) / len(shifts)
    ml = sum(l for _, l in shifts) / len(shifts)
    cov = sum((h - mh) * (l - ml) for h, l in shifts)
    corr = cov / math.sqrt(sum((h - mh) ** 2 for h, _ in shifts) * sum((l - ml) ** 2 for _, l in shifts))
    print(f"positions: {n} ({len(llama)} prompts x {N_TOKENS} tokens)")
    print(f"top-1 agreement HF vs llama, adapter off: {top_off}/{n}; adapter on: {top_on}/{n}")
    print(f"log-prob shift (on - off) of the chosen token, HF vs llama: sign agrees {signs_agree}/{signs_n}, "
          f"correlation {corr:.3f}, mean shift HF {mh:+.4f} vs llama {ml:+.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["hf", "llama", "report"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--port", type=int)
    ap.add_argument("--hf", help="llama mode: HF results, so llama scores the same continuation")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.mode == "report":
        a.llama, a.hf = a.files
    {"hf": run_hf, "llama": run_llama, "report": report}[a.mode](a)
