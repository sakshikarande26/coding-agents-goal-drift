---
title: "Pinned Old-GPU Dependencies"
summary: "reward_model/requirements.txt pins torch and transformers to specific older versions because COOK's 1080 Ti and TITAN X GPUs cannot run transformers 5.x's rotary-embedding kernel."
topics: [decisions, training, reward-model, infrastructure]
sources:
  - id: rm-requirements
    type: file
    path: reward_model/requirements.txt
  - id: cook-sbatch
    type: file
    path: reward_model/cook_rm.sbatch
  - id: context-cook
    type: file
    path: CONTEXT.md
---

`reward_model/requirements.txt` pins every major dependency the reward model
needs — `torch==2.13.0`, `transformers==4.57.6`, `peft==0.17.1`,
`scikit-learn==1.9.1`, `numpy==2.5.5`, `accelerate==1.16.0` — rather than
letting them float to the latest release [@rm-requirements]. This is not a
general caution-first policy; it is forced by one specific piece of hardware,
the GTX 1080 Ti and TITAN X GPUs on the COOK cluster, which is the only
machine that has actually run the reward model's training and evaluation
code so far.

## Context

The file's header comments state the environment this applies to directly:
`~/venvs/reward-model` on COOK, Python 3.13, with torch installed separately
from `--index-url https://download.pytorch.org/whl/cu126` so it keeps CUDA
kernels for older GPU architectures, specifically `sm_50`/`sm_60`, which
covers the 1080 Ti and TITAN X cards in the lab [@rm-requirements]. The
transformers pin has a more specific cause: "transformers 5.x loads a
prebuilt rotary kernel that needs sm_70+, so it is pinned to 4.57"
[@rm-requirements]. Rotary position embeddings are part of how Qwen3 (the
reward model's base model) computes attention, so this is not an optional
feature — if the kernel transformers ships for it requires a newer GPU
architecture than the one actually available, training fails outright rather
than running slower.

This is not an isolated finding specific to the reward model's own
dependency file. CONTEXT.md's section 9 independently confirms the same
GPU-generation ceiling from the serving side: "vLLM 0.33 does not run on the
1080 Ti (`cudaErrorNoKernelImageForDevice`), so COOK is for development only,
with llama-server" [@context-cook]. Two unrelated pieces of software — vLLM
for serving, transformers for training — hit the same wall on the same
hardware, which is why COOK's GPUs specifically, not the project's dependency
choices in general, are the forcing constraint here.

## Decision

The reward model's training and evaluation stack is pinned to the newest
versions of torch and transformers that still run on COOK's `sm_50`/`sm_60`
GPUs, rather than to the newest versions available. `reward_model/cook_rm.sbatch`
makes this load-bearing, not theoretical: it submits to COOK's `gtx`
partition (the partition that actually has 1080 Ti and TITAN X cards),
requests one GPU, and activates exactly this pinned virtual environment
before running `smoke`, `cv`, and `final` in sequence — "torch cu126 build:
runs on the 1080 Ti (sm_61)" [@cook-sbatch]. Every reward-model run that has
actually executed in this repo, including the cross-validation numbers in
`reward_model/OUTPUTS.md`, ran through this exact pinned environment.

## Consequences

The pin makes COOK usable for reward-model work at all — without it,
`transformers>=5.0`'s rotary kernel would make training fail on every GPU
the lab has for this purpose. It also means the pin cannot simply be removed
to pick up a newer transformers release (for a new model architecture or a
security fix) without either staying below 5.x indefinitely or moving the
workload off COOK's GPUs entirely. The constraint is specifically tied to
COOK's hardware, not to the project as a whole: CONTEXT.md's section 7 notes
Unity's `gpu-preempt` partition has L4 GPUs, and the DPO cross-validation
work in `reward_model/dpo_cv.py` already runs on Unity A100s rather than
COOK [@context-cook]. Any future reward-model run on Unity's newer GPUs would
not need this pin, so upgrading transformers is possible in principle — just
not on the machine this requirements file is actually written for.

See [Reward Model](../architecture/training/reward-model) for how the pinned
environment fits into the reward model's training and cross-validation
pipeline.
