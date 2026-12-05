---
title: "Sandbox Backend Choice"
summary: "The harness runs R2E-Gym's Docker images through apptainer or udocker instead of requiring Docker, leaving the Docker code path untested."
topics: [decisions, harness, sandboxing, infrastructure]
sources:
  - id: context-sandbox
    type: file
    path: CONTEXT.md
  - id: sandboxing-config
    type: file
    path: sandboxing/config.py
---

The rollout harness needs to run R2E-Gym's pre-built Docker images on three
different machines — Colab, the COOK cluster, and the Unity HPC cluster —
none of which let an ordinary user run Docker itself. The project's original
proposal assumed Docker as the sandbox backend, but the harness was built and
now runs against two backends that are not Docker at all: Apptainer on
Unity, and udocker on Colab and COOK. CONTEXT.md's decisions table records
this change plainly: "Sandbox | Docker (proposal) | udocker (Colab), Apptainer
(Unity) (now)" [@context-sandbox]. The Docker code path still exists in the
harness, but it has never actually been exercised.

## Context

Unity and COOK are shared HPC environments, and shared clusters generally do
not give ordinary users root access to a Docker daemon — running arbitrary
containers as root is a security boundary the cluster operators do not open
up for every job. CONTEXT.md's section 5 describes what each cluster offers
instead: on Colab, "udocker runs R2E-Gym Docker images without Docker,"
verified by a smoke test on the aiohttp task `fca11627` that passed 13/14 on
the buggy image and 14/14 on the gold fix; on Unity, Apptainer pulls a 410 MB
SIF image (about 10 minutes the first time) and reaches the same 13/14 result
[@context-sandbox]. Section 9's findings add the reason COOK specifically
cannot fall back to its own native container tool: COOK's `singularity`
binary fails outright on Docker-format images with a permission error on
`/etc/hosts`, so COOK uses udocker instead of the container runtime it ships
with by default [@context-sandbox].

## Decision

`sandboxing/config.py`'s `detect_backend()` function codifies a fixed
preference order rather than requiring the caller to name a backend: prefer
Apptainer if it is installed (Unity), otherwise fall back to Docker only if a
daemon actually answers (a plain local machine), and otherwise fall back to
udocker (Colab, COOK) [@sandboxing-config]. The docstring states the reasoning
for skipping COOK's native tool outright: "COOK's `singularity` is skipped on
purpose: it cannot load Docker images there" [@sandboxing-config]. `backend:
auto` in `pilot.yaml` resolves through this same function, so a config does
not need to know in advance which cluster it is running on
[@sandboxing-config].

The Docker branch is kept in the code — `docker_works()` checks for the
`docker` binary and pings `docker info` before anything is scheduled
[@sandboxing-config] — but CONTEXT.md's own section 5 flags it directly:
"Backends: `backend: auto` picks apptainer (Unity), else docker if it runs,
else udocker (Colab, COOK). Docker path is untested" [@context-sandbox]. The
project chose to keep the Docker path available for a plain developer
machine where it might someday run, rather than delete it, while accepting
that none of the machines the project actually uses can exercise it.

## Consequences

The two backends that matter in practice, Apptainer and udocker, are both
independently verified against the same smoke test and reach the same
result: 13/14 on the buggy image, 14/14 on the gold fix, on both Colab and
Unity [@context-sandbox]. That gives the project confidence the sandbox and
grading logic are backend-independent in the cases that are actually run.

The cost is that the Docker branch of `detect_backend()` and `docker_works()`
is dead code in every environment the project currently uses — it only
activates on a machine with a working Docker daemon, which none of Colab,
COOK, or Unity provide. Any future bug specific to the Docker path (for
example, in how it mounts a working tree or sets environment variables
compared to Apptainer or udocker) would not be caught by any of the project's
existing smoke tests, because none of them run on a machine where
`docker_works()` returns true. This is an accepted, named risk rather than an
oversight: the decision trades a completely untested code path for two
backends that are confirmed to work on the clusters the project actually has
access to.

See [Sandbox Backends](../architecture/harness/sandbox-backends) for how
`detect_backend()` and the per-backend sandbox wrappers are structured.
