---
title: "Rollout Loop"
summary: "sandboxing/agent.py wires mini-SWE-agent into the sandbox with a repeat guard that ends looping runs, a per-step diff attached to every tool result, and a best-of-N reranking model used when the run's condition is untrained_rm or rm_rerank."
topics: [architecture, harness, reranking]
sources:
  - id: agent-py
    type: file
    path: sandboxing/agent.py
  - id: run-py
    type: file
    path: sandboxing/run.py
  - id: context-bugs
    type: file
    path: CONTEXT.md
---

`sandboxing/agent.py` is where a rollout actually happens, step by step: it
subclasses mini-SWE-agent's `DefaultAgent` and `LocalEnvironment` to run every
agent action inside one task's [Sandbox Backends](sandbox-backends) container,
to stop a run that is clearly looping instead of letting it burn its whole
step budget, and — for two of the project's experimental
[Selector Arms](../../concepts/selector-arms) — to sample several candidate next
actions per step and have a scorer pick one instead of taking whatever the
model happened to generate [@agent-py]. Every one of these pieces exists
because of a specific failure the team observed in an earlier run, not as
speculative hardening.

## The prompt fix and the model wrapper

Before any of the looping logic matters, `agent_config(cfg)` patches
mini-swe-agent's own bundled `swebench.yaml` template in one place: its
worked example originally showed the command `find src -name '*.java' | grep -i
builder`, and the first real run on this harness copied that literal command
29 times in a row, because the repository it was working on had no `src/`
directory at all [@agent-py] [@context-bugs]. `agent_config` replaces that
example with a safer one and appends a note to the prompt stating that the
repo is checked out at `/testbed` and that the agent should start with `ls`
rather than assume a layout [@agent-py].

`HistoryModel`, the base model class every condition uses, exists to keep
multi-turn thinking out of the prompt sent back to the server: when it
prepares past assistant turns for the API, it strips `reasoning_content` from
them, following the advice for Qwen's multi-turn behavior, while the
trajectory saved to disk keeps the full thinking text in `agent.messages`
[@agent-py]. This separation — short history for the model, full history for
the record — is why [Trajectory Persistence](trajectory-persistence) can save
an untruncated transcript without that length distorting every later prompt
in the same run.

## The repeat guard: ending a run before it wastes its whole budget

`SandboxEnvironment(LocalEnvironment)` wraps every action's shell command
through `sandbox.command(...)` before running it, and tracks whether the
*same* command just failed twice in a row: `last_failed` holds the most
recent failing command, `streak` counts consecutive identical failures, and a
different failing command (or any success) resets the streak back to zero
[@agent-py]. Once `streak` reaches `max_repeats` (a config value; `0` disables
the guard entirely), `SandboxEnvironment.stopped` becomes `True` [@agent-py].

This mechanism exists because an earlier, weaker defense did not work.
CONTEXT.md records a Qwen3-4B run (thinking off) that issued the same failing
`find src ... | grep router` command 30 times over a 30-step budget — 27 exact
repeats and zero resolution — and notes that sampling with `presence_penalty`
alone did not stop it [@context-bugs]. The fix tracked in the project's bug
table is exactly this guard: stop after 5 identical failing commands in a row,
raised as a `RepeatedFailure` [@context-bugs] [@agent-py].

`GuardedAgent(DefaultAgent)` is where that stop actually happens, and the
order it happens in is deliberate. `execute_actions` first calls the parent
implementation to get the tool's own observation recorded, and only after
that checks `self.env.stopped` and raises `RepeatedFailure` [@agent-py]. The
comment in the code calls this "David's message-protocol check" — raising
before the tool response is appended would leave an assistant message with a
tool call and no matching tool response in `messages[]`, which is exactly the
kind of malformed transcript [Trajectory Persistence](trajectory-persistence)'s
validator call is built to reject [@agent-py]. `RepeatedFailure` itself is an
`InterruptAgentFlow` that constructs a synthetic `exit` message carrying
`extra.exit_status = "RepeatedFailure"`, so a guard-stopped run ends the same
way mini-swe-agent's own step-limit and cost-limit stops do [@agent-py]. As a
backstop, `run_one` in `sandboxing/run.py` also force-sets the saved
trajectory's `exit_status` to `"RepeatedFailure"` whenever `env.stopped` is
true after `agent.run()` returns, independent of whatever exception path was
taken [@run-py].

`SandboxEnvironment.execute` does one more thing on every single tool call,
not just failing ones: it computes the accumulated diff since the sandbox's
starting snapshot and attaches it as `result["extra"]["diff"]`. `diff()` uses
its own `GIT_INDEX_FILE` so that staging files for this diff does not disturb
whatever `git status` or `git diff` the agent itself is running inside the
container, and the diff text is capped at 20,000 characters
(`DIFF_LIMIT`) with a truncation note appended if it overflows [@agent-py].
That gives every saved step a snapshot of exactly what had changed in the
working tree at that point in the run, independent of what the final patch
turns out to be.

## Best-of-N reranking: RerankModel

Two of the project's conditions, `untrained_rm` and `rm_rerank`
(`RERANK_CONDITIONS`), do not take the first candidate the model produces —
they sample several and pick one. `make_model(cfg, seed)` returns a
`RerankModel` for those two conditions and a plain `HistoryModel` for the
others, with a comment noting that the `unguided` and `dpo` conditions use the
same model class because for DPO the server applies the LoRA adapter rather
than the harness switching model classes [@agent-py].

`RerankModel._query` fires `n` parallel LiteLLM requests at once, each with a
distinct sampling seed derived from the run seed and a per-call counter so
that seeds never repeat across steps or candidates within a run
[@agent-py]. It passes the raw candidate messages to
`reranking.rerank.select(messages, candidates, scorer)` — documented further
in [Reranking Loop](../training/reranking-loop) — and takes whichever candidate
`select` returns as the step's actual action [@agent-py]. Which scorer gets
used is the only difference between the two rerank conditions:
`make_scorer(cfg, seed)` returns `reranking.rerank.RandomScorer` for
`untrained_rm`, standing in for an untrained reward model that ranks at
chance, and a `RerankScorer` wrapping a lazily-loaded `reward_model.rm.RewardModel`
for `rm_rerank`, loaded once per process via a module-level cache rather than
once per task so the model weights are not reloaded for every rollout
[@agent-py]. Because 8 thinking candidates can share one GPU and make a single
step take several minutes, `make_model` raises the LiteLLM request timeout to
one hour for both rerank conditions — the default would have retried and
re-sent all 8 requests before a slow step finished [@agent-py].

Every candidate, not just the winner, is kept: `RerankModel.query` attaches a
log — sample and score timings, every candidate's seed, command, content, and
finish reason, which index was chosen, and the scores behind that choice — as
`message["extra"]["rerank"]` on the resulting assistant message, or on the
raised error's message if every candidate failed to produce a valid tool call
[@agent-py]. That per-step log is the raw material later reused to build
preference pairs; it is also the practical reason reranking depends on the
diversity of the candidates it is choosing between. CONTEXT.md's diversity
test found that with thinking off, one trajectory's candidates collapsed to a
single distinct command with 8/8 exact repeats by step 6, while thinking on
produced 2 to 8 distinct commands with no repeats at any step — meaning a
reward model has nothing to choose between once the policy itself has started
looping, independent of the repeat guard described above
[@context-bugs].

See [Trajectory and Branching](../../concepts/trajectory-and-branching) for how
a saved step's prefix is later used to reconstruct comparable candidates
offline, and [Trajectory Persistence](trajectory-persistence) for how the
finished run assembled by this loop gets validated and written to disk.
