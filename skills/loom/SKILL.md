---
name: loom
description: Loom keeps AI research agents on the goal, simple, within resources, isolated across parallel threads, and working unattended across any model, CLI, API, or app. Use this skill whenever you work in a research or experiment project that has a CHARTER.md, a STATE.md, a loom.toml, or a .loom folder; whenever you are asked to run long-horizon research agents unattended or continuously, run several research threads in parallel without interference (locks, GPU pinning), switch between Claude Code, Codex, Antigravity, Grok Build, DeepSeek Harness, or direct APIs, keep a project small and readable, stop an agent drifting from its goal or over-engineering, manage disk space, scratch files, or idle GPUs, or report where several agents' threads stand; and whenever the user mentions Loom, a charter, a cycle, a step back, a research thread, or asks "what are my agents doing". Also use it when a result must be verified before the researcher relies on it (claim, blind check, verdict, delta).
---

# Loom

Left alone, a research agent goes wrong in the same few ways. It circles in one corner
and loses the big picture. It drifts from the goal. It piles on small details instead
of changing the method. It scatters code over a hundred files. It fills the disk,
leaves the GPU idle, and stops after every step to wait for a human.

Loom is four principles against those habits, and one small tool that enforces the
part of them a script can check: `scripts/loom.py` in this skill's folder (Python
3.11+, no dependencies; called `loom` below).

A **thread** is one research project in one folder. On a loom the warp is fixed and
the shuttle keeps moving; a thread works the same way.

## Four principles

**1. The goal is fixed.**
`CHARTER.md` holds the goal, the question, what counts as done, and what is out of
scope. The researcher wrote it and only the researcher changes it. Every cycle starts
by reading it, because an agent deep in a bug has forgotten why the bug matters.
Every fifth cycle is a *step back*: no code, only three questions. What is the
biggest unknown between here and done? Is the recent work aimed at it? What can be
deleted?

**2. Keep only what is needed.**
A project has a budget of files and folder levels, and most projects fit in one
notebook or one script. Every step is either a *principle* step (it changes the
method or the experiment, or runs an experiment that decides something) or a *detail*
(everything else that adds). Details feel like progress and are usually not; three
in a row force a step back. Over budget, the only work allowed is deleting and
merging. The reader of this project is a human with ten minutes.

**3. Resources are watched.**
Temporary files live in `scratch/` and can be deleted at any time. `STATE.md` is the
thread's only memory; it is rewritten each cycle, never appended to, and has a line
limit. When the disk passes its first mark, the next cycle frees space before
anything else; at the second mark everything stops, because a full disk stops every
thread on the machine. An idle GPU with an experiment ready is a mistake: start the
run first, then think.

**4. The work never stops.**
A cycle ends by writing the next step into `STATE.md`, so that a fresh agent with no
memory can begin the next cycle without anyone's help. A question for the researcher
goes under "Waiting on the researcher" in `STATE.md`, and the work moves to whatever
can be done without the answer. Stopping to ask is the last resort, not the default.

When a situation is not covered below, decide from these four.

## The cycle

```
loom brief   →   one step   →   rewrite STATE.md   →   loom done KIND "one sentence"
```

`loom brief` prints what this cycle must be, then the charter, the state and where
things stand. Do what it says, and only that:

- **One step of work.** Do the step under "Next" in `STATE.md`, the smallest that
  moves toward "Done when".
- **Step back.** Write no code. Re-read the charter, look at the whole project,
  rewrite "Big picture" and "Next".
- **Clean up.** Something is over budget or the disk is filling. Delete and merge
  until it is not.

Close the cycle with `loom done` and the kind that is true:

| Kind | Means |
|---|---|
| `principle` | changed the method or the experiment, or ran an experiment that decides something |
| `detail` | anything else that adds: options, logging, plots, polish, refactoring |
| `cleanup` | deleted or merged files, freed disk, shortened `STATE.md` |
| `stepback` | wrote no code; re-read the charter and re-planned |
| `finished` | the charter's "Done when" is met |
| `waiting` | nothing at all can move until the researcher answers |

The sentence after the kind says how the cycle moved toward the goal. If you cannot
write that sentence, the cycle did not, and that is worth noticing.

`loom done` refuses a cycle when the charter was edited, the project is over budget
(even for `cleanup`, `stepback`, or `finished`), a step back was due, "Next" is
unchanged, `stepback` modified code files, `cleanup` made no measurable reduction,
or a configured `cycle.verify_cmd` fails before `finished`. Every closed cycle
records objective file/LOC deltas in `.loom/cycles.jsonl` (and optionally commits
cycle changes cleanly when `cycle.auto_commit = true` in a git repo). Fix the cause.
Do not look for a kind that gets accepted, do not edit `CHARTER.md` or `loom.toml`,
and do not move code into an ignored folder to hide it from the count. If the budget
is truly too small for the goal, say so under "Waiting on the researcher"; raising
it is their call.

`loom check` gives the same checks as an exit code (`loom check --verify` runs a
sealed `cycle.verify_cmd` read-only on demand; `--json` emits structured output),
and `loom status` (`--json`) shows the disk, GPUs and pool leases, ready agents,
active provider cooldowns, and the largest folders.

## Setting a thread up

This part is the researcher's, or yours when they ask you to set one up.

```bash
loom init sparse-attention     # CHARTER.md, STATE.md, loom.toml, scratch/
# the researcher fills in CHARTER.md, and adjusts the budget in loom.toml if needed
loom seal                      # validates loom.toml strictly against typos and freezes both files
```

To keep an agent working without anyone prompting it, `loom run` starts a fresh
context once per cycle with the rendered brief and the instruction to do one cycle and
close it with `loom done`. Any CLI harness, direct model API, GUI app, fallback chain,
or raw command works:

```bash
loom run --agent claude          # Claude Code CLI (or sonnet@claude, opus@claude)
loom run --agent codex           # Codex CLI (or o3@codex)
loom run --agent agy             # Antigravity CLI (--mode accept-edits)
loom run --agent grok            # Grok Build CLI
loom run --agent dsh             # DeepSeek Harness CLI
loom run --agent deepseek        # direct API with line-range read_file, edit_file, retries, reasoning max_completion_tokens & token/cache telemetry (also: xai, openai, gemini, anthropic, api)
loom run --agent app             # copy-paste handoff for Claude Code App / Antigravity / Web
loom run --dry-run --agent claude  # read-only pre-flight check without acquiring locks
loom run -- claude -p --dangerously-skip-permissions   # any custom command
```

To spread work across providers or roles, pass a comma-separated fallback chain and
optional role overrides (or set `[agents]` in `loom.toml` / aliases in `~/.loom/agents.toml`).
When a provider hits a rate limit or quota error, Loom records an atomic cooldown in
`~/.loom/cooldown.json` so parallel threads automatically skip straight to the next
fallback:

```bash
loom run --agent sonnet@claude,codex,deepseek --stepback-agent opus@claude
```

To run many threads without interference, each thread acquires an exclusive lock
(`.loom/run.lock`), isolates its own `scratch/` (with optional `thread_gb` disk limit),
and can either pin a GPU (`--gpu 0`) or lease free GPU(s) per work cycle from a shared
OS-`flock` pool (`--gpu pool`, `--gpu pool:2`, `--gpu auto`, `--gpu-pool 0,1,2,3`):

```bash
loom up ~/research --agent claude,codex,deepseek --gpu-pool 0,1,2,3
loom watch ~/research            # live threads, GPU leases, cooldowns (--once / --json)
loom stop ~/research             # clean stop after current cycle (--force for SIGTERM)
```

For interactive Claude Code, Codex, or Antigravity sessions, install native
`PreToolUse` and `Stop` lifecycle hooks so strict thread-root containment,
sealed files (including shell wrappers, in-place edits, `apply_patch`, and
destructive `git` commands), and cycle-closure reminders are enforced via the
same canonical `hooks.check_shell_command` guard shared with direct-API `run_shell`:

```bash
loom hooks install                        # Claude Code (.claude/settings.json, or --scope user)
loom hooks install --client codex         # OpenAI Codex CLI (.codex/hooks.json, or --scope user)
loom hooks install --client antigravity   # Antigravity (.agents/hooks.json, or --scope user)
```

`loom run` stops after `--max-cycles` (default 20), `--hours`, or per-cycle `--timeout`,
when the thread is `finished` or `waiting`, when the disk reaches its stop mark, when
`loom stop` writes `.loom/STOP`, or when the agent ends three times without closing a
cycle (with an automatic nudge on retry).

`loom threads FOLDER` prints a few lines per thread: live running status, the goal,
the last cycle, the next step, what it is asking the researcher, GPU conflicts, and
anything over budget. Hand that to the researcher as it is.

For operational recovery, unblocking waiting threads, metrics, and environment checks:

```bash
loom answer "Use lr=1e-4"        # record decision in STATE.md and unblock waiting thread (--next STEP)
loom history --last 20           # chronological cycle timeline (alias: loom log; --json)
loom rollback 3 --dry-run        # preview or execute thread-scoped restore to cycle 3
loom report ~/research --json    # portfolio metrics: cycles, GPU-s, total_tokens_in/out (--json / --csv)
loom doctor                      # check Python, git, GPUs, CLIs/APIs, hook health/stale scripts, and thread seal/budget
```

## When a result has to be trusted

Optional, for a number the researcher will build on. A result is filed as a *claim*,
checked by an agent that sees nothing but the claim and its evidence, and reaches the
researcher only if it survives.

```toml
thread = "sparse-attention"
assertion = "The fine-tuned model reaches 84.12% accuracy, 0.30 points above the base model (83.82%)."
scope = "Dev split, 3 seeds, default learning rate."
weakest_point = "Three seeds may not separate a 0.30 point gap from seed noise."

[[evidence]]                 # files the experiment wrote, not notes about them
path = "results/eval.json"
quote = '"accuracy": 0.8412' # optional: text that must be there

[[derived]]                  # any number you computed rather than read
value = "0.30"
from = "84.12 - 83.82"
```

1. `loom assert claim.toml` checks the claim (every slot present, every number found
   in the evidence, the arithmetic right) and freezes the evidence.
2. `loom blind C-0001` prints the packet. Give it to a fresh context with no other
   background: a new subagent or a new session. If you wrote the claim, you cannot
   judge it.
3. The checker recomputes every number, attacks the weakest point first, and files a
   verdict with `loom verdict verdict.toml`. The file names the claim
   (`claim = "C-0001"`) and gives `outcome = "refuted"` with one `[[counter]]`
   (`cites`, `quote`, `argument`), or `outcome = "survived"` with at least three
   `[[attack]]` entries (`tried`, `found`).
4. `loom delta` shows the researcher what survived since their last `loom ack`.
