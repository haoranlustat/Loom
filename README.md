<p align="center">
  <img src="assets/loom-hero.png" alt="Loom: ten coloured threads on a loom. The warp is the fixed goal, the shuttle is the work that never stops, the cloth is a simple project, and the frame is the watched resources." width="100%">
</p>

# Loom: One Researcher, Ten Agent Research Threads

[![CI](https://github.com/haoranlustat/loom/actions/workflows/ci.yml/badge.svg)](https://github.com/haoranlustat/loom/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-1a1a1a.svg)](LICENSE)

**Loom keeps AI research agents on the goal, simple, within your resources, and
working without you, so that one researcher can run ten of them.**

It is an [agent skill](skills/loom/SKILL.md) for **Claude Code, Codex, Antigravity
and Grok Build** (plus DeepSeek Harness, direct model APIs, and GUI apps): one page
of principles your agents follow, and one small tool that enforces the part of them
a script can check.

## What Loom is for

Give a coding agent a research project and leave it alone for a day. The same things
go wrong every time, whatever the project.

<p align="center">
  <img src="assets/fig-problem.png" alt="Seven habits of an agent left alone: it circles in one corner, drifts from the goal, piles on details, scatters code across a hundred files, fills the disk, leaves the GPU idle, and stops after every step. Loom answers them with four principles." width="100%">
</p>

None of these is a lack of ability. They are habits, and reminding an agent in a
prompt does not break them for long. Loom turns each one into something that is
checked every cycle.

## The idea

On a loom the warp is fixed and the shuttle keeps moving. A research thread works the
same way: the goal stays where the researcher put it, and the work goes on, one
small step at a time.

### 1. The goal is fixed

Each thread has a one-page charter: the goal, the question, what counts as done, and
what is out of scope. You write it and seal it. An agent reads it at the start of
every cycle and cannot change it. Every fifth cycle the agent stops writing code and
looks at the whole picture instead.

<p align="center">
  <img src="assets/fig-goal.png" alt="The charter has four parts: goal, question, done when, not doing. Every cycle starts from it. Cycles 5 and 10 are step backs with no code and three questions: what is the biggest unknown, is the recent work aimed at it, and what can be deleted." width="100%">
</p>

### 2. Keep only what is needed

A project has a budget of files and folder levels. An agent that goes over it may
only delete and merge until it is back under. Every step is also named for what it
is, a change of *principle* or a *detail*, and three details in a row force a step
back.

<p align="center">
  <img src="assets/fig-budget.png" alt="Left: what an agent builds, 43 files in folders six levels deep. Right: what the budget allows, a notebook, a data file and a README, 3 of 12 files." width="100%">
</p>

### 3. Resources are watched

A full disk stops every agent on the machine, and an idle GPU is money spent on
nothing. Loom checks both every cycle. It also keeps each thread's memory to one
short file that is rewritten, not appended to, and sends temporary files to one
folder that can be emptied at any time.

<p align="center">
  <img src="assets/fig-resources.png" alt="Three meters. Disk: 62% full, with marks at 80% (clean up first) and 90% (stop). GPU: one busy, one idle. Memory: STATE.md at 48 of 120 lines." width="100%">
</p>

### 4. The work never stops

Every cycle ends by writing down the next step, so a fresh agent with no memory can
carry on. `loom run` starts that fresh agent, again and again. A question for you is
written down and the agent moves to something it can do without the answer. You look
in when you like.

<p align="center">
  <img src="assets/fig-loop.png" alt="The cycle: brief, one step, done. Loom run starts a fresh agent for the next cycle. Every fifth cycle is a step back. The researcher looks in with loom threads." width="100%">
</p>

## How to use it

**1. Install the skill** for the agent you use. Python 3.11 or newer on Linux or macOS; nothing else.

```bash
git clone https://github.com/haoranlustat/loom && cd loom
./install.sh claude         # Claude Code
./install.sh codex          # Codex
./install.sh antigravity    # Antigravity
./install.sh grok           # Grok Build
```

| Agent | Where the skill goes |
|---|---|
| Claude Code | `~/.claude/skills/loom` |
| Codex | `~/.agents/skills/loom` |
| Antigravity | `~/.gemini/config/skills/loom` |
| Grok Build | `~/.grok/skills/loom` |

The installer prints an `alias` line that gives the tool the short name `loom`.
Claude Code users can also install it as a plugin:
`claude plugin marketplace add haoranlustat/loom`, then
`claude plugin install loom@loomlab`.

**2. Start a thread** and say what it is for.

```bash
loom init sparse-attention     # makes CHARTER.md, STATE.md, loom.toml, scratch/
cd sparse-attention
# write the goal, the question, "done when" and "not doing" into CHARTER.md
loom seal
```

**3. Let it run** with whichever CLI, model, API, or app has the tokens you want to spend.

```bash
loom run --agent claude          # Claude Code CLI (or sonnet@claude, opus@claude)
loom run --agent codex           # Codex CLI (or o3@codex)
loom run --agent agy             # Antigravity CLI (--mode accept-edits)
loom run --agent grok            # Grok Build CLI
loom run --agent dsh             # DeepSeek Harness CLI
loom run --agent deepseek        # direct API with line-range read_file, edit_file, retries, reasoning max_completion_tokens & token/cache telemetry (also: xai, openai, gemini, anthropic, api)
loom run --agent app             # interactive handoff for Claude Code App / Antigravity / Web
loom run --dry-run --agent claude  # read-only pre-flight check (seal, budget, agents, GPUs)
```

Switch models by role, fall back across providers when one hits a quota limit, or pass
any custom command after `--`:

```bash
loom run --agent sonnet@claude,codex,deepseek --stepback-agent opus@claude
loom run -- claude -p --dangerously-skip-permissions   # custom headless command
```

Each thread holds its own lock (`.loom/run.lock`), its own `scratch/`, and either
a pinned GPU (`--gpu 0`) or a dynamic lease from a shared OS-`flock` GPU pool
(`--gpu pool` / `--gpu-pool 0,1,2,3`), so ten threads can share four GPUs with
zero OOM collisions and no scheduler daemon. Rate-limited providers enter a shared
cooldown pool (`~/.loom/cooldown.json`) so sibling threads skip straight to the
next fallback:

```bash
loom up ~/research --agent sonnet@claude,codex,deepseek --gpu-pool 0,1,2,3
loom watch ~/research            # live dashboard: threads, GPU leases, cooldowns
loom stop ~/research             # stop running or GPU-waiting threads cleanly
```

Every cycle is diff-checked without requiring git: `loom.toml` is strictly validated
against typos on `loom seal`, `stepback` rejects code edits, `cleanup` verifies
measurable reduction, `loom.toml` accepts optional `verify_cmd` (finish gate) and
`auto_commit = true` (per-cycle git checkpointing), strict thread-root containment
blocks symlink/`..` escapes across `loom`, `install.sh`, and direct-API tools, and
interactive Claude Code, Codex, or Antigravity sessions share the same canonical
`hooks.check_shell_command` sealed-file, shell/git, and cycle guards via
`loom hooks install` (or `--client codex` / `--client antigravity`).

Every run stops by itself after 20 cycles (`--max-cycles`, `--hours`, `--timeout`),
when the thread is finished or waiting on you, when the disk reaches its stop mark,
or when you run `loom stop`.

**4. Look in** whenever you like.

```bash
loom watch ~/research          # live portfolio view (or --once / --json)
loom threads ~/research        # live status, goal, last cycle, next step, asks
loom report ~/research         # portfolio metrics table: cycles, GPU-s, tokens (--json / --csv)
loom answer "Use lr=1e-4"      # record researcher decision and unblock a waiting thread
loom history                   # chronological cycle timeline (alias: loom log)
loom rollback 3 --dry-run      # thread-scoped checkpoint restore from cycle 3
loom doctor                    # check Python, git, GPUs, CLIs/APIs, Claude/Codex/Antigravity hooks, seal
loom check --verify --json     # run sealed verify_cmd read-only (optional --json)
loom status --json             # disk, GPUs, GPU pool leases, ready agents, cooldowns (--json)
loom stop ~/research           # stop running threads cleanly after their current cycle
```

To watch a whole thread run in one second, with a stand-in for the agent, try the
[thread walkthrough](examples/thread) or the offline 4-thread × 2-GPU
[portfolio walkthrough](examples/portfolio). The full method, as your agents read it, is in
[`SKILL.md`](skills/loom/SKILL.md), and the 4-layer harness design is in
[`ARCHITECTURE.md`](ARCHITECTURE.md).

## When a result has to be trusted

Optional. For a number you will build on, an agent can file the result as a *claim*
with its evidence, and a second agent that sees nothing else tries to break it. You
read only what survived. See the last section of [`SKILL.md`](skills/loom/SKILL.md)
and the [claims walkthrough](examples/claims).

[MIT](LICENSE)
