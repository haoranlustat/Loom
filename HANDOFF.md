# Handoff

Notes for the agent taking this project over. Written 2026-12-10, at version 0.2.0.
Delete this file once its open items are done.

## What Loom is now

Loom started as a method for checking results (claims, a blind checker, a delta).
The owner then redirected it: checking results "is not that important". What he wants
Loom to fix is how research agents behave when left alone:

1. they circle in a small corner and lose the big picture;
2. they drift from the original goal;
3. they over-engineer, adding small details instead of changing the method;
4. they scatter code over many files and deep folders, unreadable for a human;
5. old memory, temporary and intermediate files pile up until the disk is full;
6. GPUs sit idle, or storage runs out and every agent on the server is stuck;
7. they stop after each step and wait to be prompted.

Version 0.2.0 answers these with four principles: **the goal is fixed**, **keep only
what is needed**, **resources are watched**, **the work never stops**. The claims
method is kept as an optional last section.

## Where things are

| Path | What it is |
|---|---|
| `skills/loom/SKILL.md` | The skill: four principles, the cycle, setup, optional claims |
| `skills/loom/scripts/loom.py` | The tool. One file, stdlib only, Python 3.11+ |
| `tests/test_loom.py` | 40 tests, grouped by principle (plus the three claim groups) |
| `examples/thread/` | Walkthrough of a thread with a stand-in agent; `./run.sh` |
| `examples/quickstart/` | The older claims walkthrough; `expected/` is checked in CI |
| `assets/make_figures.py` | Draws every README figure (needs google-chrome and Fira Sans) |
| `install.sh` | Copies the skill into Claude Code, Codex, Antigravity, Grok Build |

How the tool is organised: a *thread* is a folder with `CHARTER.md`, `STATE.md`,
`loom.toml` and `scratch/`. `loom seal` stores a hash of the charter and the budget.
`inspect()` is the one place that checks seal, budget, state file and disk; `brief`,
`check`, `done` and `run` all go through it. Cycles are appended to
`.loom/cycles.jsonl`. `disk()` and `gpus()` are plain functions so tests replace
them.

## Checked

- `python3 -m unittest discover -s tests`: 40 pass.
- `./examples/thread/run.sh` and `./examples/quickstart/run.sh`: both run clean.
- Every figure was rendered and looked at.

## Not done

1. **No run with a real agent.** `loom run` has only been driven by the stand-in in
   `examples/thread/agent.py`. Run it for real with each of `claude -p`,
   `codex exec`, `agy -p` and `grok -p`, find the permission flags each needs to work
   unattended, and put the exact commands in the README. This is the most important
   open item: the brief's wording has never been read by a model in a loop.
2. **GitHub "About" and topics are stale.** They still describe the blind-check
   method. Changing them is the owner's call and needs his approval first. Suggested
   description: "Loom keeps AI research agents on the goal, simple, within your
   resources, and working, so one researcher can run ten of them."
3. **`examples/quickstart` should be renamed `examples/claims`** (and CI and the two
   README links updated). The rename was blocked in the previous session's sandbox.
4. **The tests were not mutation-checked.** They pass, but nobody has yet broken a
   rule on purpose to confirm the matching test fails.
5. **The skill's description has not been tested for triggering.**
6. **Claims are half of `loom.py`.** If the owner agrees, move them to their own
   file or remove them; the tool would drop to about 700 lines.
7. Ideas discussed but not built: a launcher for ten threads at once (tmux), a Stop
   hook for Claude Code as an alternative to `loom run`, per-thread disk quotas.

## The owner's standing rules

- Simplicity first ("大道至简"): principles, not fiddly detail. The README says what
  Loom is for, the principles, and how to use it; few technical details, many
  figures.
- Figures: white background; never grey text; no thin, small or italic type; black
  Fira Sans; the loom keeps its original colours (wood, cream, ten thread colours).
  Avoid the generic AI look (beige and green, rounded cards, pills, serif plus mono).
- Title: "Loom: One Researcher, Ten Agent Research Threads". Target agents: Claude
  Code, Codex, Antigravity, Grok Build.
- Code and comments in English only. He prefers replies in Chinese with technical
  terms in English.
- Commits are authored as Haoran Lu with no co-author line. Do not rewrite history or
  force-push; the early commits stay as they are.
- Anything outward-facing other than pushing to this repository (repository
  settings, posts, messages) needs his approval first.
