<p align="center">
  <img src="assets/loom-hero.png" alt="Loom: ten coloured threads hang from a beam. At the blind check three are cut; the seven that pass are woven into cloth." width="100%">
</p>

# Loom: One Researcher, Ten Agent Research Threads

[![CI](https://github.com/haoranlustat/loom/actions/workflows/ci.yml/badge.svg)](https://github.com/haoranlustat/loom/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-1a1a1a.svg)](LICENSE)

**Loom lets one researcher supervise many AI research agents. Every result an agent
reports is checked by an independent, blind agent before it reaches you.**

It is an [agent skill](skills/loom/SKILL.md) for **Claude Code, Codex, Antigravity
and Grok Build**: one page of instructions your agents follow, and one small tool
that keeps the records.

## What Loom is for

Starting ten agents on ten research questions is easy. By evening you have ten
reports. Each is fluent and confident, and you cannot tell which are right without
redoing the work yourself.

Loom changes what reaches you. Instead of ten reports to verify, you get one page of
results that have already survived an attempt to break them.

<p align="center">
  <img src="assets/fig-problem.png" alt="Without Loom, ten agents send ten reports to one researcher. With Loom, the same ten threads pass a blind check; three are stopped, and the rest arrive as one page." width="100%">
</p>

## The idea

Loom does not run your experiments or manage your agents. It decides one thing: what
a result must look like before you are asked to believe it.

<p align="center">
  <img src="assets/fig-loop.png" alt="Agents produce a claim. A blind check either refutes it, sending it back to its thread with the reason, or lets it through to the delta, which the researcher reads." width="100%">
</p>

Three principles make up the whole method.

### 1. A result is a claim, not a report

A report explains itself, and a good explanation is hard to check. A claim is built
to be checked. It has four parts, and all four are required.

<p align="center">
  <img src="assets/fig-claim.png" alt="A report is a page of fluent text. A claim has four parts: an assertion, the evidence, the scope, and its weakest point." width="100%">
</p>

### 2. The checker is blind

A reviewer who reads the author's reasoning ends up judging the argument. Loom's
checker never sees it. It gets the claim and the raw evidence, and one job: try to
break the claim. A claim passes only if the attempts that failed are written down.

<p align="center">
  <img src="assets/fig-blind.png" alt="The author has reasoning, notes, the claim, the evidence, the project and their name. Only the claim and the evidence pass through to the checker." width="100%">
</p>

### 3. You read only what survived

Claims that fail go back to the agent that made them, with the reason. You are not
interrupted. What you read is the *delta*: one page of what has survived since you
last looked, each result with its evidence and the attacks it withstood.

<p align="center">
  <img src="assets/delta-view.png" alt="A Loom delta page: one surviving claim, where it holds, its weakest point, and the four attacks that failed to break it." width="680">
</p>

## How to use it

**1. Install the skill** for the agent you use. Python 3.11 or newer; nothing else.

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

To install it for a single project instead, copy [`skills/loom`](skills/loom) to
`.agents/skills/loom` in that project (read by Codex, Antigravity and Grok Build) or
to `.claude/skills/loom` (Claude Code). Claude Code users can also install it as a
plugin: `claude plugin marketplace add haoranlustat/loom`, then
`claude plugin install loom@loomlab`.

**2. Create one shared store** in the folder your research lives in. The installer
prints an `alias` line that gives the tool a short name; with that in place:

```bash
loom init
```

**3. Tell your agents**, once, in their standing instructions:

> Report every result through Loom. Until a claim has survived a blind check, do not
> call it a finding.

From here the agents do the work themselves: they write claims, hand them to a fresh
agent for the blind check, and revise what gets refuted.

**4. Read the delta** whenever you like.

```bash
loom delta        # what survived since you last looked
loom ack          # mark it as read
```

To watch one claim go through the whole process, run the
[worked example](examples/quickstart). The full method, as your agents read it, is
in [`SKILL.md`](skills/loom/SKILL.md).

[MIT](LICENSE)
