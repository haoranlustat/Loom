<p align="center">
  <img src="assets/loom-hero.svg" alt="Loom: ten coloured threads hang from a beam; at the falsify bar three are cut, and the seven that pass are woven into cloth." width="100%">
</p>

# Loom: One Researcher, Ten Agent Research Threads

[![CI](https://github.com/haoranlustat/loom/actions/workflows/ci.yml/badge.svg)](https://github.com/haoranlustat/loom/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-1f7a5a.svg)](LICENSE)

Running ten research agents is easy. Reading them is what breaks. Each one hands you
a confident paragraph, and checking a paragraph costs as much as redoing the work.

Loom is a method, packaged as an [agent skill](skills/loom/SKILL.md), for what a
result must look like before it is allowed to reach you. It does not run
experiments or schedule anything. It rests on three principles.

## Three principles

**1. A result is a claim, not a report.**
One sentence that could be proven wrong, with the raw evidence under it, the scope
it was observed in, and its weakest point. Leave one out and it is not a claim.

**2. The checker is blind.**
Whoever tests a claim sees the claim and its evidence, and nothing else: no author,
no project, no reasoning. Its one job is to break the claim. A claim survives only
when the attacks that failed are written down.

**3. The researcher reads only the delta.**
You see what survived since you last looked, each statement tied to its evidence.
Refuted claims go back to their thread. Nobody summarises in between.

There are no personas here. A "strict reviewer" is strict because a prompt says so,
and it has read the author's explanation before it judges. Loom's falsifier is not
told to be strict. It is given nothing to agree with.

## One claim's life

Output from [`examples/quickstart`](examples/quickstart), which replays with one
command.

**A slip never gets in.** The tool recomputes the arithmetic and refuses the claim:

```console
$ loom assert claims/01-wrong-arithmetic.toml
claims/01-wrong-arithmetic.toml: REJECTED
  - derived #1: 35.8 = 84.25 - 50.45 is wrong; it evaluates to 33.80
  - 35.8 is in the assertion but in no evidence slice and no [[derived]] entry
Nothing was filed.
```

**An overreach is caught by someone who cannot be talked out of it.** The fixed claim
adds that the result is "robust to class imbalance". The author has an argument for
that. The falsifier never sees the argument; it sees the evidence:

```toml
[[counter]]
cites = "E2"
quote = '"class_balance": 0.5'
argument = """
The assertion says the margin is robust to class imbalance, but the run configuration
shows a single class balance of 0.5. No imbalanced condition was run.
"""
```

The claim goes back to its thread. You are not interrupted.

**You read the delta.** The thread narrows the claim to what it measured. Four
attacks fail. Now it reaches you:

<p align="center">
  <img src="assets/delta-view.png" alt="The Loom delta view: one survived claim with its scope, its declared weak point, and the four attacks that failed." width="720">
</p>

## Use it

Python 3.11+, no dependencies. The whole tool is
[one file](skills/loom/scripts/loom.py).

```bash
# as a Claude Code plugin
claude plugin marketplace add haoranlustat/loom
claude plugin install loom@loomlab

# or for any agent: copy skills/loom into its skills folder,
# or just point it at skills/loom/SKILL.md
```

Six commands:

```bash
loom init                    # once, in the research root shared by all threads
loom assert claim.toml       # author: type-check, freeze the evidence, file the claim
loom blind C-0001            # print the blind packet for a fresh context
loom verdict verdict.toml    # falsifier: refuted with a quoted counter, or survived with 3 failed attacks
loom delta                   # researcher: what survived since the last ack (--html for a page)
loom ack                     # researcher: read it
```

To see it run: `git clone https://github.com/haoranlustat/loom && ./loom/examples/quickstart/run.sh`

## Limits

- **New and unmeasured.** Version 0.1, with tests and one worked example. Nothing
  here reports how often a blind falsifier catches a real error. "Ten threads" is the
  design target, not a benchmark.
- **Blindness depends on how you launch the falsifier.** Loom builds a packet with
  nothing in it but the claim and its evidence. Starting a fresh context is up to you.
- **Survived is not the same as true.** It means specific attacks failed, and you can
  read which ones.
- **The example's verdicts are written by hand** so it replays offline. In real use a
  model writes them from the blind packet.

[MIT](LICENSE)
