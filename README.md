<p align="center">
  <img src="assets/loom-hero.svg" alt="Loom: ten coloured threads hang from a beam; at the falsify bar three are cut, and the seven that pass are woven into cloth." width="100%">
</p>

# Loom: One Researcher, Ten Agent Research Threads

[![CI](https://github.com/haoranlustat/loom/actions/workflows/ci.yml/badge.svg)](https://github.com/haoranlustat/loom/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2f3e7a.svg)](LICENSE)

## What is Loom?

Suppose you start ten AI agents on ten research questions before lunch. By evening
you have ten reports. Each is fluent, confident and plausible, and you cannot tell
which ones are right without redoing the work. Running the agents was easy. Reading
them is what breaks.

Loom is a method for that moment. It does not run experiments, schedule jobs, or
care which framework your agents use. It governs one thing: **what a result has to
look like before it is allowed to reach you.**

Under Loom, an agent does not write a report. It asserts a *claim*: one sentence that
could be proven wrong, tied to the raw evidence. A second agent, shown only the claim
and the evidence, tries to break it. What it fails to break is what you read.

Loom ships as an [agent skill](skills/loom/SKILL.md), a page of instructions your
agents follow, plus a [single-file tool](skills/loom/scripts/loom.py) that keeps the
records and refuses malformed ones.

### The picture

The drawing at the top is the whole method.

- **The threads** are your research lines, one per agent. They run on their own.
- **The bar they pass through** is falsification. Every claim has to get through it,
  and some are cut there.
- **The cloth** is what survived. You do not watch the threads. You look at the cloth.

## Three principles

**1. A result is a claim, not a report.**
One sentence that could be proven wrong, with the raw *evidence* under it, the
*scope* it was observed in, and its *weakest point*: the most likely way it is wrong.
Leave one out and it is not a weak claim. It is not a claim.

**2. The checker is blind.**
Whoever tests a claim sees the claim and its evidence, and nothing else: no author,
no project, no reasoning. Its one job is to break the claim. A claim survives only
when the attacks that failed are written down.

**3. The researcher reads only the delta.**
You see what survived since you last looked, each statement tied to its evidence.
Refuted claims go back to their thread. Nobody summarises in between.

### Why blind?

The usual design gives one agent the role of reviewer and tells it to be strict. But
that reviewer reads the author's explanation before it judges, and an explanation is
persuasive. It ends up evaluating an argument instead of the evidence, and "looks
good to me" costs it nothing.

Loom's falsifier is not told to be strict. It is given nothing to agree with, and it
cannot pass a claim without recording what it tried.

## How a result travels

| Step | Who | What happens |
|---|---|---|
| **Assert** | the agent that did the work | Writes the claim as a small file. The tool checks that every part is there, that each quote really is in the evidence, and that the numbers add up. Then it freezes a copy of the evidence. |
| **Blind** | anyone | The tool prints a packet: the claim and the frozen evidence. The author's notes, name and project are left out. |
| **Verdict** | a fresh agent that has seen only the packet | *Refuted*, with a quote from the evidence that contradicts the claim. Or *survived*, with at least three attacks that were tried and failed. |
| **Delta** | you | One page: what survived since you last looked. A thread refuted three times in a row is flagged as stuck. |

A claim is a few lines of TOML:

```toml
thread = "centroid-baseline"
assertion = "On class-balanced data, nearest-centroid reaches 84.25% mean test accuracy over 5 seeds, 33.80 points above the majority-class baseline (50.45%)."
scope = "Two Gaussian blobs in 2D, separation 1.5, class balance 0.5, seeds 0-4."
weakest_point = "Five seeds is a small sample: one unlucky seed near the baseline would make the mean margin misleading."
narrative = "Anything else you want on record. The falsifier never sees this."

[[evidence]]                       # a file the experiment wrote
path = "results/metrics.json"
lines = "42-46"
quote = '"centroid_mean": 0.8425'

[[derived]]                        # a number you computed; the tool recomputes it
value = "33.80"
from = "84.25 - 50.45"
```

## One claim's life

Output from [`examples/quickstart`](examples/quickstart), which replays with one
command. (Its two verdicts are written by hand so that it runs offline.)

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
attacks fail. Now it reaches you. The coloured line is the thread; each bar across
it is one attack that failed.

<p align="center">
  <img src="assets/delta-view.png" alt="The Loom delta: one surviving claim, where it holds, its weakest point, and the four attacks that failed to break it." width="720">
</p>

## Use it

Python 3.11+, no dependencies.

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
loom assert claim.toml       # author: check the claim, freeze the evidence, file it
loom blind C-0001            # print the blind packet for a fresh context
loom verdict verdict.toml    # falsifier: refuted with a quote, or survived with 3 failed attacks
loom delta                   # you: what survived since the last ack (--html for a page)
loom ack                     # you: read it
```

To see it run: `git clone https://github.com/haoranlustat/loom && ./loom/examples/quickstart/run.sh`

## Questions

**Do I need ten agents?**
No. The method is the same for one thread or twenty. Ten is where reading everything
yourself stops being possible.

**Which agents does it work with?**
Any agent that can read a Markdown file and run a Python script. Loom never talks to
a model; it only reads and writes files in a `.loom/` folder.

**Who is the falsifier?**
Any model in a fresh context: a new subagent, a new session, or a different model
altogether. What matters is that it has seen the packet and nothing else.

**What does "survived" mean?**
That specific attacks were tried and failed, and that they are on record for you to
read. It is evidence with its history attached.

**Is Loom an agent framework?**
No. It starts no agents and schedules nothing. It is the layer above that: the form
results arrive in.

[MIT](LICENSE)
