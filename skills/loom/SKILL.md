---
name: loom
description: Loom is a method for multi-agent research built on three principles. A result is a claim, not a report; the checker is blind; the researcher reads only the delta. Use this skill whenever you are about to report an experimental or analytical result to a researcher or to other agents, are asked to check, verify, review or falsify a result, need to tell a researcher what several agents or research threads have established, or the user mentions Loom, claims, verdicts, a falsifier, a delta, research threads, or asks "what did my agents find". Use it even if the user only says "report your results" or "double-check that number" in a project that has a .loom folder or a LOOM_HOME variable.
---

# Loom

One researcher cannot read ten agents. Every agent ends with a confident paragraph,
and checking a paragraph costs as much as redoing the work. Loom does not manage how
agents work. It fixes what a result must look like before a human is asked to
believe it.

## Three principles

**1. A result is a claim, not a report.**
A claim is one sentence that could be proven wrong, plus three things that make it
checkable: the raw *evidence* under it, the *scope* it was observed in, and its
*weakest point*, the most likely way it is wrong. Leave one out and it is not a weak
claim; it is not a claim.

**2. The checker is blind.**
Whoever tests a claim sees the claim and its evidence, and nothing else: not the
author, not the project, not the reasoning. An explanation is persuasive, and a
checker who has read it is judging an argument instead of the evidence. The checker
has one job, to break the claim, and a claim survives only when the attempts that
failed are written down.

**3. The researcher reads only the delta.**
What reaches the human is what survived since they last looked, each statement tied
to its evidence. Refuted claims go back to the thread that made them. Nobody
summarises in between; every paraphrase is a chance to change what was claimed.

When a situation is not covered below, decide from these three.

## The loop

`scripts/loom.py` (in this skill's folder; Python 3.11+, no dependencies) holds the
records and enforces what can be enforced mechanically. All threads share one store:
run `loom init` once in the research root and set `LOOM_HOME` to that folder.

```
loom assert claim.toml    →    loom blind C-0001    →    loom verdict verdict.toml    →    loom delta
     author                    fresh context               the falsifier                the researcher
```

### Assert

```toml
thread = "sparse-attn"
assertion = "The fine-tuned model reaches 84.12% accuracy, 0.30 points above the base model (83.82%)."
scope = "Dev split, 3 seeds, default learning rate."
weakest_point = "Three seeds may not separate a 0.30 point gap from seed noise."
narrative = "Optional. Anything else you want on record. The falsifier never sees it."

[[evidence]]                 # files the experiment wrote, not notes you wrote about them
path = "runs/eval.json"
lines = "3-9"                # optional: the part that matters
quote = '"accuracy": 0.8412' # optional: text that must be there

[[derived]]                  # any number you computed rather than read
value = "0.30"
from = "84.12 - 83.82"
```

`loom assert` refuses the claim if a slot is missing, a quote is not in the evidence,
a decimal or percentage in the assertion appears in no evidence, or the arithmetic is
wrong. When it refuses, fix the claim or the citation; do not reword until it passes.
On success the evidence is frozen and the claim is *asserted*. Say exactly that. It
is not a result yet.

Keep the assertion inside the scope. "Robust", "general" and "across tasks" are
claims too, and need runs behind them.

### Falsify

`loom blind C-0001` prints the packet: assertion, scope, weakest point, frozen
evidence. Give it to a context that has seen nothing else about the work. In Claude
Code, Codex, Antigravity or Grok Build that means a new subagent, or a new session,
whose entire prompt is the packet. Add no background. If you
wrote the claim or have read its thread, you are not blind: do not judge it, and say
that it still needs a falsifier.

If you are the one holding a packet: recompute every number, attack the declared
weakest point first, then compare the assertion with what the evidence shows was
actually run. Return one of two verdicts.

```toml
claim = "C-0001"
outcome = "refuted"

[[counter]]
cites = "E1"
quote = '"seeds": [0]'
argument = "The assertion says three seeds. The configuration in E1 lists one."
```

```toml
claim = "C-0001"
outcome = "survived"

[[attack]]                   # at least three; the first aimed at the weakest point
tried = "Compared the gap with the per-seed spread in E2."
found = "Per-seed gaps are 0.28, 0.31 and 0.31 points; all have the same sign."
```

One quoted contradiction refutes. Do not repair the claim, and do not soften what you
found; a trivial error is still an error. Surviving takes three attacks on record,
each with what you saw. "Looks consistent" is not a finding.

A refuted claim returns to its author (`loom delta --thread NAME` shows why). The
honest responses are to fix the work or to narrow the claim, then assert again. Three
refutations in a row and the thread is shown to the researcher as stuck, which
usually means the question is wrong, not the wording.

### Delta

`loom delta` (or `loom delta --html delta.html`) shows what survived since the last
`loom ack`, and any stuck thread. Hand it to the researcher as it is. You may point
at what matters first; do not retell it. Run `loom ack` only when they say they have
read it.
