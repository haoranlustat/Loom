# Design notes

Why Loom is a language and not a team.

## The problem is reading, not running

One researcher can start ten agents on ten questions before lunch. Compute is not
the constraint, and neither is the agents' ability to do the work. The constraint is
that every agent finishes with a report, and a report from a language model is fluent
whether or not it is right. To trust it you have to check it, and checking ten
reports costs about as much as doing the work yourself.

So the useful question is not "how do I coordinate ten agents?" It is "what would a
result have to look like for me to believe it without redoing it?"

## The design we did not ship

The first sketch was a small organisation:

- **Workers** run the research threads and send messages using five verbs:
  `PROPOSE`, `REPORT`, `CHALLENGE`, `ESCALATE`, `DIRECT`.
- A **Reviewer** intercepts every `REPORT`, checks it, and either challenges it or
  stamps it verified.
- A **Chief of Staff** condenses everything verified into a briefing.

It would probably work, some of the time. But it has the smell of role-play, and the
smell points at real defects:

1. **The rigor lives in a prompt.** The Reviewer is rigorous because it was told to
   be. Nothing in the structure makes approval harder than refusal.
2. **The Reviewer reads the author's account.** A report explains itself. By the time
   a reviewer has read why the author believes the result, it is evaluating an
   argument, and models are very good at finding arguments agreeable.
3. **The same model wears every hat.** Three personas are three samples from one
   distribution, sharing its blind spots and its politeness.
4. **The briefing is a second-hand account.** Each paraphrase between the evidence
   and the reader is a place for a qualifier to fall off.

## What replaced it

Each defect is answered by a mechanism rather than an instruction.

| Defect | Mechanism |
|---|---|
| Rigor lives in a prompt | **A grammar.** Results are typed records. A claim without evidence, scope and a declared weak point is not a weak claim; it is not a claim, and the tool will not file it. |
| Reviewer reads the author's account | **Information isolation.** The falsifier's input is generated from the claim record and contains only the assertion and frozen evidence. There is no field the author can use to explain. |
| Approval is cheap | **Asymmetric cost.** One quoted counter refutes. Survival needs several distinct attacks on record, one of them aimed where the author said the claim was thinnest. |
| Second-hand briefing | **A derived view.** The delta is rendered from immutable records. No model writes prose between the evidence and the reader. |

What happened to the five verbs:

- `REPORT` became the **claim**.
- `CHALLENGE` became a **refuting verdict**.
- `ESCALATE` mostly disappeared into derived state: a thread refuted three times is
  *stuck*, two surviving claims that contradict are in *conflict*, and both show up
  in the delta without anyone deciding to escalate. `loom flag` remains for genuine
  questions.
- `DIRECT` is still `loom direct`.
- `PROPOSE` was dropped. Plans are not results, and Loom takes no position on how
  work gets done.

## Decisions, and what they cost

**The falsifier sees the declared weakest point.** This looks like it breaks
blindness. It does not: a weak point is an attack hint, not a defence. The author is
the person best placed to know where the claim is thin, and making them say so turns
their private doubt into the falsifier's first test.

**The falsifier sees the previous refutation of a revised claim.** Otherwise a thread
could resubmit a refuted claim in new words until a lenient sample let it through.
The predecessor's counters are prior falsifier output, not author narrative.

**Evidence is frozen at assertion time.** A claim about a file that later changes
would be a claim about nothing. Freezing also means the falsifier needs no access to
the thread's working directory, which is what makes isolation practical.

**Only decimals and percentages are checked for grounding.** Checking every integer
would reject "5 seeds" and "layer 12". Checking none would miss the most common
reporting error there is. The line is crude; it is also cheap, deterministic, and
rarely wrong in the direction that matters.

**The narrative field exists.** Authors want to explain. Without a place for that,
the explanation leaks into the assertion. The narrative is stored, shown to the
researcher on request, and withheld from the falsifier.

**One verdict per claim.** Several independent falsifiers per claim would be
stronger, and it is the obvious extension. Version 0.1 keeps one so that every state
has a single unambiguous cause.

**Drafts are TOML, records are JSON.** Models write TOML reliably, it handles
multi-line prose, and Python reads it from the standard library. Records are JSON
because the tool writes them and nobody should hand-edit them.

**No daemon, no database.** The store is a folder. State is recomputed from files on
every command. Ten agents filing at once are handled with exclusive file creation
and an append-only log. If something goes wrong you can read the store with `cat`.

## What Loom does not do

- Start, schedule, monitor or restart agents.
- Allocate compute.
- Decide what research to do.
- Guarantee that a surviving claim is true.

The last one deserves emphasis. Survival is evidence about a claim, with its
provenance attached: these attacks, on this evidence, by a context that had no reason
to agree. That is a great deal more than a confident paragraph. It is still not
proof.

## Open questions

These are the things most worth learning from real use.

- **How often does a blind falsifier catch a planted error?** The natural experiment
  is canary claims: assert some that are known to be false and measure the catch
  rate. Nothing in this repository reports such a number yet.
- **Does a different model make a better falsifier than the same model in a fresh
  context?** Isolation removes the author's narrative. It does not remove shared
  blind spots.
- **How many falsifiers per claim, and what to do when they disagree?**
- **Where is the type-checker's false-positive rate too high?** A check that makes
  authors distort correct claims to pass is worse than no check.

## The metaphor, briefly

A loom holds many threads under tension and passes a shuttle across them; what comes
off the far side is cloth. The threads are the research lines. The reed, the comb
every thread must pass through, is falsification. The cloth is what survived. The
researcher does not watch the threads. They look at the cloth.
