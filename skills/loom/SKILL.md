---
name: loom
description: Loom is a protocol for multi-agent research in which agents report results as typed, evidence-anchored claims, a blind falsifier tries to break each claim before a human sees it, and the researcher reads one delta view of what survived. Use this skill whenever you are about to report an experimental or analytical result to a researcher or to other agents, are asked to check, verify, review or falsify a result, need to summarise what several agents or research threads have established, or the user mentions Loom, claims, verdicts, a falsifier, blind review of results, a delta view, research threads, or asks "what did my agents find". Use it even if the user only says "report your results" or "double-check that number" in a project that has a .loom folder or a LOOM_HOME variable.
---

# Loom

Loom is a small language that research agents speak to each other and to the one
researcher supervising them. It does not run experiments, schedule jobs, or care how
any agent does its work. It governs one thing: what a result has to look like before
it is allowed to reach a human.

Three operations make up the whole protocol:

1. **Assert.** A result is written as a *claim*: one falsifiable sentence, the raw
   evidence it rests on, the conditions it holds under, and the most likely way it is
   wrong. A tool type-checks the claim and refuses it if a slot is missing, a quote is
   not in the evidence, or a number does not add up.
2. **Falsify.** A second agent receives a *blind packet*: the assertion and the frozen
   evidence, and nothing else. No author, no project, no reasoning. Its only job is to
   break the claim. The claim becomes `refuted` (with counter-evidence) or `survived`
   (with a record of the attacks that failed).
3. **Read the delta.** The researcher sees only what survived since they last looked,
   plus anything that genuinely needs a decision. Refuted claims go back to their
   thread, not to the researcher.

Why it is built this way: agents that review each other in conversation tend to agree
with each other. The author's explanation is persuasive, the reviewer is polite, and
a wrong number travels upward wrapped in two layers of confident prose. Loom removes
the conversation. The falsifier cannot be persuaded by reasoning it never sees, and
it cannot pass a claim without writing down what it tried.

## Setup

The tool is `scripts/loom.py` in this skill's folder (the folder that holds this
file). It needs Python 3.11 or newer and nothing else. Define a shorthand once per
shell and use it for every command below:

```bash
loom() { python3 "/absolute/path/to/this/skill/scripts/loom.py" "$@"; }
```

All threads share one store, a `.loom/` folder. Look for it before creating one:
check `$LOOM_HOME`, then the current directory and its parents. If there is none, ask
the researcher where it should live, then:

```bash
cd /path/to/shared/research/root && loom init
export LOOM_HOME=/path/to/shared/research/root   # every thread needs this
```

## Which operation are you doing?

| Situation | Do this |
|---|---|
| You have a result to report | [Assert a claim](#assert-a-claim) |
| You were asked to check, verify, or falsify; or `loom pending` lists claims | [Falsify](#falsify-a-claim) |
| You were handed a "Blind falsification packet" | You are the falsifier. Go to [Inside the packet](#inside-the-packet) |
| One of your claims was refuted | [Revise](#revise-after-a-refutation) |
| The researcher asks what is new, or what their agents found | [Show the delta](#show-the-delta) |
| You need a decision only the researcher can make | `loom flag <thread> "the decision, in one sentence"` |

## Assert a claim

A claim is the report. Do not also summarise the result in chat as if it were
established; until it survives, it is only asserted.

1. Copy `assets/claim.toml` next to your results and fill it in. Evidence paths are
   relative to the directory you run `loom` from. Keep the `[[evidence]]` and
   `[[derived]]` tables at the end of the file; in TOML, a plain key written below a
   table belongs to that table.
2. Run `loom check draft.toml`. Fix what it rejects. The codes are listed in
   `references/protocol.md`.
3. Run `loom assert draft.toml --by <your-name>`. The tool freezes a copy of every
   evidence slice, so later edits to your files cannot change what was claimed.
4. Tell the researcher the claim id and that it is awaiting falsification. Do not
   call it a finding yet.

What each slot is for:

- **`assertion`**: one sentence a stranger could prove wrong. Put the numbers in it.
  One claim per file; if you wrote "and", consider whether it is two claims.
- **`[[evidence]]`**: files the experiment actually produced: logs, metric dumps,
  tables. Point at the lines that matter with `lines = "a-b"` and pin the key value
  with `quote`. Never paste numbers into a new file just to cite it; that is
  transcription, and transcription is where errors enter.
- **`[[derived]]`**: any number in the assertion that you computed (a difference, a
  ratio, a mean) goes here with its arithmetic, for example `value = "0.30"`,
  `from = "84.12 - 83.82"`. The tool recomputes it. Every decimal or percentage in the
  assertion must appear in the evidence or be derived this way.
- **`scope`**: the conditions under which you saw this: data, seeds, settings. A claim
  is refuted as overreach when its assertion is wider than its scope, so write the
  scope honestly and keep the assertion inside it.
- **`weakest_point`**: the most likely way you are wrong. This is not a confession; it
  is the first thing the falsifier will test, and a claim that survives an attack on
  its declared weak point is worth more than one that was never pressed there.
  "None" is rejected.
- **`narrative`** (optional): anything else you want on record. The researcher can
  read it. The falsifier never does.

When a rejection feels unfair, resist the urge to reword the claim until it passes.
A rejected figure usually means the figure is not in the evidence you cited: cite the
file that has it, or drop the figure. `references/writing-claims.md` has worked
examples, including null results and qualitative claims.

## Falsify a claim

Falsification only means something if the falsifier is blind. That is a property of
the context, not of your intentions: if you have seen the author's reasoning, you
cannot unsee it.

```bash
loom pending                 # claims waiting for a falsifier
loom blind C-0007 -o packet.md
```

Then hand `packet.md` to a context that has seen nothing else about this work:

- **With subagents:** start a fresh subagent whose entire prompt is the packet text.
  Add nothing: no project background, no "the author thinks", no hint about the
  expected outcome.
- **Without subagents:** start a separate session, for example
  `claude -p "$(cat packet.md)"`, or ask the researcher to open one.
- **If you wrote the claim, or have read its thread's notes,** you are not eligible.
  Do not self-certify. Leave the claim `asserted` and say that it needs a falsifier.

The falsifier returns a verdict as TOML. File it with
`loom verdict verdict.toml --by <falsifier-name>`. If the tool rejects the verdict,
give the rejection text back to the same falsifier and let it fix its own verdict;
do not edit a verdict on its behalf.

### Inside the packet

If you are the one holding a packet, your objective is narrow: find a concrete reason
the claim is false, unsupported by this evidence, or broader than this evidence
allows. Work from the evidence outward.

1. Recompute every number in the assertion from the evidence slices.
2. Go after the declared weakest point first. At least one of your attacks must set
   `target = "weakest_point"`.
3. Compare the assertion with the scope and with any configuration in the evidence.
   Anything the assertion says that the runs did not cover is `overreach`.
4. Look for what is missing: a baseline run under different settings, one seed
   reported as if it were many, a metric that changed name between files.

Then write the verdict (`assets/verdict.toml` is the template):

- **Refuted:** one or more `[[counter]]` entries. Each names a `kind`, quotes the
  evidence it rests on (`cites = "E2"`, `quote = "..."`), and states the
  contradiction plainly. You may bring new evidence with `path`.
- **Survived:** at least three `[[attack]]` entries with distinct angles, each saying
  what you tried and what you found, with numbers. Surviving is not a compliment; it
  is a record that specific attacks failed.

Do not repair the claim, suggest follow-ups, or soften a contradiction. If you found
one, the outcome is `refuted`, even if the fix looks trivial. The author will fix it.
`references/falsifying.md` is a catalogue of attack angles with examples.

## Revise after a refutation

```bash
loom inbox <thread>          # refutations of this thread's claims, plus directives
```

A refutation is information, not an argument to win. Either fix the work or narrow
the claim until it says only what the evidence shows, then assert a new claim with
`supersedes = "C-0007"`. The next falsifier is shown the earlier refutation and will
check that you answered it. Do not reply to the falsifier in `narrative`; it will
never be read by one.

After three refutations in one line of work, Loom reports the thread as *stuck* and
the researcher decides whether to continue. That is the system working: three failed
revisions usually mean the question is wrong, not the wording.

## Show the delta

```bash
loom delta                   # Markdown, for the terminal or a chat reply
loom delta --html delta.html # a self-contained page with evidence drill-down
```

Give the researcher the delta as it is. Do not rewrite it into your own summary:
every layer of paraphrase between the evidence and the reader is a chance to change
what was claimed, and the delta already links each statement to its frozen evidence.
You may add one or two sentences pointing at what needs their attention first.

The delta has three parts: **Survived** (new since the last ack), **Needs you**
(conflicts between surviving claims, stuck threads, flags), and **In flight** (counts
only). Run `loom ack` only after the researcher says they have read it; acking moves
the cursor, and the next delta starts from there.

When the researcher responds, record it rather than relaying it by hand:

```bash
loom direct <thread> "Drop the imbalance question; sweep separation instead."
loom direct <thread> "Stop at 1.5." --closes F-0003     # answers a flag
loom resolve C-0012 --uphold        # or --retract, to settle a conflict
loom resolve C-0009 --continue      # or --retract, to settle a stuck thread
```

`loom show <id>` prints one claim's full record, including the narrative and the
verdict, for when the researcher wants to see exactly what happened.

## Things that defeat the protocol

- **Adding context to a blind packet.** Even a friendly "this is from the attention
  project" gives the falsifier a story to agree with.
- **Reporting an asserted claim as a result.** Say "asserted, awaiting falsification".
- **Editing evidence files after asserting.** The frozen copy is what counts; changing
  the source only makes your own files disagree with the record.
- **Falsifying your own claim,** or a claim whose thread you have been reading.
- **Rubber-stamp survival.** Three attacks that each say "looks right" will pass the
  type-check and fail the researcher. Attacks need numbers.

## Reference files

- `references/protocol.md`: the full grammar of claims and verdicts, every state and
  transition, every rejection code, the store layout, and configuration. Read it when
  a rejection is unclear or you need a field not covered above.
- `references/writing-claims.md`: how to write claims that are worth falsifying, with
  good and bad examples. Read it before your first claim in a project.
- `references/falsifying.md`: the falsifier's catalogue of attack angles. Read it
  whenever you hold a packet.
- `assets/claim.toml`, `assets/verdict.toml`: templates to copy.
