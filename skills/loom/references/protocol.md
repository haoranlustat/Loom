# The Loom protocol

This is the full specification. `SKILL.md` covers day-to-day use; come here when a
rejection is unclear, or you need the exact grammar.

## Contents

1. [Records](#records): claim, verdict, directive, flag
2. [States](#states)
3. [Rejection codes](#rejection-codes)
4. [Figures and arithmetic](#figures-and-arithmetic)
5. [The blind packet](#the-blind-packet)
6. [The delta view](#the-delta-view)
7. [Store layout and configuration](#store-layout-and-configuration)
8. [Invariants](#invariants)

## Records

Agents author two kinds of record, both as TOML drafts. The tool validates a draft
and, if it is well-formed, files an immutable JSON record in the store. Drafts are
never edited in place after filing; a correction is a new record.

### Claim

| Field | Required | Meaning |
|---|---|---|
| `thread` | yes | Slug of the research thread (letters, digits, `.`, `_`, `-`). |
| `assertion` | yes | One falsifiable sentence, at most 600 characters. |
| `scope` | yes | Conditions under which the assertion was observed. At least 20 characters. |
| `weakest_point` | yes | The most likely way the assertion is wrong. At least 20 characters; "none" and similar are rejected. |
| `[[evidence]]` | yes, one or more | See below. Numbered `E1`, `E2`, ... in file order. |
| `[[derived]]` | when the assertion has computed figures | `value` and `from` (plain arithmetic over evidence numbers). |
| `constants` | no | List of literals in the assertion that are not measurements, e.g. `["0.05"]` for a significance threshold. |
| `supersedes` | no | Id of the refuted claim this one revises. |
| `narrative` | no | Free text. Stored, shown by `loom show`, withheld from the blind packet. |
| `by` | no | Author label. Usually given as `--by` instead. Withheld from the blind packet. |

Evidence entry:

| Field | Required | Meaning |
|---|---|---|
| `path` | yes | File, relative to the directory `loom` runs in (or `--root`). |
| `lines` | for files over 64 KB | Inclusive 1-based range, `"12-40"`. Without it the whole file is the slice. |
| `quote` | no, encouraged | Text that must appear verbatim in the slice (whitespace-insensitive). |
| `label` | no | A neutral description of at most 80 characters, e.g. "eval log, seed 0". |

On `loom assert`, each slice is copied into the store with the SHA-256 of the full
source file. The frozen copy is what the falsifier and the researcher see.

### Verdict

| Field | Required | Meaning |
|---|---|---|
| `claim` | yes | Id of an `asserted` claim. |
| `outcome` | yes | `"refuted"` or `"survived"`. |
| `[[counter]]` | if refuted, one or more | See below. Not allowed when the outcome is `survived`. |
| `[[attack]]` | if survived, `min_attacks` or more | See below. Allowed, and useful, on refutations too. |
| `note` | no | Free text. |
| `by` | no | Falsifier label; may not equal the claim's author. |

Counter entry:

| Field | Meaning |
|---|---|
| `kind` | `numeric_mismatch`, `evidence_mismatch`, `overreach`, `missing_control`, `counterexample`, or `conflict`. |
| `argument` | The contradiction in plain terms. At least 40 characters. |
| `cites` + `quote` | An evidence id from the packet and text copied from it. The quote is checked. Required for `numeric_mismatch`, `evidence_mismatch` and `counterexample` unless `path` is given. |
| `path` (+ `lines`, `quote`) | New evidence the falsifier produced. Frozen like claim evidence. |
| `conflicts_with` | For `kind = "conflict"`: the id of a `survived` claim that cannot hold together with this one. |

Counter kinds:

- **numeric_mismatch**: a figure in the assertion disagrees with the evidence.
- **evidence_mismatch**: the evidence is about something other than what the
  assertion says (wrong split, wrong model, wrong metric).
- **overreach**: the assertion is wider than the scope or than what the runs covered.
- **missing_control**: the comparison lacks a baseline or condition needed to mean
  what the assertion says it means.
- **counterexample**: the falsifier found or produced a case where the assertion
  fails.
- **conflict**: the assertion contradicts a claim that already survived.

Attack entry: `angle` (short label, distinct per attack), `tried`, `found` (each at
least 20 characters), and optionally `target = "weakest_point"`. A surviving verdict
needs at least one attack with that target.

### Directive and flag

These are one-line records created from the command line, not drafts.

- `loom direct <thread> "text" [--closes F-0001]`: the researcher steers a thread.
  Use `*` as the thread to address all of them. Agents read directives with
  `loom inbox <thread>`.
- `loom flag <thread> "text"`: an agent asks the researcher for a decision. Flags
  stay in the delta until a directive closes them.

## States

A claim's state is derived from the records in the store. Nothing sets it directly.

```
                 loom verdict (refuted)
   asserted ─────────────────────────────▶ refuted ──▶ (revised by a new claim
      │                                                  with supersedes = this id)
      │  loom verdict (survived)
      └─────────────────────────────────▶ survived
                                              │
      a later verdict names it in             │
      conflicts_with                          ▼
                                           conflict ──▶ survived   (loom resolve --uphold)
                                                    └─▶ retracted  (loom resolve --retract)
```

- **asserted**: filed, waiting for a falsifier. Not a result.
- **refuted**: a counter held. Terminal for this claim; the thread may file a
  successor with `supersedes`.
- **survived**: a falsifier tried and failed. Appears in the next delta.
- **conflict**: a verdict of kind `conflict` links this claim with another. Both
  claims wait for the researcher.
- **retracted**: withdrawn by the researcher.

Two conditions are reported per thread rather than per claim:

- **stuck**: a lineage (a claim and its successors) has `max_rounds` refutations and
  nothing that survived. `loom resolve <latest-id> --continue` grants another
  `max_rounds`; `--retract` ends the line.
- **flagged**: an open flag exists.

## Rejection codes

A rejected draft files nothing. Exit status is 1 and each problem is listed.

| Code | Draft | Meaning |
|---|---|---|
| L001 | claim | A required slot is missing or empty, or `thread` is not a slug. |
| L002 | claim | `scope` or `weakest_point` is too thin or a dodge. |
| L003 | claim | An evidence file does not exist. |
| L004 | claim | `lines` is malformed or out of range, or was used on a binary file. |
| L005 | claim | `quote` does not appear in the slice. |
| L006 | claim | The evidence file is over the size limit and has no `lines`. |
| L007 | claim | A decimal or percentage in the assertion is in no evidence slice and no `[[derived]]` entry. |
| L008 | claim | A `[[derived]]` entry is malformed or its arithmetic is wrong. |
| L009 | claim | A decimal operand in `from` is in no evidence slice. |
| L010 | claim | `supersedes` names an unknown claim or one that is not refuted. |
| L011 | claim | The assertion is longer than 600 characters. |
| L012 | claim | Unknown field (usually a typo). |
| V001 | verdict | Unknown claim, or the claim is not `asserted` (it may already have a verdict). |
| V002 | verdict | `outcome` is not `refuted` or `survived`. |
| V003 | verdict | A refutation without a usable counter: missing, wrong `kind`, thin `argument`, no evidence pointer, or a bad `conflicts_with`. |
| V004 | verdict | A counter cites evidence that is not in the packet, or its quote is not in that evidence. |
| V005 | verdict | Survival without enough distinct attacks, without one aimed at the weakest point, or with empty `tried` / `found`. |
| V006 | verdict | Outcome is `survived` but a counter is present. |
| V007 | verdict | The falsifier is the claim's author. |
| V012 | verdict | Unknown field. |

## Figures and arithmetic

The type-checker treats every decimal (`0.84`, `33.80`) and every percentage (`84%`,
`84.1%`) in the assertion as a measurement. Bare integers are not checked, so "5
seeds" or "k=32" need no support.

A figure is *grounded* when some number in the evidence slices rounds to it at the
figure's own precision. A percentage is also grounded by the matching proportion:
`84.1%` is grounded by `0.8412`. Otherwise the figure must match the `value` of a
`[[derived]]` entry.

`from` accepts numbers, `+ - * / **`, parentheses, and the functions `abs`, `min`,
`max`, `round`, `sqrt`, `sum`, `mean`, `median`, `stdev` (sample standard deviation).
The expression is evaluated and compared with `value` at `value`'s precision. Decimal
operands must themselves be grounded in the evidence; integer operands (such as the
`100` in a percentage conversion) are free.

Literals that are not measurements (a threshold, a version number) are listed in
`constants` and shown to the falsifier as unchecked.

This check is necessary, not sufficient. It catches transcription slips and wrong
arithmetic. Whether the number means what the assertion says is the falsifier's job.

## The blind packet

`loom blind <id>` prints a Markdown document containing:

- the assertion, scope and declared weakest point;
- derived figures and declared constants;
- if the claim supersedes another, the counters that refuted its predecessor;
- every frozen evidence slice, with path, line range and hash;
- a verdict template.

It omits the thread name, the author, the narrative, the claim's history beyond the
previous refutation, and every other claim in the store.

## The delta view

`loom delta` renders, relative to the last `loom ack`:

- **Survived**: claims whose surviving verdict (or `--uphold` resolution) landed
  after the cursor, each with scope, declared weak point, the failed attacks, and
  evidence pointers.
- **Needs you**: open conflicts, stuck threads and open flags. These are shown
  regardless of the cursor until they are settled.
- **In flight**: ids awaiting falsification and ids refuted but not yet revised.

`--html FILE` writes the same content as one self-contained page (no network
requests) with collapsible attack records and evidence. `--all` ignores the cursor.

## Store layout and configuration

```
.loom/
├── config.toml          settings (below)
├── claims/C-0001.json   one immutable record per claim
├── evidence/C-0001/     frozen slices: E1.txt, E2.txt, ...; V1.txt for verdict evidence
├── verdicts/C-0001.json at most one verdict per claim
├── log.jsonl            append-only event log; line number is the event sequence
└── seen.json            the researcher's ack cursor
```

`config.toml`:

| Key | Default | Meaning |
|---|---|---|
| `min_attacks` | 3 | Distinct failed attacks required for survival. |
| `max_rounds` | 3 | Refutations in one lineage before it is reported as stuck. |
| `max_slice_bytes` | 65536 | Largest file that may be cited without `lines`. |

The store is found through `--home`, then `$LOOM_HOME`, then by walking up from the
current directory. Claim ids are reserved with an exclusive file create, so several
agents can assert at the same moment without colliding.

Environment variables: `LOOM_HOME` (store location), `LOOM_AGENT` (default for
`--by`), `LOOM_NOW` (fixed timestamp, for reproducible examples and tests).

## Invariants

These are the properties the design is meant to keep. If a change to how you use Loom
would break one, it is probably the wrong change.

1. **Nothing reaches the researcher as established unless a blind falsifier failed
   to break it.**
2. **The falsifier's input is a pure function of the claim record.** No channel
   exists for the author to add context.
3. **Records are immutable; state is derived.** A claim cannot be quietly edited
   into correctness, and anyone can recompute every state from the files.
4. **Every statement in the delta links to frozen evidence.** The reader can always
   go from a sentence to the bytes behind it.
5. **Survival has a cost.** A passing verdict must name the attacks that failed.
