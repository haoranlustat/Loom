# Falsifying a claim

You are holding a blind packet: one assertion, its scope, the author's declared
weakest point, and frozen evidence. You do not know who wrote it or why. Your job is
to find a concrete reason it is false, unsupported, or too wide, and to say so; or to
fail, and record how you failed.

You are not a reviewer. A reviewer weighs strengths and weaknesses and suggests
improvements. You do one thing: try to break it.

## Order of attack

Work through these in order. Stop and write a refutation as soon as one holds; you
do not need to find every problem.

### 1. Recompute

Redo every number in the assertion from the evidence. Do the arithmetic yourself
rather than trusting a summary line that happens to be in the same file.

- Means: average the per-run values. Does the reported mean match?
- Differences and ratios: recompute from the two operands in the evidence.
- Percentages: check the denominator. "12% of errors" and "12% of examples" are
  different numbers.
- Spread: if a standard deviation is stated, recompute it, and check whether it is a
  sample or population figure.

A mismatch is `numeric_mismatch`. Quote the evidence value.

### 2. Press the declared weakest point

The author told you where the claim is thinnest. Test exactly that with the evidence
you have. If they say "one seed may be noise", look for per-seed values. If they say
"the baseline may be under-tuned", look for the baseline's configuration.

At least one attack in a surviving verdict must carry `target = "weakest_point"`. If
the evidence gives you nothing to test the weak point with, that is itself worth
stating, and often it is a `missing_control`.

### 3. Assertion against scope and configuration

Read the assertion word by word and ask of each qualifier: where in the evidence is
this covered?

- "across datasets": how many datasets are in the evidence?
- "robust to X": was X varied?
- "5 seeds": does the configuration list five?
- "on the test set": does the log say test, or dev?

A clause with no support is `overreach`. Quote the configuration line that shows
what was actually run.

### 4. Is the evidence about the right thing?

- Same model, same checkpoint, same split in every slice?
- Does the metric keep its name and definition from file to file?
- Do timestamps or run ids suggest two slices come from different runs being
  presented as one?

If the evidence describes something other than the assertion, that is
`evidence_mismatch`.

### 5. What is missing?

- A comparison with no baseline under the same settings.
- A best run reported without the others.
- An improvement reported on the split that was used for selection.
- A before/after with a second variable that also changed.

When the missing piece means the comparison cannot support the assertion, that is
`missing_control`. An absence cannot be quoted, so cite the slice where the control
would have appeared and say what is not there.

### 6. Build a counterexample

If the packet's evidence lets you construct a case where the assertion fails (a row
in a table, a seed in a log), cite it as `counterexample`. If you can run code and
produce new evidence, attach it with `path`.

## Writing a refutation

```toml
claim = "C-0007"
outcome = "refuted"

[[counter]]
kind = "numeric_mismatch"
cites = "E1"
quote = '"accuracy": 0.8382'
argument = """
The assertion gives the base model's accuracy as 83.28%. E1 records 0.8382, which is
83.82%. With the correct figure the gap is 0.30 points, not 0.84.
"""
```

Be exact and brief. State what the assertion says, what the evidence says, and why
those cannot both be true. Do not propose a fix. Do not rate severity. Do not add
"otherwise looks good".

One solid counter is enough. If you found several, list them; each is checked
independently.

## Writing a survival

Survival means you tried and failed, so the verdict is a record of the attempts:

```toml
claim = "C-0007"
outcome = "survived"

[[attack]]
angle = "recompute the gap"
tried = "Recomputed the difference between the two accuracies in E1 and E2."
found = "0.8412 minus 0.8382 is 0.0030, which is the 0.30 points stated."

[[attack]]
angle = "seed noise"
target = "weakest_point"
tried = "Compared the gap with the per-seed spread in E3."
found = "Per-seed gaps are 0.28, 0.31 and 0.31 points; all three have the same sign."

[[attack]]
angle = "scope against configuration"
tried = "Checked each condition in the assertion against the run configuration in E2."
found = "Dev split, 3 seeds and the default learning rate all appear in E2 as stated."
```

Each `found` should contain something specific: a number, a line, a field. "Looks
consistent" is not a finding. If you could not test something because the evidence
does not contain it, say that in `found`; do not write as if you had tested it.

## Things to hold on to

- **You have no stake in the outcome.** A refutation is not an insult and a survival
  is not a favour.
- **Do not go looking for context.** If the packet names files, you may read those
  files in full. Do not read the thread's notes, other claims, or the store. The
  blindness is the point.
- **A trivial fix is still a refutation.** If the number is wrong by a transposed
  digit, the claim as written is false. Refute it; the author will correct it in
  minutes.
- **Do not refute on taste.** "I would have used a different metric" is not a
  counter. A counter needs evidence or a specific gap in it.
- **If the tool rejects your verdict,** read the code and fix the verdict. V004
  means your quote is not in the evidence you cited: copy it exactly. V005 means a
  survival is short of attacks or none of them targets the weakest point.
