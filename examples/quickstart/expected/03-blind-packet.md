# Blind falsification packet · C-0001

You are given one claim and the raw evidence it cites, frozen at the moment it was
asserted. You are not told who made the claim, which project it belongs to, or why
they believe it. That is deliberate: nothing here can talk you into agreeing.

Your one objective is to find a concrete reason the claim is false, unsupported by
this evidence, or broader than this evidence allows. Recompute every number. Read
the evidence for what it says, not for what the claim says it says.

A claim survives only if you tried in earnest and failed. Do not repair the claim,
do not suggest follow-up work, and do not soften a contradiction you found.

## Claim

**Assertion.** Nearest-centroid reaches 84.25% mean test accuracy over 5 seeds, 33.80 points above the majority-class baseline (50.45%), and the margin is robust to class imbalance.

**Scope (where the author says it holds).** Two Gaussian blobs in 2D, separation 1.5, 400 train and 400 test points, seeds 0-4.

**Weakest point (declared by the author).** Only one separation was tried; the margin could shrink when the blobs overlap more.

**Derived figures (arithmetic already machine-checked).**
- 33.80 = 84.25 - 50.45

## Evidence

### E1 · summary block
`results/metrics.json lines 42-46` · sha256 `4485316f8891` · 739 bytes

```text
  "summary": {
    "centroid_mean": 0.8425,
    "centroid_stdev": 0.0077,
    "majority_mean": 0.5045
  }
```

### E2 · run configuration
`results/metrics.json lines 2-14` · sha256 `4485316f8891` · 739 bytes

```text
  "config": {
    "n_train": 400,
    "n_test": 400,
    "class_balance": 0.5,
    "separation": 1.5,
    "seeds": [
      0,
      1,
      2,
      3,
      4
    ]
  },
```

## Return a verdict

Write a TOML file in exactly this shape, then file it with `loom verdict <file>`. The tool rejects verdicts that skip the required slots.

```toml
claim = "C-0001"
outcome = "refuted"            # or "survived"

# If refuted: one or more counters. Quote the evidence you rest on.
[[counter]]
kind = "numeric_mismatch"      # numeric_mismatch | evidence_mismatch | overreach |
                               # missing_control | counterexample | conflict
cites = "E1"
quote = """exact text copied from E1"""
argument = """Why this breaks the claim, in plain terms."""

# If survived: delete the counter above and list every attack that failed.
# At least 3 distinct angles; one must target the declared weakest point.
# [[attack]]
# angle = "recompute"
# target = "weakest_point"
# tried = """What you checked."""
# found = """What you saw, with numbers."""
```
