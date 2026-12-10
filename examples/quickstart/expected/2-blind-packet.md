# Blind falsification packet · C-0001

You are given one claim and the raw evidence it cites, frozen when the claim was made.
You are not told who made it, what project it belongs to, or why they believe it.

Your one objective: find a concrete reason the claim is false, unsupported by this
evidence, or wider than this evidence allows. Recompute every number. Start with the
weakest point the author declared. Do not repair the claim or suggest follow-ups.

## Claim

**Assertion.** Nearest-centroid reaches 84.25% mean test accuracy over 5 seeds, 33.80 points above the majority-class baseline (50.45%), and the margin is robust to class imbalance.

**Scope.** Two Gaussian blobs in 2D, separation 1.5, 400 train and 400 test points, seeds 0-4.

**Weakest point, as declared by the author.** Only one separation was tried; the margin could shrink when the blobs overlap more.

- derived: 33.80 = 84.25 - 50.45

## Evidence

### E1 · `results/metrics.json lines 42-46` · sha256 `4485316f8891`

```text
  "summary": {
    "centroid_mean": 0.8425,
    "centroid_stdev": 0.0077,
    "majority_mean": 0.5045
  }
```

### E2 · `results/metrics.json lines 2-14` · sha256 `4485316f8891`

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

## Your verdict

Reply with TOML in one of these two shapes, then file it with `loom verdict <file>`.

```toml
claim = "C-0001"
outcome = "refuted"

[[counter]]
cites = "E1"
quote = """exact text copied from that evidence"""
argument = """What the claim says, what the evidence says, why both cannot be true."""
```

```toml
claim = "C-0001"
outcome = "survived"

[[attack]]                 # at least 3; the first one aimed at the declared weakest point
tried = """What you checked."""
found = """What you saw, with numbers."""
```
