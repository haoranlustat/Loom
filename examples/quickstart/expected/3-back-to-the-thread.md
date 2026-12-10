# Thread centroid-baseline

## C-0001 · refuted

> Nearest-centroid reaches 84.25% mean test accuracy over 5 seeds, 33.80 points above the majority-class baseline (50.45%), and the margin is robust to class imbalance.

- **Refuted because:** The assertion says the margin is robust to class imbalance, but the run configuration shows a single class balance of 0.5. No imbalanced condition was run, so the evidence cannot support that clause either way. (quoting E2: `"class_balance": 0.5`)

Fix the work or narrow the claim, then assert a new one.

