# Loom delta · 2026-12-10T10:00:00Z

1 survived · 0 stuck · 1 awaiting falsification · 1 refuted and back with their threads · everything so far

## Survived (1)

### C-0002 · centroid-baseline

> On class-balanced data, nearest-centroid reaches 84.25% mean test accuracy over 5 seeds, 33.80 points above the majority-class baseline (50.45%), with a between-seed standard deviation of 0.77 points.

- **Holds for:** Two Gaussian blobs in 2D, separation 1.5, class balance 0.5, 400 train and 400 test points, seeds 0-4. Nothing is claimed about imbalanced data or other separations.
- **Declared weak point:** Five seeds is a small sample: one unlucky seed near the baseline would make the mean margin misleading.
- **Attacks that failed (4):**
  1. The smallest per-seed margin is 0.3125 (seed 4: 0.8475 against 0.535). No seed is near the baseline, so the mean is not hiding a failure.
  2. Centroid: (0.8475 + 0.8475 + 0.83 + 0.84 + 0.8475) / 5 = 0.8425. Majority: (0.465 + 0.505 + 0.5125 + 0.505 + 0.535) / 5 = 0.5045. Difference 0.3380. All three match the assertion.
  3. Squared deviations from 0.8425 sum to 0.0002375; dividing by 4 and taking the root gives 0.0077, which is the 0.77 points stated.
  4. Balanced classes, five seeds, 400 test points: each is in E2 (class_balance 0.5, seeds 0 to 4, n_test 400). The assertion claims nothing beyond them.
- **Evidence:** results/metrics.json:42-46, results/metrics.json:2-14, results/metrics.json:15-41

Run `loom ack` when you have read this.
