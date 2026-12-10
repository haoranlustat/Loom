# Loom delta · 2026-12-10T10:30:00Z

2 threads · 1 newly survived · 1 waiting on you · 1 in flight · showing everything so far

## Survived (1)

### C-0002 · centroid-baseline

> On class-balanced data, nearest-centroid reaches 84.25% mean test accuracy over 5 seeds, 33.80 points above the majority-class baseline (50.45%), with a between-seed standard deviation of 0.77 points.

- **Holds for:** Two Gaussian blobs in 2D, separation 1.5, class balance 0.5, 400 train and 400 test points, seeds 0-4. Nothing is claimed about imbalanced data or other separations.
- **Declared weak point:** Five seeds is a small sample: one unlucky seed near the baseline would make the mean margin misleading.
- **Attacks that failed (4):**
  - *recompute the means*: Centroid: (0.8475 + 0.8475 + 0.83 + 0.84 + 0.8475) / 5 = 0.8425. Majority: (0.465 + 0.505 + 0.5125 + 0.505 + 0.535) / 5 = 0.5045. Difference 0.3380. All three match the assertion.
  - *one unlucky seed* (weakest point): The smallest per-seed margin is 0.3125 (seed 4: 0.8475 against 0.535). No seed is near the baseline, so the mean is not hiding a failure.
  - *recompute the spread*: Squared deviations from 0.8425 sum to 0.0002375; dividing by 4 and taking the root gives 0.0077, which is the 0.77 points stated.
  - *scope against configuration*: Balanced classes, five seeds, 400 test points: each is in E2 (class_balance 0.5, seeds 0 to 4, n_test 400). The assertion claims nothing beyond them.
- **Evidence:** results/metrics.json:42-46, results/metrics.json:2-14, results/metrics.json:15-41
- **Drill down:** `loom show C-0002`

## Needs you (1)

### Flag · separation-sweep · F-0001

- Sweep separation over 0.5, 1.0 and 2.0 (15 more runs), or stop at 1.5?
- Answer: `loom direct separation-sweep "..." --closes F-0001`

## In flight

- Awaiting falsification (1): C-0003
- Refuted, awaiting revision (0): none

Totals: 1 survived · 1 refuted · 1 asserted · 0 in conflict · 0 retracted

Run `loom ack` once you have read this; the next delta starts from here.
