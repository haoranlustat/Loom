#!/usr/bin/env python3
"""A deliberately tiny experiment, so the Loom walkthrough has real numbers to argue about.

Two Gaussian blobs in 2D. A nearest-centroid classifier is compared with a
majority-class baseline over five seeds. Standard library only; runs in under a second.
"""
import json
import random
import statistics
from pathlib import Path

CONFIG = {
    "n_train": 400,
    "n_test": 400,
    "class_balance": 0.5,
    "separation": 1.5,
    "seeds": [0, 1, 2, 3, 4],
}


def sample(rng, n, balance, separation):
    points = []
    for _ in range(n):
        label = 1 if rng.random() < balance else 0
        centre = separation if label else 0.0
        points.append(((rng.gauss(centre, 1.0), rng.gauss(centre, 1.0)), label))
    return points


def centroid(points, label):
    own = [xy for xy, y in points if y == label]
    return (sum(x for x, _ in own) / len(own), sum(y for _, y in own) / len(own))


def run(seed):
    rng = random.Random(seed)
    train = sample(rng, CONFIG["n_train"], CONFIG["class_balance"], CONFIG["separation"])
    test = sample(rng, CONFIG["n_test"], CONFIG["class_balance"], CONFIG["separation"])
    c0, c1 = centroid(train, 0), centroid(train, 1)
    majority = 1 if sum(y for _, y in train) * 2 >= len(train) else 0

    def nearest(xy):
        d0 = (xy[0] - c0[0]) ** 2 + (xy[1] - c0[1]) ** 2
        d1 = (xy[0] - c1[0]) ** 2 + (xy[1] - c1[1]) ** 2
        return 1 if d1 < d0 else 0

    centroid_acc = sum(nearest(xy) == y for xy, y in test) / len(test)
    majority_acc = sum(majority == y for _, y in test) / len(test)
    return round(centroid_acc, 4), round(majority_acc, 4)


def main():
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    rows, log = [], []
    for seed in CONFIG["seeds"]:
        centroid_acc, majority_acc = run(seed)
        rows.append({"seed": seed, "centroid_acc": centroid_acc, "majority_acc": majority_acc})
        log.append(f"seed={seed} centroid_acc={centroid_acc:.4f} majority_acc={majority_acc:.4f}")
    summary = {
        "centroid_mean": round(statistics.fmean(r["centroid_acc"] for r in rows), 4),
        "centroid_stdev": round(statistics.stdev(r["centroid_acc"] for r in rows), 4),
        "majority_mean": round(statistics.fmean(r["majority_acc"] for r in rows), 4),
    }
    (out / "metrics.json").write_text(
        json.dumps({"config": CONFIG, "per_seed": rows, "summary": summary}, indent=2) + "\n")
    (out / "run.log").write_text("\n".join(log) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
