# Quickstart: one claim's life

A toy experiment and a complete, replayable run of the Loom protocol. It takes under
a second and needs only Python 3.11+.

```bash
./run.sh          # from this folder; regenerates everything in expected/
```

## The experiment

[`experiment.py`](experiment.py) draws two Gaussian blobs in 2D and compares a
nearest-centroid classifier with a majority-class baseline over five seeds. It writes
[`results/metrics.json`](results/metrics.json) and [`results/run.log`](results/run.log).
The experiment is deliberately trivial. The point is to have real numbers to argue
about.

## What happens

| Step | Input | Output | What it shows |
|---|---|---|---|
| 1 | [`claims/01-wrong-arithmetic.toml`](claims/01-wrong-arithmetic.toml) | [`01-rejected.txt`](expected/01-rejected.txt) | A subtraction slip (35.8 instead of 33.80) is rejected by the type-checker. Nothing is filed. |
| 2 | [`claims/02-overreach.toml`](claims/02-overreach.toml) | [`02-asserted.txt`](expected/02-asserted.txt) | The arithmetic is fixed, so the claim is filed as `C-0001`. It also asserts robustness to class imbalance, which was never tested. |
| 3 | `loom blind C-0001` | [`03-blind-packet.md`](expected/03-blind-packet.md) | What a falsifier receives. Compare it with the draft: the `narrative`, the thread name and the author are gone. |
| 4 | [`verdicts/C-0001.refuted.toml`](verdicts/C-0001.refuted.toml) | [`04-refuted.txt`](expected/04-refuted.txt), [`05-inbox.md`](expected/05-inbox.md) | The falsifier quotes the configuration line that shows a single class balance. The claim is refuted and lands in the thread's inbox, not in front of the researcher. |
| 5 | [`claims/03-revised.toml`](claims/03-revised.toml), [`verdicts/C-0002.survived.toml`](verdicts/C-0002.survived.toml) | [`06-revised.txt`](expected/06-revised.txt), [`07-survived.txt`](expected/07-survived.txt) | The thread narrows the claim (`supersedes = "C-0001"`). Four attacks fail, one aimed at the declared weak point. The claim survives. |
| 6 | [`claims/04-log-audit.toml`](claims/04-log-audit.toml), `loom flag` | | A second thread files a claim that is still waiting for a falsifier. A third raises a question for the researcher. |
| 7 | `loom status`, `loom delta` | [`08-status.txt`](expected/08-status.txt), [`09-delta.md`](expected/09-delta.md), [`delta.html`](expected/delta.html) | What the researcher reads: one survived claim, one question, one claim in flight. |

## About the verdicts

In real use, a verdict is written by a model that has seen only the blind packet. So
that this walkthrough runs offline and gives the same output every time, the two
verdict files here were written by hand. Their arithmetic is real: you can check each
`found` line against `results/metrics.json`.

To try it with a live falsifier, replay steps 1 to 3, then give
`expected/03-blind-packet.md` to a fresh model session and file whatever it returns
with `loom verdict`.

## Things to try

- Change a number in `claims/03-revised.toml` and run `loom check` on it.
- Delete the `target = "weakest_point"` line from the surviving verdict and file it.
- Edit `results/metrics.json` after step 2 and run `loom blind C-0001` again. The
  packet does not change: evidence was frozen when the claim was asserted.
