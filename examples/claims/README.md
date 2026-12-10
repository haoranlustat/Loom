# One claim's life

A toy experiment and a full replay of the method. Under a second, Python 3.11+ only.

```bash
./run.sh          # regenerates everything in expected/
```

[`experiment.py`](experiment.py) compares a nearest-centroid classifier with a
majority-class baseline on two Gaussian blobs over five seeds, and writes
[`results/`](results). It is deliberately trivial: the point is to have real numbers
to argue about.

| | Input | Output | What it shows |
|---|---|---|---|
| 1 | [`claims/01-wrong-arithmetic.toml`](claims/01-wrong-arithmetic.toml) | [`1-rejected.txt`](expected/1-rejected.txt) | A subtraction slip is refused. Nothing is filed. |
| 2 | [`claims/02-overreach.toml`](claims/02-overreach.toml), [`verdicts/C-0001.refuted.toml`](verdicts/C-0001.refuted.toml) | [`2-blind-packet.md`](expected/2-blind-packet.md), [`3-back-to-the-thread.md`](expected/3-back-to-the-thread.md) | The packet has no narrative, author or thread name. The falsifier quotes the line that shows only one class balance was run. |
| 3 | [`claims/03-revised.toml`](claims/03-revised.toml), [`verdicts/C-0002.survived.toml`](verdicts/C-0002.survived.toml) | | The narrowed claim survives four attacks. |
| 4 | `loom delta` | [`4-delta.md`](expected/4-delta.md), [`delta.html`](expected/delta.html) | What the researcher reads. |

The two verdict files are written by hand so the replay works offline; their
arithmetic can be checked against `results/metrics.json`. To try a live falsifier,
give `expected/2-blind-packet.md` to a fresh model session and file what it returns
with `loom verdict`.
