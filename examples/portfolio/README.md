# 4-thread x 2-GPU portfolio walkthrough

An offline end-to-end walkthrough of Loom's multi-thread orchestration, shared
OS-`flock` GPU pooling, operational reporting, diagnostics, and thread-scoped
rollback preview. It runs in a couple of seconds on any CPU-only machine with
Python 3.11+ and `git`, and cleans up its temporary workspace automatically so
zero files are left in the repository.

```bash
./run.sh
```

What it verifies:

1. Four threads (`t1` through `t4`) are initialized and sealed inside one shared
   git repository with `cycle.auto_commit = true`.
2. `loom up --gpu-pool 0,1` launches all four threads in parallel using
   [`agent.py`](agent.py) as an offline stand-in agent.
3. `loom watch` monitors live progress until all four threads finish three
   cycles each.
4. A mechanical trace check asserts:
   - 4/4 threads finished within budget,
   - both GPUs `0` and `1` were utilized with zero overlapping `[start, end]`
     lease intervals on the same GPU, and
   - zero leftover GPU pool locks remain held.
5. `loom report --json`, `loom report --csv`, `loom doctor --json`,
   `loom history`, and `loom rollback 1 --dry-run` all succeed cleanly.
