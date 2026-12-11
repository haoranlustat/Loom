# Loom Architecture

Loom is a four-layer research harness built on the Python 3.11+ standard library,
plain files, and POSIX `fcntl.flock` locks. There are no daemons, no databases,
and no external runtime dependencies.

## 1. The Four-Layer Harness

```
+-----------------------------------------------------------------------+
| Layer 4: Portfolio Orchestration & Shared GPU Pool                    |
|   loom up / watch / stop / threads / status                           |
|   OS-flock GPU leases (gpu-<id>.lock), zero-daemon N-thread/M-GPU     |
+-----------------------------------------------------------------------+
| Layer 3: Heterogeneous Execution, Interactive Hooks & Cooldowns       |
|   CLIs (claude/codex/agy/grok/dsh), OpenAI/Anthropic APIs, App mode   |
|   Shared rate-limit cooldowns (~/.loom/cooldown.json)                 |
|   Claude Code lifecycle hooks (PreToolUse / Stop / SessionStart)      |
+-----------------------------------------------------------------------+
| Layer 2: Cycle Execution, Diff/Verify Enforcement & Checkpointing     |
|   Fresh-context loop, auto-nudge, process-group timeout               |
|   Snapshot diffs: stepback no-code, cleanup reduction, verify_cmd     |
|   Optional scoped per-cycle git checkpointing (auto_commit = true)    |
+-----------------------------------------------------------------------+
| Layer 1: Sealed Thread Contract & Mechanical Invariants               |
|   CHARTER.md + loom.toml (SHA-256 sealed) + rewritten STATE.md        |
|   File/depth/state/disk/thread_gb budgets + ThreadLock (.loom/run.lock)|
|   Optional blind claim verification (assert / blind / verdict / delta)|
+-----------------------------------------------------------------------+
```

### Layer 1: Sealed Thread Contract & Mechanical Invariants

Every research thread is a standalone folder containing:

- `CHARTER.md`: Goal, question, "Done when", and "Not doing". Researcher-owned.
- `loom.toml`: Budgets (`files`, `depth`, `state_lines`), cycle rules
  (`step_back_every`, `detail_streak`, `timeout_seconds`, optional `verify_cmd`,
  `verify_timeout_seconds`, `auto_commit`), resource rules (`disk_clean_at`,
  `disk_stop_at`, `thread_gb`, `scratch`, `gpu`, `gpu_pool`), and optional `[agents]`.
- `STATE.md`: The thread's only cross-cycle memory (`Big picture`, `Next`,
  `Waiting on the researcher`), rewritten every cycle.
- `.loom/seal.json`: SHA-256 fingerprint of `CHARTER.md` and `loom.toml`. Any
  unauthorized edit halts `loom check`, `loom brief`, `loom done`, and `loom run`.
- `.loom/run.lock`: Exclusive OS `flock` (`ThreadLock`) preventing two runners
  from colliding in the same thread; automatically freed by the kernel on crash or `SIGKILL`.

### Layer 2: Cycle Execution, Diff/Verify Enforcement & Git Checkpointing

`loom run` starts a fresh agent context each cycle with `render_brief(thread)`
and terminates hung process groups cleanly on timeout or `SIGTERM`.

- **File-Fingerprint Snapshots (`.loom/snapshot.json`, `.loom/snapshot_cache/`):**
  Captured on `loom seal`, at the start of each fresh cycle in `loom run`, and
  after each accepted `loom done` (while `loom brief` and `loom check` remain
  strictly read-only). No git repository is required.
- **`stepback` No-Code Enforcement:** `loom done stepback` diffs `thread.files()`
  against `.loom/snapshot.json` and rejects any added, modified, or deleted code
  file (`.py`, `.ipynb`, `.sh`, structured configs, executable/shebang files).
- **`cleanup` Reduction Enforcement:** Tracks `.loom/cleanup_baseline.json` when
  a thread enters cleanup or is refused for budget/quota violations. `loom done
  cleanup` rejects no-op cleanups, file additions, or code growth, requiring a
  measurable reduction (fewer files, shallower depth, shorter `STATE.md`, smaller
  code or `scratch/`, or reduced disk usage).
- **Objective Cycle Deltas:** Every record in `.loom/cycles.jsonl` captures
  `diff` (`added`, `removed`, `modified`, `code_changed`, `loc_delta`,
  `lines_added`, `lines_deleted`, `bytes_delta`, `state_delta`).
- **Optional Finish Gate (`cycle.verify_cmd`):** Sealed in `loom.toml`. Runs in
  `thread.root` in its own process group before `loom done finished` is accepted;
  non-zero exit or timeout refuses closure.
- **Optional Git Checkpointing (`cycle.auto_commit = true`):** Acquires
  `<git-common-dir>/loom-commit.lock`, verifies no merge/rebase is active and no
  pre-existing staged changes exist in the index, stages only non-ignored project
  files inside `thread.root` (excluding `.loom/`, `scratch/`, and `ignore`
  folders), commits `loom: cycle N (kind)`, and stores the short commit SHA in
  `.loom/cycles.jsonl` for one-step diff or rollback.

### Layer 3: Heterogeneous Execution, Shared Cooldowns & Interactive Hooks

- **Model/Harness Freedom (`agents.py`):** Uniform `AgentSpec` interface over CLI
  harnesses (`claude`, `codex`, `agy`, `grok`, `dsh`), direct OpenAI-compatible
  and Anthropic APIs (`deepseek`, `xai`, `openai`, `gemini`, `anthropic`, `api`),
  interactive GUI app handoff (`app`), role overrides (`--stepback-agent`,
  `--cleanup-agent`), user aliases (`~/.loom/agents.toml`), and raw `-- <cmd>`.
- **Shared Rate-Limit Cooldown Pool (`~/.loom/cooldown.json`):** Protected by
  `<cooldown>.lock` (`flock`) + atomic `os.replace`. When an API call hits HTTP
  `429`/`503`/`529` or a CLI exits non-zero with rate-limit output (captured via
  live-streamed output tee), Loom records an exponential-backoff cooldown (or
  honors `Retry-After`). Parallel threads automatically skip cooled-down
  providers to the next fallback; if all providers are cooling, runners wait
  cleanly (interruptible by `.loom/STOP` and `--hours`) and clear cooldown on
  success.
- **Native Interactive Lifecycle Hooks (`hooks.py`):** `loom hooks install`
  merges Claude Code `PreToolUse` and `Stop` hooks non-destructively into
  `.claude/settings.json` or `~/.claude/settings.json`. `PreToolUse` blocks
  direct edits or shell writes to sealed `CHARTER.md`, sealed `loom.toml`, and
  `.loom/`, plus code edits during `stepback` and new file creation during
  over-budget `cleanup`. `Stop` reminds the agent to update `STATE.md` and run
  `loom done` when code changed without closing a cycle (guarded by
  `stop_hook_active` so it never loops). Hooks fail open outside Loom threads.

### Layer 4: Portfolio Control & Dynamic Shared GPU Pool

- **OS-`flock` Dynamic GPU Pool (`pool.py`):** Supports static pinning (`--gpu 0`,
  `--gpu 0,1`, `--gpu none`) and dynamic leasing (`--gpu pool`, `--gpu pool:2`,
  `--gpu auto`, `--gpu auto:0,1,2`). Each GPU corresponds to one persistent
  lockfile `gpu-<id>.lock` in `$LOOM_GPU_POOL_DIR`, an ancestor `.loom-pool/`,
  or `~/.loom/gpus/`.
  - Lockfiles are never unlinked on release (preserving inode identity).
  - Multi-GPU requests (`pool:N`) acquire with `LOCK_EX | LOCK_NB` and release
    all partial locks immediately if fewer than `N` GPUs are free (preventing
    circular-wait deadlocks).
  - Only `work` cycles lease GPUs; `stepback` and `cleanup` run with
    `CUDA_VISIBLE_DEVICES=""` so active experiments keep GPUs busy.
  - On process crash or `SIGKILL`, the kernel reclaims held leases immediately.
- **Portfolio Commands:** `loom up` starts runnable threads in the background
  (skipping running, unsealed, finished, or waiting threads; supporting
  `--gpu-pool`, `--max-parallel`, and `--dry-run`), `loom watch` shows live
  thread states, GPU pool leases, and cooldowns (`--once`, `--json`), and
  `loom stop` stops running or GPU-waiting threads cleanly (or `--force` with `SIGTERM`).

## 2. Lock Ordering Invariant

All `fcntl.flock` locks are opened non-inheritable and follow a strict acquisition hierarchy to rule out deadlocks:

1. `.loom/run.lock` (per-thread runner lock)
2. `pool.lock` (brief mutex serializing multi-GPU probing in `GpuPool.try_acquire`, released immediately before returning)
3. `gpu-<id>.lock` (dynamic GPU pool lease, `LOCK_EX | LOCK_NB`)
4. `<cooldown>.lock` (sub-millisecond read/update of the shared cooldown file)
5. `.loom/done.lock` (brief final close serialization in `loom done`, never held during `verify_cmd`)
6. `<git-common-dir>/loom-commit.lock` (scoped `auto_commit` only, inside `loom done`)
7. `.loom/cycles.jsonl` / `.loom/log.jsonl` (single-line append + `fsync`)

## 3. Module Map

| File | Responsibility |
|---|---|
| `skills/loom/scripts/loom.py` | Thread state, seal, snapshots, cycle-diff & `verify_cmd`, `auto_commit`, `run`, `up`, `watch`, CLI |
| `skills/loom/scripts/agents.py` | CLI/API/App runners, live output tee, shared `~/.loom/cooldown.json` pool |
| `skills/loom/scripts/pool.py` | OS-`flock` dynamic GPU pool, multi-GPU lease acquisition, lock-safe status |
| `skills/loom/scripts/hooks.py` | Claude Code `PreToolUse` / `Stop` / `SessionStart` hooks and settings installer |
| `skills/loom/scripts/claims.py` | Optional typed claims, frozen evidence, blind falsification packets, `delta` |
