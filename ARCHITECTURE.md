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
|   Triple-client hooks: Claude Code + Codex + Antigravity (Pre/Stop)   |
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
  `disk_stop_at`, `thread_gb`, `scratch`, `gpu`, `gpu_pool`, `log_max_mb`), and
  optional `[agents]`. Validated strictly against the known schema with typo
  suggestions so misconfigured keys fail fast at `loom seal` instead of silently
  falling back to defaults.
- `STATE.md`: The thread's only cross-cycle memory (`Big picture`, `Next`,
  `Waiting on the researcher`), rewritten every cycle.
- `.loom/seal.json`: SHA-256 fingerprint of `CHARTER.md` and `loom.toml`. Any
  unauthorized edit halts `loom check`, `loom brief`, `loom done`, and `loom run`.
- `.loom/run.lock`: Exclusive OS `flock` (`ThreadLock`) preventing two runners
  from colliding in the same thread; automatically freed by the kernel on crash or `SIGKILL`.
- **Strict Thread-Root Containment:** Every file write, cleanup, cache prune,
  log rotation, rollback restore, lock/store open, and `install.sh` target
  validates paths strictly within `thread.root` (or the staged install target)
  without following symlinks (`O_NOFOLLOW` on lock/log descriptors, exclusive
  `O_EXCL` atomic temp files, symlink-free `scratch/` and `ignore` subfolder
  validation, and SHA-256 hex checks on snapshot cache keys).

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
- **Objective Cycle Deltas & Telemetry:** Every record in `.loom/cycles.jsonl`
  captures `diff` (`added`, `removed`, `modified`, `code_changed`, `loc_delta`,
  `lines_added`, `lines_deleted`, `bytes_delta`, `state_delta`), plus optional
  per-cycle `duration_s`, concrete `gpu` IDs, and API `tokens_in`/`tokens_out`
  exported by `loom run`. Termination status is recorded in constant-space
  `.loom/last_run.json` (including optional run token totals) and surfaced as
  `FAILED` in `loom watch`, `loom threads`, and `loom report` until a subsequent
  cycle, seal, rollback, or `loom answer` clears it. `loom run --dry-run`
  provides a strictly read-only pre-flight check (no locks, snapshots, or agent
  launch) before starting an unattended run.
- **Optional Finish Gate (`cycle.verify_cmd`):** Sealed in `loom.toml`. Runs in
  `thread.root` in its own process group before `loom done finished` is accepted;
  non-zero exit or timeout refuses closure. `loom check --verify` runs the
  sealed `verify_cmd` read-only on demand (refusing unsealed/changed threads;
  `loom check --json` and `loom status --json` emit machine-readable snapshots).
- **Optional Git Checkpointing (`cycle.auto_commit = true`):** Acquires
  `<git-common-dir>/loom-commit.lock`, verifies no merge/rebase is active and no
  pre-existing staged changes exist in the index, stages only non-ignored project
  files inside `thread.root` (excluding `.loom/`, `scratch/`, and `ignore`
  folders), commits `loom: cycle N (kind)`, and stores the short commit SHA in
  `.loom/cycles.jsonl` for one-step diff or rollback.

### Layer 3: Heterogeneous Execution, Shared Cooldowns & Interactive Hooks

- **Model/Harness Freedom (`agents.py`):** Uniform `AgentSpec` interface over CLI
  harnesses (`claude`, `codex`, `agy --mode accept-edits`, `grok`, `dsh`), direct
  OpenAI-compatible and Anthropic APIs (`deepseek`, `xai`, `openai` including
  `o1`/`o3`/`o4`/`gpt-5` `max_completion_tokens`, `gemini`, `anthropic`, `api`,
  with transient 500/502/504/network retries, line-range `read_file`, atomic
  surgical `edit_file` + `write_file` and guarded `run_shell` (delegating to
  the single-source-of-truth `hooks.check_shell_command` guard so thread-root
  containment, protected-target, and `stepback` rules stay unified),
  turn-budget wrap-up notices, Anthropic `max_tokens = 8192` default, and
  per-cycle + Anthropic prompt-cache token accounting), interactive GUI app
  handoff (`app`), role overrides (`--stepback-agent`, `--cleanup-agent`), user
  aliases (`~/.loom/agents.toml`), and raw `-- <cmd>`.
- **Shared Rate-Limit Cooldown Pool (`~/.loom/cooldown.json`):** Protected by
  `<cooldown>.lock` (`flock`) + atomic `os.replace`. When an API call hits HTTP
  `429`/`503`/`529` or a CLI exits non-zero with rate-limit output (captured via
  live-streamed output tee), Loom records an exponential-backoff cooldown (or
  honors `Retry-After`). Parallel threads automatically skip cooled-down
  providers to the next fallback; if all providers are cooling, runners wait
  cleanly (interruptible by `.loom/STOP` and `--hours`) and clear cooldown on
  success.
- **Triple-Client Native Interactive Lifecycle Hooks (`hooks.py`):** `loom hooks
  install [--client claude|codex|antigravity]` merges native `PreToolUse`,
  `Stop`, and `SessionStart` hooks non-destructively into Claude Code
  (`.claude/settings.json` / `~/.claude/settings.json`), OpenAI Codex CLI
  (`.codex/hooks.json` / `$CODEX_HOME/hooks.json` or `~/.codex/hooks.json`,
  including `apply_patch` header enforcement), or Antigravity
  (`.agents/hooks.json` / `~/.gemini/config/hooks.json`, emitting strict
  protojson responses). `hooks.check_shell_command(...)` serves as the single
  source of truth shared with `agents.py` `run_shell`: `PreToolUse` blocks
  out-of-thread-root mutations, direct edits, `apply_patch` updates/deletes, or
  shell writes (including wrapped `env`/`command`/`exec`/`nice`/`nohup`/
  `timeout`/`sudo`/`xargs`/`eval`, subshells/brace groups, piped/`<<<`/heredoc
  stdin forwarding, in-place `sed`/`perl`/`awk`/`gawk`, and destructive
  `git rm`/`mv`/`checkout`/`restore`/`clean`/`reset --hard`) to sealed
  `CHARTER.md`, sealed `loom.toml`, and `.loom/`, plus code edits during
  `stepback` and new file creation during over-budget `cleanup`. `Stop` reminds
  the agent to update `STATE.md` and run `loom done` when code changed without
  closing a cycle (guarded by `stop_hook_active` / `continuationActive` and
  `terminationReason` so it never loops or hijacks cancellations). Hooks fail
  open outside Loom threads.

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
- **Operational Recovery, Diagnostics & Metrics (`ops.py`):**
  - `loom history` (alias `loom log`) prints chronological cycle records from
    `.loom/cycles.jsonl` (`--last N`, `--json`), including `[<d>s]` duration,
    `gpu:<id>`, and `tok:<in>/<out>` tags when recorded.
  - `loom answer [--next STEP] MESSAGE` unblocks a `WAITING` (or active) thread
    under `ThreadLock`: appends the researcher's decision to `## Big picture`,
    advances `## Next` so `loom up` resumes immediately, resets
    `## Waiting on the researcher` to `Nothing.`, preserves custom `STATE.md`
    sections, clears stale failed `last_run.json`, and never touches sealed
    `CHARTER.md`, `loom.toml`, or `snapshot.json`.
  - `loom rollback <N> [--dry-run]` performs a thread-scoped git checkpoint
    restore without `git reset --hard` or mutating `.git/index`: it extracts
    cycle `N`'s files strictly under `thread.root` via `git cat-file`, removes
    post-`N` project files, preserves sealed `CHARTER.md` and `loom.toml` plus
    `STATE.md` (when absent from `<sha>`), `.loom/`, `scratch/`, `ignore`,
    `.env*`, hidden files, and nested child threads, optionally creates one
    forward commit when `auto_commit = true`, appends a `"kind": "rollback"`
    ledger entry, clears stale `last_run.json`, and refreshes `.loom/snapshot.json`.
  - `loom doctor [FOLDER] [--json]` runs read-only checks on Python, `git`,
    GPUs/pool writability, cooldowns, CLIs (`shutil.which` only), API env var
    names (never secret values), `~/.loom/agents.toml`, Claude Code + Codex +
    Antigravity hooks (including stale missing-script detection via
    `hooks_health`), and thread config/seal/budget/lock health.
  - `loom report [FOLDERS...] [--json | --csv]` computes a standardized
    single-pass O(budget_files + cycles) portfolio report (without running
    `folder_size()` when `thread_gb == 0`) covering:
    - **Per-thread fields:** `thread`, `root`, `status`, `sealed`, `finished`,
      `verified`, `finished_verified`, `finished_unverified`, `cycles_total`,
      `cycles_principle`, `cycles_detail`, `cycles_stepback`, `cycles_cleanup`,
      `cycles_waiting`, `cycles_finished`, `rollbacks`, `principle_ratio`,
      `oscillations`, `stepback_code_edits`, `baseline_missing_cycles`, `files`,
      `files_budget`, `depth`, `depth_budget`, `state_lines`,
      `state_lines_budget`, `within_budget`, `budget_violations`,
      `net_loc_delta`, `net_bytes_delta`, `lines_added`, `lines_deleted`,
      `disk_peak_pct`, `commits`, `elapsed_seconds`, `gpu_config`, `running`,
      `agents`, `error`, `last_exit_code`, `last_stop_reason`,
      `total_cycle_seconds`, `median_cycle_seconds`, `total_gpu_seconds`,
      `total_tokens_in`, `total_tokens_out`.
    - **Portfolio summary:** `threads_total`, `threads_finished`,
      `threads_verified`, `finished_verified`, `finished_unverified`,
      `threads_within_budget`, `threads_running`, `threads_failed`,
      `threads_waiting`, `threads_idle`, `threads_error`, `completion_rate`,
      `budget_compliance_rate`, `cycles_total`, `rollbacks_total`,
      `baseline_missing_cycles_total`, `principle_ratio`, `oscillations_total`,
      `stepback_code_edits_total`, `total_gpu_seconds`, `total_tokens_in`,
      `total_tokens_out`, `gpu_conflicts`, `active_gpu_leases`,
      `active_cooldowns`.

## 2. Lock Ordering Invariant

All `fcntl.flock` locks are opened non-inheritable (`O_CLOEXEC`) and follow a strict acquisition hierarchy to rule out deadlocks:

1. `.loom/run.lock` (per-thread runner lock; also held by `loom rollback`)
2. `pool.lock` (brief mutex serializing atomic multi-GPU acquisition in `GpuPool.try_acquire` and static `acquire_static`, released immediately before returning)
3. `gpu-<id>.lock` (static or dynamic GPU lease, `LOCK_EX | LOCK_NB`)
4. `<cooldown>.lock` (sub-millisecond read/update of the shared cooldown file)
5. `.loom/done.lock` (brief final close serialization in `loom done` and `loom rollback`, never held during `verify_cmd`)
6. `<git-common-dir>/loom-commit.lock` (scoped `auto_commit` in `loom done` and forward-commit execution in `loom rollback`)
7. `.loom/cycles.jsonl` / `.loom/log.jsonl` (single-line append + `fsync`)

## 3. Module Map

| File | Responsibility |
|---|---|
| `skills/loom/scripts/loom.py` | Thread state, seal, snapshots, cycle-diff & `verify_cmd`, `auto_commit`, log rotation, `run`, `up`, `watch`, CLI |
| `skills/loom/scripts/ops.py` | Operational recovery & observability: `history`/`log`, `answer`, thread-scoped `rollback`, `report`, `doctor` |
| `skills/loom/scripts/agents.py` | CLI/API/App runners, live output tee, shared `~/.loom/cooldown.json` pool |
| `skills/loom/scripts/pool.py` | OS-`flock` shared GPU pool (dynamic & static leases), lock-safe status |
| `skills/loom/scripts/hooks.py` | Triple-client Claude Code, Codex & Antigravity hooks, installers, and canonical `check_shell_command` guard |
| `skills/loom/scripts/claims.py` | Optional typed claims, frozen evidence, blind falsification packets, `delta` |

## 4. Test Suite Layout

The standard-library test suite (`python3 -W default -m unittest discover -s tests`) is organized into six domain-aligned modules:

| File | Coverage |
|---|---|
| `tests/test_kernel.py` | Core `loom.py`: init, seal, brief, done, check, budgets, stepback, cleanup, containment, snapshots, auto-commit, config, run loop |
| `tests/test_agents.py` | `agents.py`: CLI presets, OpenAI/Anthropic API adapters, retries, cooldowns, token accounting, `read_file`/`write_file`/`edit_file`/`run_shell` containment |
| `tests/test_hooks.py` | `hooks.py`: Claude Code, Codex `apply_patch`, Antigravity, canonical `check_shell_command`, stdin/payload safety, install/health |
| `tests/test_pool_ops.py` | `pool.py` GPU `flock` leases, `ops.py` (`history`, `rollback`, `answer`, `report`, `doctor`), portfolio `up`/`watch`/`stop`/`status`, `install.sh` |
| `tests/test_claims.py` | Optional `claims.py`: claim store, arithmetic/evidence grounding, blind packets, verdicts, `delta`, `ack` |
| `tests/test_soak.py` | Long-horizon 50-cycle constant-space soak, log rotation, and concurrency stress tests |
