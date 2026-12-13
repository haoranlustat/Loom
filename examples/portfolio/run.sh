#!/usr/bin/env bash
# Offline 4-thread x 2-GPU portfolio walkthrough.
# Runs in an isolated temporary directory and leaves zero files in this repository.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LOOM_PY="$REPO_ROOT/skills/loom/scripts/loom.py"
loom() { python3 "$LOOM_PY" "$@"; }

WORK="$(mktemp -d)"
cleanup() {
  if [ -d "$WORK/repo" ]; then
    python3 "$LOOM_PY" stop --force "$WORK/repo" >/dev/null 2>&1 || true
  fi
  rm -rf "$WORK"
}
trap cleanup EXIT

unset LOOM_HOME LOOM_NOW LOOM_GPU LOOM_GPU_POOL CUDA_VISIBLE_DEVICES || true
export LOOM_GPU_POOL_DIR="$WORK/gpu-pool"
export LOOM_COOLDOWN_FILE="$WORK/cooldown.json"
export LOOM_AGENTS_FILE="$WORK/agents.toml"
export LOOM_GPU_IGNORE_UTIL=1

mkdir -p "$WORK/repo"
git -C "$WORK/repo" init -q
git -C "$WORK/repo" config user.name "Loom Portfolio Demo"
git -C "$WORK/repo" config user.email "portfolio@loom.local"
git -C "$WORK/repo" config commit.gpgsign false

cat > "$WORK/repo/.gitignore" <<'EOF'
.loom/
scratch/
__pycache__/
EOF

echo "== 1. Initialize and seal 4 threads in one shared git repository"
for name in t1 t2 t3 t4; do
  tdir="$WORK/repo/$name"
  loom init "$tdir" >/dev/null
  cat > "$tdir/CHARTER.md" <<EOF
# Charter

Only the researcher edits this file. After every edit, run \`loom seal\`.

## Goal
Run a 3-cycle experiment for $name using a shared 2-GPU pool without colliding with sibling threads.

## Question
Does $name finish all 3 cycles cleanly within budget under shared GPU leasing?

## Done when
All 3 cycles are recorded in experiment.py and the thread closes as finished.

## Not doing
Extra helper modules or multi-directory sprawl.
EOF
  cat > "$tdir/loom.toml" <<'EOF'
[budget]
files = 12
depth = 2
state_lines = 120

[cycle]
step_back_every = 5
detail_streak = 3
auto_commit = true

[resources]
disk_clean_at = 101
disk_stop_at = 101
scratch = "scratch"

ignore = ["data", "results", "checkpoints", "wandb", "venv", "node_modules"]
EOF
  loom seal --home "$tdir" >/dev/null
done

git -C "$WORK/repo" add .gitignore t1 t2 t3 t4
git -C "$WORK/repo" commit -q --no-verify -m "init 4-thread portfolio"

echo
echo "== 2. Launch 4 threads sharing 2 GPUs (0,1) via OS-flock pool"
loom up "$WORK/repo" --gpu-pool 0,1 --pause 0 --max-cycles 3 -- \
  python3 "$SCRIPT_DIR/agent.py" "$WORK/trace.jsonl"

echo
echo "== 3. Watch portfolio until all 4 threads finish"
loom watch "$WORK/repo" --interval 0.2
loom watch "$WORK/repo" --once >/dev/null

echo
echo "== 4. Inspect portfolio report, doctor, history, and rollback --dry-run"
loom report "$WORK/repo"
REPORT_JSON="$(loom report "$WORK/repo" --json)"
REPORT_CSV="$(loom report "$WORK/repo" --csv)"
DOCTOR_JSON="$(loom doctor "$WORK/repo/t1" --json)"
HISTORY_OUT="$(loom history --home "$WORK/repo/t1")"
ROLLBACK_DRY="$(loom rollback --home "$WORK/repo/t1" 1 --dry-run)"

echo "$HISTORY_OUT"
echo "$ROLLBACK_DRY"

echo
echo "== 5. Verify GPU mutual exclusion, zero leftover locks, and report invariants"
python3 - "$WORK/trace.jsonl" "$LOOM_GPU_POOL_DIR" "$REPO_ROOT/skills/loom/scripts/pool.py" \
  "$REPORT_JSON" "$REPORT_CSV" "$DOCTOR_JSON" "$HISTORY_OUT" "$ROLLBACK_DRY" <<'PY'
import csv
import importlib.util
import io
import json
import sys
from pathlib import Path

trace_path = Path(sys.argv[1])
pool_dir = Path(sys.argv[2])
pool_py = Path(sys.argv[3])
report_data = json.loads(sys.argv[4])
report_csv_text = sys.argv[5]
doctor_data = json.loads(sys.argv[6])
history_out = sys.argv[7]
rollback_dry = sys.argv[8]

# 1. Verify trace intervals: 4 threads x 3 cycles, zero same-GPU overlap, both GPUs used.
records = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
assert len(records) == 12, f"expected 12 trace records, got {len(records)}"
threads_seen = {r["thread"] for r in records}
assert threads_seen == {"t1", "t2", "t3", "t4"}, f"unexpected threads: {threads_seen}"

by_gpu: dict[str, list[dict]] = {}
for rec in records:
    assert rec["gpu"] in ("0", "1"), f"unexpected GPU id: {rec['gpu']!r}"
    assert rec["end"] > rec["start"], f"invalid interval: {rec}"
    by_gpu.setdefault(rec["gpu"], []).append(rec)

assert set(by_gpu.keys()) == {"0", "1"}, f"expected both GPUs 0 and 1 used, got {sorted(by_gpu)}"

for gid, intervals in by_gpu.items():
    intervals.sort(key=lambda r: (r["start"], r["end"]))
    for prev, cur in zip(intervals, intervals[1:]):
        assert prev["end"] <= cur["start"], (
            f"overlapping GPU {gid} lease detected: {prev} vs {cur}"
        )

# Sweep-line check: max active intervals across all GPUs <= 2.
events = []
for rec in records:
    events.append((rec["start"], 1))
    events.append((rec["end"], -1))
events.sort(key=lambda e: (e[0], e[1]))
active = max_active = 0
for _ts, delta in events:
    active += delta
    max_active = max(max_active, active)
assert max_active <= 2, f"max concurrent GPU usage exceeded 2: {max_active}"

# 2. Verify zero leftover GPU pool locks.
spec = importlib.util.spec_from_file_location("_demo_pool", pool_py)
pool_mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pool_mod
spec.loader.exec_module(pool_mod)
leases = pool_mod.pool_status(pool_dir, ["0", "1"])
held = {gid: info for gid, info in leases.items() if info is not None}
assert not held, f"leftover GPU locks remain held: {held}"

# 3. Verify report JSON and CSV invariants.
summary = report_data["summary"]
assert summary["threads_total"] == 4, summary
assert summary["threads_finished"] == 4, summary
assert summary["budget_compliance_rate"] == 1.0, summary
assert summary["gpu_conflicts"] == 0, summary
assert summary["active_gpu_leases"] == 0, summary

csv_rows = list(csv.DictReader(io.StringIO(report_csv_text)))
assert len(csv_rows) == 4, f"expected 4 CSV rows, got {len(csv_rows)}"
assert all(row["status"] == "finished" for row in csv_rows), csv_rows

# 4. Verify doctor, history, and rollback --dry-run outputs.
assert doctor_data["ok"] is True, doctor_data
assert doctor_data["thread"] and doctor_data["thread"].endswith("/t1"), doctor_data
for marker in ("c1", "c2", "c3"):
    assert marker in history_out, f"missing {marker} in history output:\n{history_out}"
assert "experiment.py" in rollback_dry, f"expected experiment.py in rollback dry-run:\n{rollback_dry}"

print(
    f"Verified: 4/4 threads finished, 0 overlapping GPU intervals across GPUs 0 & 1 "
    f"(peak concurrency {max_active}), 0 leftover locks, report/doctor/history/rollback OK."
)
PY
