#!/usr/bin/env bash
# Replays the whole walkthrough from scratch and regenerates expected/.
# Timestamps are pinned so the output is byte-for-byte reproducible.
set -u
cd "$(dirname "$0")"
LOOM="python3 ../../skills/loom/scripts/loom.py"
rm -rf .loom expected && mkdir -p expected

python3 experiment.py > /dev/null

export LOOM_NOW=2026-12-10T09:00:00Z
$LOOM init > /dev/null

# 1. A draft with wrong arithmetic never enters the system.
$LOOM assert claims/01-wrong-arithmetic.toml --by worker-a > expected/01-rejected.txt

# 2. The fixed draft type-checks and is filed as C-0001.
export LOOM_NOW=2026-12-10T09:05:00Z
$LOOM assert claims/02-overreach.toml --by worker-a > expected/02-asserted.txt

# 3. A falsifier gets the blind packet: assertion and evidence, no narrative.
$LOOM blind C-0001 > expected/03-blind-packet.md

# 4. It finds the overreach. The claim goes back to its thread, not to you.
export LOOM_NOW=2026-12-10T09:20:00Z
$LOOM verdict verdicts/C-0001.refuted.toml --by falsifier-1 > expected/04-refuted.txt
$LOOM inbox centroid-baseline > expected/05-inbox.md

# 5. The thread revises. The narrower claim survives four attacks.
export LOOM_NOW=2026-12-10T09:40:00Z
$LOOM assert claims/03-revised.toml --by worker-a > expected/06-revised.txt
export LOOM_NOW=2026-12-10T10:00:00Z
$LOOM verdict verdicts/C-0002.survived.toml --by falsifier-2 > expected/07-survived.txt

# 6. Meanwhile: another thread files a claim, and a third asks for a decision.
export LOOM_NOW=2026-12-10T10:10:00Z
$LOOM assert claims/04-log-audit.toml --by worker-b > /dev/null
$LOOM flag separation-sweep "Sweep separation over 0.5, 1.0 and 2.0 (15 more runs), or stop at 1.5?" > /dev/null

# 7. What you read.
export LOOM_NOW=2026-12-10T10:30:00Z
$LOOM status > expected/08-status.txt
$LOOM delta > expected/09-delta.md
$LOOM delta --html expected/delta.html > /dev/null
echo "Walkthrough replayed. See expected/."
