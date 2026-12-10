#!/usr/bin/env bash
# Replays one claim's life from scratch and regenerates expected/.
# Timestamps are pinned so the output is byte-for-byte reproducible.
set -u
cd "$(dirname "$0")"
LOOM="python3 ../../skills/loom/scripts/loom.py"
rm -rf .loom expected && mkdir -p expected
python3 experiment.py > /dev/null
export LOOM_NOW=2026-12-10T09:00:00Z
$LOOM init > /dev/null

# 1. A draft with wrong arithmetic never enters the system.
$LOOM assert claims/01-wrong-arithmetic.toml > expected/1-rejected.txt

# 2. The fixed draft is filed as C-0001. A falsifier gets the blind packet:
#    assertion and evidence, no narrative. It finds the overreach.
$LOOM assert claims/02-overreach.toml > /dev/null
$LOOM blind C-0001 > expected/2-blind-packet.md
export LOOM_NOW=2026-12-10T09:20:00Z
$LOOM verdict verdicts/C-0001.refuted.toml > /dev/null
$LOOM delta --thread centroid-baseline > expected/3-back-to-the-thread.md

# 3. The thread narrows the claim. It survives four attacks.
export LOOM_NOW=2026-12-10T09:40:00Z
$LOOM assert claims/03-revised.toml > /dev/null
$LOOM verdict verdicts/C-0002.survived.toml > /dev/null

# Meanwhile a second thread files a claim that is still waiting for a falsifier.
$LOOM assert claims/04-log-audit.toml > /dev/null

# 4. What the researcher reads.
export LOOM_NOW=2026-12-10T10:00:00Z
$LOOM delta > expected/4-delta.md
$LOOM delta --html expected/delta.html > /dev/null
echo "Replayed. See expected/."
