#!/usr/bin/env bash
# One thread from start to stop. A stand-in plays the agent, so this runs offline.
set -eu
cd "$(dirname "$0")"
LOOM_PY="$(cd ../.. && pwd)/skills/loom/scripts/loom.py"
loom() { python3 "$LOOM_PY" "$@"; }

rm -rf demo
loom init demo > /dev/null
cp charter.md demo/CHARTER.md
# The walkthrough should behave the same on a nearly full laptop, so the disk marks
# are moved out of the way. In real use, leave them at 80 and 90.
python3 - <<'EOF'
from pathlib import Path
path = Path("demo/loom.toml")
path.write_text(path.read_text().replace("disk_clean_at = 80", "disk_clean_at = 100")
                                .replace("disk_stop_at = 90", "disk_stop_at = 101"))
EOF
cd demo

echo "== 1. The researcher seals the charter and the budget"
loom seal

echo
echo "== 2. What an agent reads at the start of a cycle (first lines)"
loom brief | sed -n '1,6p'

echo
echo "== 3. Six cycles with nobody watching. The fifth is a step back."
loom run --pause 0 --max-cycles 6 -- python3 ../agent.py | tee ../run.log
grep -q "cycle 5 closed (stepback)" ../run.log
grep -q "stopped: 6 cycles run" ../run.log
rm ../run.log

echo
echo "== 4. An agent that sprawls is stopped"
for i in $(seq 1 12); do echo "x = $i" > "helper_$i.py"; done
loom check && exit 1 || true
loom done detail "Split the script into twelve helper modules." && exit 1 || true
rm helper_*.py
loom check

echo
echo "== 5. An agent that edits the goal is stopped"
cp CHARTER.md ../charter.keep
echo "Also compare against a transformer." >> CHARTER.md
loom check && exit 1 || true
mv ../charter.keep CHARTER.md

echo
echo "== 6. What the researcher reads"
loom threads .
