"""Offline stand-in agent for the 4-thread x 2-GPU portfolio walkthrough.

Records exact GPU lease intervals to a shared trace file, makes one scoped
code edit per cycle, rewrites STATE.md, and finishes on cycle 3.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LOOM = [sys.executable, str(Path(__file__).resolve().parents[2] / "skills/loom/scripts/loom.py")]
STATE_TPL = """# State

## Big picture
{picture}

## Next
{next_step}

## Waiting on the researcher
Nothing.
"""


def append_trace(trace_path: Path, record: dict) -> None:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0, os.SEEK_END)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: agent.py TRACE_JSONL [PROMPT]", file=sys.stderr)
        return 2
    trace_path = Path(sys.argv[1])
    brief_res = subprocess.run([*LOOM, "brief"], capture_output=True, text=True)
    if brief_res.returncode != 0:
        sys.stderr.write(brief_res.stdout + brief_res.stderr)
        return brief_res.returncode

    first_line = brief_res.stdout.splitlines()[0]
    cycle = int(first_line.rsplit(" ", 1)[1])
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    thread = os.environ.get("LOOM_THREAD", Path.cwd().name)

    start = time.monotonic()
    time.sleep(0.2)
    end = time.monotonic()

    append_trace(trace_path, {
        "thread": thread,
        "cycle": cycle,
        "gpu": gpu,
        "pid": os.getpid(),
        "start": start,
        "end": end,
    })

    script = Path("experiment.py")
    with script.open("a", encoding="utf-8") as handle:
        handle.write(f"run(thread={thread!r}, cycle={cycle}, gpu={gpu!r})\n")

    if cycle >= 3:
        kind = "finished"
        note = f"Completed 3 experiment cycles for {thread} on pooled GPUs (last GPU {gpu})."
        picture = f"All 3 cycles finished for {thread} in one clean script."
        next_step = "Nothing."
    else:
        kind = "principle"
        note = f"Ran cycle {cycle} experiment for {thread} on pooled GPU {gpu}."
        picture = f"Completed {cycle} of 3 cycles for {thread}."
        next_step = f"Run cycle {cycle + 1} experiment for {thread}."

    Path("STATE.md").write_text(
        STATE_TPL.format(picture=picture, next_step=next_step),
        encoding="utf-8",
    )

    done_res = subprocess.run([*LOOM, "done", kind, note], capture_output=True, text=True)
    if done_res.returncode != 0:
        sys.stderr.write(done_res.stdout + done_res.stderr)
        return done_res.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
