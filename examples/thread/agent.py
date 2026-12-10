"""A stand-in for a coding agent, so the walkthrough runs offline in a second.

It does what a real agent is asked to do each cycle: read the brief, do what the
brief says, write the next step into STATE.md, close the cycle. A real agent is
started the same way: `loom run --agent claude`, `codex`, `agy`, `grok`, `dsh`,
`deepseek`, `xai`, `openai`, `gemini`, `anthropic`, or `app`.
"""
import subprocess
import sys
from pathlib import Path

LOOM = [sys.executable, str(Path(__file__).resolve().parents[2] / "skills/loom/scripts/loom.py")]
STATE = """# State

## Big picture
{picture}

## Next
{next}

## Waiting on the researcher
Nothing.
"""

brief = subprocess.run([*LOOM, "brief"], capture_output=True, text=True).stdout
cycle = int(brief.splitlines()[0].rsplit(" ", 1)[1])
script = Path("experiment.py")

if "This cycle: step back" in brief:
    kind = "stepback"
    note = "Seeds 0 to 3 are in; the open question is only the fifth seed and the table."
    picture = "Four of five seeds run in one script. Nothing to delete."
    following = "Run seed 4 and print the table."
else:
    kind = "principle"
    seed = len(script.read_text().splitlines()) if script.exists() else 0
    with script.open("a") as handle:  # one file for the whole project
        handle.write(f"run(seed={seed})\n")
    note = f"Ran seed {seed} for both classifiers in experiment.py."
    picture = f"{seed + 1} seeds run in one script."
    following = f"Run seed {seed + 1}."

Path("STATE.md").write_text(STATE.format(picture=picture, next=f"{following} (after cycle {cycle})"))
subprocess.run([*LOOM, "done", kind, note], capture_output=True)
