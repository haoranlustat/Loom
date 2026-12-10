#!/usr/bin/env python3
"""Loom: keep research agents on the goal, simple, within resources, and working.

One file, standard library only, Python 3.11+. A thread is a folder with a CHARTER.md.

The researcher runs:
  loom init [FOLDER]         start a thread: CHARTER.md, STATE.md, loom.toml, scratch/
  loom seal                  freeze the charter and the budget
  loom run -- AGENT ...      run cycle after cycle with a headless agent command
  loom threads [FOLDER ...]  one short block per thread: where it is, what it asks
  loom status                disk, GPU, CPU and the largest folders

An agent runs, every cycle:
  loom brief                 what this cycle must be, with the charter and the state
  loom done KIND "NOTE"      close the cycle: principle, detail, cleanup, stepback,
                             finished or waiting
  loom check                 the seal, the budget and the disk, as an exit code

Optional, for a result that has to be trusted:
  loom assert claim.toml     type-check a claim, freeze its evidence, file it
  loom blind [ID]            print the blind packet for a claim (no ID: list what is waiting)
  loom verdict verdict.toml  type-check and file a falsifier's verdict
  loom delta [--html F] [--thread T] [--all]
  loom ack                   mark the delta as read
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import hashlib
import html
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import tomllib
from pathlib import Path

__version__ = "0.2.0"

STORE = ".loom"
MIN_ATTACKS = 3        # failed attacks a claim needs on record before it may survive
STUCK_AFTER = 3        # refutations in a row before a thread is shown as stuck
MAX_SLICE_BYTES = 65536
CLAIM_KEYS = {"thread", "assertion", "scope", "weakest_point", "narrative", "evidence", "derived"}
DODGES = {"none", "n/a", "na", "nothing", "no weakness", "no weaknesses", "unknown", "tbd", "-"}


class LoomError(Exception):
    pass


def now() -> str:
    return os.environ.get("LOOM_NOW") or \
        _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def flat(value) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def clip(value: str, limit: int = 240) -> str:
    return value if len(value) <= limit else value[: limit - 1] + "…"


def load_toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LoomError(f"file not found: {path}")
    except tomllib.TOMLDecodeError as exc:
        raise LoomError(f"{path} is not valid TOML: {exc}")


# ---------------------------------------------------------------------------
# the thread: one folder with a charter, a state file and a budget
# ---------------------------------------------------------------------------

CHARTER, STATE, CONFIG = "CHARTER.md", "STATE.md", "loom.toml"
WORK = ("principle", "detail")
KINDS = {
    "principle": "changed the method or the experiment, or ran an experiment that decides something",
    "detail": "anything else that adds: options, logging, plots, polish, refactoring",
    "cleanup": "deleted or merged files, freed disk, shortened STATE.md",
    "stepback": "wrote no code; re-read the charter and re-planned",
    "finished": "the charter's \"Done when\" is met",
    "waiting": "nothing can move until the researcher answers",
}
DEFAULTS = {
    "budget": {"files": 12, "depth": 2, "state_lines": 120},
    "cycle": {"step_back_every": 5, "detail_streak": 3},
    "resources": {"disk_clean_at": 80, "disk_stop_at": 90, "scratch": "scratch"},
    "ignore": ["data", "results", "checkpoints", "wandb", "venv", "node_modules"],
}
CHARTER_SECTIONS = ("goal", "question", "done when", "not doing")

CHARTER_TEMPLATE = """# Charter

Only the researcher edits this file. After every edit, run `loom seal`.

## Goal
<What this thread is for, in one or two sentences.>

## Question
<The one question the work must answer.>

## Done when
<What you would need to see to call it finished.>

## Not doing
<What is out of scope, however tempting.>
"""

STATE_TEMPLATE = """# State

The only memory this thread keeps. Rewrite it each cycle; never append to it.

## Big picture
Nothing has been done yet.

## Next
Read the charter and decide the first step.

## Waiting on the researcher
Nothing.
"""

CONFIG_TEMPLATE = """# Loom budget for this thread. Only the researcher edits it; then run `loom seal`.

[budget]
files = 12          # files the project may hold (loom's own files and ignored folders excluded)
depth = 2           # folder levels below the project root
state_lines = 120   # STATE.md is the thread's only memory, and it stays short

[cycle]
step_back_every = 5 # every fifth cycle is a step back: no code, only the big picture
detail_streak = 3   # three detail cycles in a row also force a step back

[resources]
disk_clean_at = 80  # percent full: the next cycle may only clean up
disk_stop_at = 90   # percent full: `loom run` stops
scratch = "scratch" # temporary files go here and may be deleted at any time

# Folders that hold data and outputs, not code. They are not counted against the budget.
ignore = ["data", "results", "checkpoints", "wandb", "venv", "node_modules"]
"""

STEPBACK_TEXT = """Write no code and run no experiments in this cycle.

1. Read the charter again, slowly.
2. Look at the whole project: every file, and the last cycles listed below.
3. Rewrite "Big picture" in STATE.md so that it answers three questions:
   - What is the biggest unknown between here and "Done when"?
   - Were the last cycles aimed at it? If not, say what to drop.
   - What in this project can be deleted or merged?
4. Set "Next" to the one step that attacks the biggest unknown.

Close the cycle with
    {loom} done stepback "<what changed in the plan>"
If "Done when" is already met, close with
    {loom} done finished "<what shows it>\""""

CLEANUP_TEXT = """Do nothing else until these are fixed. Delete and merge; do not add.

{problems}

Close the cycle with
    {loom} done cleanup "<what you removed>\""""

WORK_TEXT = """Do the step under "Next" in STATE.md. One step, the smallest that moves toward
"Done when".

Before you write anything, decide which kind of step it is:
- principle: it changes the method or the experiment, or runs an experiment that
  decides something.
- detail: anything else that adds (options, logging, plots, polish, refactoring).
If it is a detail, ask whether the goal needs it. Most of the time it does not.

While you work:
- Edit an existing file before you create a new one. One notebook or one script is
  the right size for most projects.
- Temporary files go in {scratch}/ and nowhere else.
- If a GPU is idle and an experiment is ready, start it first.
- If you need the researcher, write the question under "Waiting on the researcher"
  in STATE.md and take the next step you can do without them. Do not stop to ask.

When the step is done, rewrite STATE.md (the new "Next"; "Big picture" if it
changed), then close the cycle with
    {loom} done principle "<one sentence: how this moved toward the goal>"
or  {loom} done detail "<the same>\""""

RUN_PROMPT = ("You are working on one research thread managed by Loom. In this folder, run "
              "`{loom} brief` and do exactly what it says for this cycle: one cycle, then "
              "stop. Close the cycle with `{loom} done` as the brief describes. Nobody is "
              "watching, so do not ask questions; the brief says what to do when you need "
              "the researcher.")


def me() -> str:
    """How to call this script from a shell, whatever name it was installed under."""
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))}"


def sections(text: str) -> dict[str, str]:
    found, name = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            name = line[3:].strip().lower()
            found[name] = []
        elif name is not None:
            found[name].append(line)
    return {key: "\n".join(body).strip() for key, body in found.items()}


def blank(body: str | None) -> bool:
    text = flat(body or "").strip(".").lower()
    return text in ("", "nothing", "none", "-", "n/a") or text.startswith("<")


def first_line(body: str | None) -> str:
    """The first sentence-sized piece of a section: its first list item or paragraph."""
    paragraph = []
    for line in (body or "").strip().splitlines():
        if not line.strip() or (paragraph and line.lstrip()[:2] in ("- ", "* ")):
            break
        paragraph.append(line.strip(" -*"))
    return clip(" ".join(paragraph), 110)


def human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def ago(stamp: str) -> str:
    try:
        then = _dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
        minutes = int((_dt.datetime.strptime(now(), "%Y-%m-%dT%H:%M:%SZ") - then).total_seconds() // 60)
    except ValueError:
        return stamp
    if minutes < 1:
        return "just now"
    if minutes < 90:
        return f"{minutes} min ago"
    return f"{minutes // 60} h ago" if minutes < 48 * 60 else f"{minutes // 1440} days ago"


# The machine. Each probe is a plain function so a test can replace it.

def disk(path: Path) -> tuple[int, int]:
    """Percent of the disk in use, and bytes free."""
    usage = shutil.disk_usage(path)
    return round(100 * (usage.total - usage.free) / usage.total), usage.free


def gpus() -> list[dict]:
    tool = shutil.which("nvidia-smi")
    if not tool:
        return []
    try:
        table = subprocess.run(
            [tool, "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in table.splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        try:
            found.append({"index": cells[0], "busy": int(float(cells[1])),
                          "used": float(cells[2]) * 2 ** 20, "total": float(cells[3]) * 2 ** 20})
        except (ValueError, IndexError):
            continue
    return found


def folder_size(path: Path) -> int:
    total = 0
    for folder, _dirs, names in os.walk(path, onerror=lambda _error: None):
        for name in names:
            try:
                total += os.lstat(os.path.join(folder, name)).st_size
            except OSError:
                pass
    return total


def gpu_lines(found: list[dict]) -> list[str]:
    lines = []
    for gpu in found:
        if gpu["busy"] < 10:
            lines.append(f"GPU {gpu['index']}  idle. Start the next experiment on it.")
        else:
            lines.append(f"GPU {gpu['index']}  {gpu['busy']}% busy, "
                         f"{human(gpu['used'])} of {human(gpu['total'])} memory")
    return lines


class Thread:
    def __init__(self, start: str | None = None):
        here = Path(start).expanduser().resolve() if start else Path.cwd().resolve()
        for folder in ([here] if start else [here, *here.parents]):
            if (folder / CHARTER).is_file():
                self.root, self.store = folder, folder / STORE
                return
        raise LoomError(f"no {CHARTER} here; run `loom init` to start a thread")

    def text(self, name: str) -> str:
        path = self.root / name
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def config(self) -> dict:
        merged = {key: dict(value) if isinstance(value, dict) else list(value)
                  for key, value in DEFAULTS.items()}
        given = load_toml(self.root / CONFIG) if (self.root / CONFIG).is_file() else {}
        for key, value in given.items():
            if isinstance(merged.get(key), dict) and isinstance(value, dict):
                merged[key].update(value)
            else:
                merged[key] = value
        return merged

    def cycles(self) -> list[dict]:
        path = self.store / "cycles.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]

    def fingerprint(self) -> str:
        return hashlib.sha256((self.text(CHARTER) + "\0" + self.text(CONFIG)).encode()).hexdigest()

    def seal(self) -> str:
        path = self.store / "seal.json"
        if not path.is_file():
            return "unsealed"
        return "sealed" if json.loads(path.read_text())["sha"] == self.fingerprint() else "changed"

    def files(self) -> list[Path]:
        """Every file that counts against the budget, relative to the thread's root."""
        config = self.config()
        skipped = set(config["ignore"]) | {config["resources"]["scratch"]}
        found = []
        for folder, dirs, names in os.walk(self.root):
            inside = Path(folder).relative_to(self.root)
            dirs[:] = sorted(d for d in dirs if not d.startswith((".", "__"))
                             and (inside / d).as_posix() not in skipped
                             and not (Path(folder) / d / CHARTER).is_file())  # another thread
            for name in sorted(names):
                if name.startswith(".") or (inside == Path(".") and name in (CHARTER, STATE, CONFIG)):
                    continue
                found.append(inside / name)
        return found


def inspect(thread: Thread) -> dict:
    """What can be checked without judgment: the seal, the budget, the state file, the disk."""
    config = thread.config()
    budget, scratch = config["budget"], config["resources"]["scratch"]
    sealed, blocking, untidy = thread.seal(), [], []
    if sealed == "unsealed":
        blocking.append(f"{CHARTER} is not sealed. The researcher fills it in and runs `loom seal`.")
    elif sealed == "changed":
        blocking.append(f"{CHARTER} or {CONFIG} changed after it was sealed. Only the researcher "
                        "edits them: put the change back, or the researcher runs `loom seal`.")
    files = thread.files()
    depth = max((len(path.parts) - 1 for path in files), default=0)
    if len(files) > budget["files"]:
        untidy.append(f"{len(files)} files; the budget is {budget['files']}. "
                      "Delete or merge files before adding anything.")
    if depth > budget["depth"]:
        deepest = max(files, key=lambda path: len(path.parts)).as_posix()
        untidy.append(f"Folders go {depth} levels deep ({deepest}); the budget is "
                      f"{budget['depth']}. Flatten them.")
    state = thread.text(STATE)
    lines = len(state.splitlines())
    if not state.strip():
        blocking.append(f"{STATE} is missing. Write it: Big picture, Next, Waiting on the researcher.")
    elif blank(sections(state).get("next")):
        blocking.append(f'{STATE} has nothing under "## Next". Write the one next step.')
    if lines > budget["state_lines"]:
        untidy.append(f"{STATE} is {lines} lines; the limit is {budget['state_lines']}. Rewrite it "
                      "shorter: keep what the next cycle needs, drop the history.")
    used, free = disk(thread.root)
    cleaned_at = max((c.get("disk", 0) for c in thread.cycles() if c["kind"] == "cleanup"),
                     default=-1)  # a clean-up is asked for again only once the disk is fuller
    if used >= config["resources"]["disk_stop_at"]:
        untidy.append(f"The disk is {used}% full. Stop writing. Free space now, starting "
                      f"with {scratch}/.")
    elif used >= config["resources"]["disk_clean_at"] and used > cleaned_at:
        untidy.append(f"The disk is {used}% full. Free space before any other work, starting "
                      f"with {scratch}/.")
    facts = (f"{len(files)} of {budget['files']} files, {depth} of {budget['depth']} folder "
             f"levels, {STATE} {lines} of {budget['state_lines']} lines, disk {used}% full "
             f"({human(free)} free)")
    return {"sealed": sealed, "blocking": blocking, "untidy": untidy, "facts": facts,
            "disk": used, "stop_at": config["resources"]["disk_stop_at"]}


def next_step(thread: Thread) -> str:
    """A fingerprint of the "Next" section, to tell whether a cycle moved it."""
    body = flat(sections(thread.text(STATE)).get("next", ""))
    return hashlib.sha256(body.encode()).hexdigest()[:12]


def step_back_due(thread: Thread) -> str | None:
    rule = thread.config()["cycle"]
    since = streak = 0
    for cycle in thread.cycles():
        if cycle["kind"] == "stepback":
            since = streak = 0
        elif cycle["kind"] in WORK:
            since += 1
            streak = streak + 1 if cycle["kind"] == "detail" else 0
    if streak >= rule["detail_streak"]:
        return f"{streak} detail cycles in a row"
    if since >= rule["step_back_every"] - 1:
        return f"{since} cycles of work since the last step back"
    return None


def render_brief(thread: Thread) -> str:
    report, cycles, due = inspect(thread), thread.cycles(), step_back_due(thread)
    scratch = thread.config()["resources"]["scratch"]
    out = [f"# Loom brief: cycle {len(cycles) + 1}", ""]
    if report["sealed"] != "sealed":
        return "\n".join(out + ["## Stop", "", report["blocking"][0],
                                "Do no work on this thread until that is done.", ""])
    problems = report["blocking"] + report["untidy"]
    if problems:
        out += ["## This cycle: clean up", "",
                CLEANUP_TEXT.format(loom=me(), problems="\n".join(f"- {p}" for p in problems))]
    elif due:
        out += ["## This cycle: step back", "", f"A step back is due: {due}.", "",
                STEPBACK_TEXT.format(loom=me())]
    else:
        out += ["## This cycle: one step of work", "", WORK_TEXT.format(loom=me(), scratch=scratch)]
    out += ["", "## Charter (fixed; you do not edit it)", ""]
    for name in CHARTER_SECTIONS:
        out += [f"**{name.capitalize()}.** {flat(sections(thread.text(CHARTER)).get(name, ''))}", ""]
    state = thread.text(STATE)
    state = state[state.find("## "):] if "## " in state else state  # drop the file's own title
    out += ["## State", "", state.strip().replace("\n## ", "\n### ").replace("## ", "### ", 1),
            "", "## Where things stand", "",
            f"- {report['facts']}"]
    out += [f"- {line}" for line in gpu_lines(gpus())]
    for cycle in cycles[-5:]:
        out.append(f"- cycle {cycle['n']}, {cycle['kind']}: {cycle['note']}")
    return "\n".join(out) + "\n"


def cmd_brief(args) -> int:
    sys.stdout.write(render_brief(Thread(args.home)))
    return 0


def cmd_check(args) -> int:
    thread = Thread(args.home)
    report, due = inspect(thread), step_back_due(thread)
    problems = report["blocking"] + report["untidy"]
    print(report["facts"])
    for problem in problems:
        print(f"- {problem}")
    if due and not problems:
        print(f"The next cycle is a step back: {due}.")
    if not problems:
        print("Within budget.")
    return 1 if problems else 0


def cmd_seal(args) -> int:
    thread = Thread(args.home)
    charter = sections(thread.text(CHARTER))
    empty = [name for name in CHARTER_SECTIONS if blank(charter.get(name))]
    if empty:
        print(f"Not sealed. {CHARTER} still needs: " + ", ".join(n.capitalize() for n in empty) + ".")
        return 1
    thread.config()  # a broken loom.toml should fail here, not in the middle of a run
    thread.store.mkdir(exist_ok=True)
    (thread.store / "seal.json").write_text(
        json.dumps({"ts": now(), "sha": thread.fingerprint()}) + "\n")
    print(f"Sealed. Agents can read {CHARTER} and {CONFIG}; a change to either now shows up "
          "in `loom check`.")
    return 0


def cmd_done(args) -> int:
    thread = Thread(args.home)
    kind, note = args.kind, flat(args.note)
    report, due = inspect(thread), step_back_due(thread)
    refusal = []
    if len(note.split()) < 3:
        refusal.append("Say in one sentence how this cycle moved toward the goal.")
    refusal += report["blocking"]
    if kind in WORK:
        refusal += report["untidy"]
        if due:
            refusal.append(f"This cycle had to be a step back ({due}). Do the step back now and "
                           "close it with `loom done stepback`.")
    cycles = thread.cycles()
    previous = cycles[-1].get("next") if cycles else \
        hashlib.sha256(flat(sections(STATE_TEMPLATE)["next"]).encode()).hexdigest()[:12]
    if kind in (*WORK, "stepback") and next_step(thread) == previous:
        refusal.append(f'"## Next" in {STATE} is the same as before this cycle. Write the step '
                       "that comes after this one, so the next cycle can start without you.")
    if kind == "waiting" and blank(sections(thread.text(STATE)).get("waiting on the researcher")):
        refusal.append(f'Write the question under "## Waiting on the researcher" in {STATE} first.')
    if refusal:
        print("Not recorded.")
        for line in refusal:
            print(f"- {line}")
        return 1
    number = len(cycles) + 1
    with open(thread.store / "cycles.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"n": number, "ts": now(), "kind": kind, "note": note,
                                 "disk": report["disk"], "next": next_step(thread)}) + "\n")
    print(f"Cycle {number} recorded ({kind}).")
    upcoming = step_back_due(thread)
    if upcoming and kind not in ("finished", "waiting"):
        print(f"The next cycle is a step back: {upcoming}.")
    return 0


def cmd_status(args) -> int:
    try:
        root = Thread(args.home).root
    except LoomError:
        root = Path(args.home or ".").expanduser().resolve()
    config = Thread(str(root)).config() if (root / CHARTER).is_file() else DEFAULTS
    limits = config["resources"]
    used, free = disk(root)
    note = "stop writing" if used >= limits["disk_stop_at"] else \
        "clean up first" if used >= limits["disk_clean_at"] else "fine"
    print(f"Disk   {used}% full, {human(free)} free: {note} "
          f"(clean at {limits['disk_clean_at']}%, stop at {limits['disk_stop_at']}%)")
    found = gpus()
    for line in gpu_lines(found) or ["GPU    none found"]:
        print(line)
    try:
        print(f"CPU    load {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores")
    except (AttributeError, OSError):
        pass
    sizes = sorted(((folder_size(child), child.name) for child in root.iterdir()
                    if child.is_dir() and not child.is_symlink()), reverse=True)[:6]
    if sizes:
        print(f"Largest folders in {root}")
        for size, name in sizes:
            mark = "  (temporary: delete freely)" if name == limits["scratch"] else ""
            print(f"  {human(size):>10}  {name}{mark}")
    return 0


def describe(thread: Thread) -> list[str]:
    cycles, report = thread.cycles(), inspect(thread)
    state, charter = sections(thread.text(STATE)), sections(thread.text(CHARTER))
    last = cycles[-1] if cycles else None
    head = f"{thread.root.name}: " + (f"cycle {last['n']}, {ago(last['ts'])}, {last['kind']}"
                                      if last else "not started")
    out = [head, f"  goal  {first_line(charter.get('goal'))}"]
    if last:
        out.append(f"  last  {clip(last['note'], 110)}")
    out.append(f"  next  {first_line(state.get('next'))}")
    asks = state.get("waiting on the researcher")
    if not blank(asks):
        out += [f"  asks  {line.strip(' -*')}" for line in asks.splitlines() if line.strip(" -*")]
    out += [f"  !     {problem}" for problem in report["blocking"] + report["untidy"]]
    return out


def cmd_threads(args) -> int:
    folders = [Path(folder).expanduser().resolve() for folder in (args.folders or ["."])]
    roots = []
    for folder in folders:
        candidates = [folder, *sorted(p for p in folder.iterdir() if p.is_dir())] \
            if folder.is_dir() else []
        roots += [c for c in candidates if (c / CHARTER).is_file() and c not in roots]
    if not roots:
        print("No threads here. A thread is a folder with a CHARTER.md; `loom init NAME` makes one.")
        return 1
    for root in roots:
        print("\n".join(describe(Thread(str(root)))) + "\n")
    used, free = disk(roots[0])
    print(f"Disk {used}% full, {human(free)} free.")
    for line in gpu_lines(gpus()):
        print(line)
    return 0


def cmd_run(args) -> int:
    thread = Thread(args.home)
    command = [part for part in args.agent if part != "--"] if args.agent else []
    if not command:
        raise LoomError("give the agent's headless command after --, for example: "
                        "loom run -- claude -p")
    if thread.seal() != "sealed":
        raise LoomError(inspect(thread)["blocking"][0])
    prompt = RUN_PROMPT.format(loom=me())
    if any("{prompt}" in part for part in command):
        command = [part.replace("{prompt}", prompt) for part in command]
    else:
        command = command + [prompt]
    stop_file, started, unclosed = thread.store / "STOP", time.monotonic(), 0
    stop_file.unlink(missing_ok=True)

    def say(text: str) -> None:
        print(f"[loom] {text}", flush=True)

    for _ in range(args.max_cycles):
        report = inspect(thread)
        if stop_file.exists():
            say("stopped: .loom/STOP is present.")
            return 0
        if report["sealed"] != "sealed":
            say("stopped: " + report["blocking"][0])
            return 1
        if report["disk"] >= report["stop_at"]:
            say(f"stopped: the disk is {report['disk']}% full. Free space, then run again.")
            return 1
        if args.hours and time.monotonic() - started > args.hours * 3600:
            say(f"stopped: {args.hours:g} hours are up.")
            return 0
        before = len(thread.cycles())
        say(f"cycle {before + 1}: starting {command[0]}")
        try:
            subprocess.run(command, cwd=thread.root)
        except FileNotFoundError:
            raise LoomError(f"cannot run {command[0]}: not found")
        except KeyboardInterrupt:
            say("stopped by you.")
            return 0
        cycles = thread.cycles()
        if len(cycles) == before:
            unclosed += 1
            if unclosed >= 3:
                say("stopped: the agent ended three times without closing a cycle. "
                    "Run `loom brief` yourself to see what it was asked to do.")
                return 1
        else:
            unclosed = 0
            last = cycles[-1]
            say(f"cycle {last['n']} closed ({last['kind']}): {last['note']}")
            if last["kind"] == "finished":
                say("stopped: the thread reports the charter's \"Done when\" is met.")
                return 0
            if last["kind"] == "waiting":
                say(f"stopped: the thread is waiting on you. See {STATE}.")
                return 0
        time.sleep(args.pause)
    say(f"stopped: {args.max_cycles} cycles run. Run again to continue.")
    return 0


def start_thread(root: Path) -> list[str]:
    root.mkdir(parents=True, exist_ok=True)
    made = []
    for name, body in ((CHARTER, CHARTER_TEMPLATE), (STATE, STATE_TEMPLATE), (CONFIG, CONFIG_TEMPLATE)):
        if not (root / name).exists():
            (root / name).write_text(body, encoding="utf-8")
            made.append(name)
    (root / DEFAULTS["resources"]["scratch"]).mkdir(exist_ok=True)
    return made


# ---------------------------------------------------------------------------
# Optional from here on: claims, for a result that has to be trusted.
# A result is a claim; the checker is blind; the researcher reads what survived.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# numbers: every measured figure in an assertion must come from the evidence
# ---------------------------------------------------------------------------

NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
FIGURE_RE = re.compile(r"(?<![A-Za-z_.\d])(\d+\.\d+|\d+)(\s?%)?")
FUNCTIONS = {"abs": abs, "min": min, "max": max, "round": round, "sqrt": math.sqrt,
             "sum": lambda *xs: math.fsum(xs), "mean": lambda *xs: statistics.fmean(xs),
             "median": lambda *xs: statistics.median(xs),
             "stdev": lambda *xs: statistics.stdev(xs)}


def places(literal: str) -> int:
    literal = literal.rstrip("%").strip()
    return len(literal.split(".")[1]) if "." in literal else 0


def measured(assertion: str) -> list[str]:
    """Decimals and percentages count as measurements. Bare integers do not."""
    found = []
    for match in FIGURE_RE.finditer(assertion):
        if re.search(r"[A-Za-z]-$", assertion[: match.start()]):  # names such as GPT-4.1
            continue
        if "." in match.group(1) or match.group(2):
            found.append(match.group(1) + ("%" if match.group(2) else ""))
    return found


def grounded(figure: str, pool: list[float]) -> bool:
    """Some evidence number rounds to this figure (a percentage may match a proportion)."""
    value = float(figure.rstrip("%"))
    tolerance = 0.5 * 10 ** (-places(figure)) + 1e-12
    return any(abs(abs(n) - value) <= tolerance or
               (figure.endswith("%") and abs(abs(n) * 100 - value) <= tolerance) for n in pool)


def safe_eval(expression: str) -> float:
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -walk(node.operand) if isinstance(node.op, ast.USub) else walk(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow) and abs(right) <= 10:
                return left ** right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in FUNCTIONS and not node.keywords:
            return FUNCTIONS[node.func.id](*[walk(arg) for arg in node.args])
        raise ValueError("only numbers, + - * / **, parentheses and "
                         + ", ".join(sorted(FUNCTIONS)) + " are allowed")
    return float(walk(ast.parse(expression.strip(), mode="eval")))


# ---------------------------------------------------------------------------
# the store: immutable records in a folder; every state is derived from them
# ---------------------------------------------------------------------------

class Loom:
    def __init__(self, explicit: str | None = None):
        start = explicit or os.environ.get("LOOM_HOME")
        if start:
            candidates = [Path(start).expanduser().resolve()]
        else:
            here = Path.cwd().resolve()
            candidates = [here, *here.parents]
        for folder in candidates:
            if (folder / STORE).is_dir():
                self.dir = folder / STORE
                return
        raise LoomError("no .loom/ store found; run `loom init`, or set LOOM_HOME")

    def _records(self, folder: str) -> dict[str, dict]:
        found = {}
        for path in sorted((self.dir / folder).glob("C-*.json")):
            try:
                found[path.stem] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue  # an id another agent has reserved and is still writing
        return found

    def log(self, **event) -> None:
        with open(self.dir / "log.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": now(), **event}) + "\n")

    def events(self) -> list[dict]:
        lines = (self.dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
        return [{"seq": i, **json.loads(line)} for i, line in enumerate(lines, start=1)]

    def cursor(self) -> int:
        marker = self.dir / "seen.json"
        return json.loads(marker.read_text())["seq"] if marker.is_file() else 0

    def state(self) -> dict:
        claims, verdicts = self._records("claims"), self._records("verdicts")
        status = {i: verdicts[i]["outcome"] if i in verdicts else "asserted" for i in claims}
        return {"claims": claims, "verdicts": verdicts, "status": status}


# ---------------------------------------------------------------------------
# claims: a result is a claim, not a report
# ---------------------------------------------------------------------------

def read_slice(item: dict, tag: str, problems: list[str]) -> dict | None:
    raw = flat(item.get("path"))
    path = Path(raw).expanduser()
    if not raw or not path.is_file():
        problems.append(f"{tag}: evidence file not found: {raw or '(no path)'}")
        return None
    blob = path.read_bytes()
    record = {"path": raw, "sha256": hashlib.sha256(blob).hexdigest()}
    try:
        body = blob.decode("utf-8").rstrip("\n")
    except UnicodeDecodeError:
        if item.get("lines") or item.get("quote"):
            problems.append(f"{tag}: {raw} is binary; `lines` and `quote` need a text file")
            return None
        return {**record, "binary": True, "text": "", "source": str(path)}
    rows = body.splitlines()
    if item.get("lines") is not None:
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", str(item["lines"]))
        first = int(match.group(1)) if match else 0
        last = int(match.group(2) or first) if match else 0
        if not 1 <= first <= last <= len(rows):
            problems.append(f"{tag}: bad line range {item['lines']!r} "
                            f"({raw} has {len(rows)} lines)")
            return None
        record["lines"] = f"{first}-{last}"
        body = "\n".join(rows[first - 1: last])
    elif len(blob) > MAX_SLICE_BYTES:
        problems.append(f"{tag}: {raw} is large; point at the part that matters with "
                        "`lines = \"a-b\"`")
        return None
    if item.get("quote") is not None:
        if flat(item["quote"]) == "" or flat(item["quote"]) not in flat(body):
            problems.append(f"{tag}: quote not found in {raw}: {clip(flat(item['quote']), 70)!r}")
            return None
        record["quote"] = flat(item["quote"])
    return {**record, "binary": False, "text": body}


def tables(draft: dict, key: str) -> list[dict]:
    value = draft.get(key) or []
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def check_claim(draft: dict) -> tuple[list[str], list[dict]]:
    problems: list[str] = []

    def stray(fields) -> str:  # TOML gives any plain key below a [[table]] to that table
        moved = [f for f in fields if f in CLAIM_KEYS]
        return f" (`{moved[0]}` is a top-level field: move it above the first [[table]])" \
            if moved else ""

    unknown = sorted(set(draft) - CLAIM_KEYS)
    if unknown:
        problems.append(f"unknown field(s): {', '.join(unknown)}")
    for slot in ("thread", "assertion", "scope", "weakest_point"):
        if not flat(draft.get(slot)):
            problems.append(f"`{slot}` is required")
    if len(flat(draft.get("assertion"))) > 600:
        problems.append("the assertion is too long; one claim, one sentence")
    for slot in ("scope", "weakest_point"):
        value = flat(draft.get(slot))
        if value and (value.lower().rstrip(".") in DODGES or len(value) < 20):
            problems.append(f"`{slot}` says too little ({value!r}); "
                            "write something a stranger could check")
    frozen = []
    items = tables(draft, "evidence")
    if not items:
        problems.append("at least one [[evidence]] entry is required")
    for index, item in enumerate(items, start=1):
        extra = sorted(set(item) - {"path", "lines", "quote"})
        if extra:
            problems.append(f"evidence E{index}: unknown field(s): {', '.join(extra)}"
                            + stray(extra))
        record = read_slice(item, f"evidence E{index}", problems)
        if record:
            frozen.append({"id": f"E{index}", **record})
    pool = [float(m.group()) for r in frozen for m in NUMBER_RE.finditer(r["text"])]
    derived_pool = []
    for index, item in enumerate(tables(draft, "derived"), start=1):
        value, expression = str(item.get("value", "")).strip(), flat(item.get("from"))
        extra = sorted(set(item) - {"value", "from"})
        if extra or not value or not expression:
            problems.append(f"derived #{index}: needs exactly `value` and `from`" + stray(extra))
            continue
        try:
            result = safe_eval(expression)
            target = float(value.rstrip("%"))
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError,
                statistics.StatisticsError) as exc:
            problems.append(f"derived #{index}: cannot evaluate `{expression}`: {exc}")
            continue
        if abs(result - target) > 0.5 * 10 ** (-places(value)) + 1e-9:
            problems.append(f"derived #{index}: {value} = {expression} is wrong; "
                            f"it evaluates to {result:.{max(places(value), 2)}f}")
            continue
        loose = [m.group() for m in NUMBER_RE.finditer(expression) if "." in m.group()
                 and not grounded(m.group().lstrip("+-"), pool)
                 and not grounded(m.group().lstrip("+-") + "%", pool)]
        if loose:
            problems.append(f"derived #{index}: {', '.join(loose)} appears in no evidence slice")
            continue
        derived_pool.append(target)
    for figure in measured(flat(draft.get("assertion"))):
        if not grounded(figure, pool) and not grounded(figure.rstrip("%"), derived_pool):
            problems.append(f"{figure} is in the assertion but in no evidence slice "
                            "and no [[derived]] entry")
    return problems, frozen


def rejected(path, problems: list[str]) -> int:
    print(f"{path}: REJECTED")
    for problem in problems:
        print(f"  - {problem}")
    print("Nothing was filed.")
    return 1


def cmd_assert(args) -> int:
    loom = Loom(args.home)
    draft = load_toml(Path(args.draft))
    problems, frozen = check_claim(draft)
    if problems:
        return rejected(args.draft, problems)
    number = len(list((loom.dir / "claims").glob("C-*.json"))) + 1
    while True:  # exclusive create, so agents filing at the same moment never collide
        ident = f"C-{number:04d}"
        try:
            handle = open(loom.dir / "claims" / f"{ident}.json", "x", encoding="utf-8")
            break
        except FileExistsError:
            number += 1
    folder = loom.dir / "evidence" / ident
    folder.mkdir(parents=True, exist_ok=True)
    for record in frozen:
        if record["binary"]:
            source = Path(record.pop("source"))
            record["stored"] = str(folder / (record["id"] + source.suffix))
            shutil.copyfile(source, record["stored"])
        else:
            (folder / f"{record['id']}.txt").write_text(record["text"], encoding="utf-8")
    record = {"id": ident, "thread": flat(draft["thread"]), "ts": now(),
              "assertion": flat(draft["assertion"]), "scope": flat(draft["scope"]),
              "weakest_point": flat(draft["weakest_point"]),
              "derived": [{"value": str(d["value"]).strip(), "from": flat(d["from"])}
                          for d in tables(draft, "derived")],
              "evidence": frozen, "narrative": (draft.get("narrative") or "").strip()}
    with handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
    loom.log(kind="asserted", claim=ident)
    print(f"{ident} asserted on thread {record['thread']}; evidence frozen.")
    print(f"It is not a result yet. Next: loom blind {ident}")
    return 0


# ---------------------------------------------------------------------------
# verdicts: the checker is blind
# ---------------------------------------------------------------------------

PACKET_HEAD = """# Blind falsification packet · {ident}

You are given one claim and the raw evidence it cites, frozen when the claim was made.
You are not told who made it, what project it belongs to, or why they believe it.

Your one objective: find a concrete reason the claim is false, unsupported by this
evidence, or wider than this evidence allows. Recompute every number. Start with the
weakest point the author declared. Do not repair the claim or suggest follow-ups.
"""

PACKET_TAIL = """## Your verdict

Reply with TOML in one of these two shapes, then file it with `loom verdict <file>`.

```toml
claim = "{ident}"
outcome = "refuted"

[[counter]]
cites = "E1"
quote = \"\"\"exact text copied from that evidence\"\"\"
argument = \"\"\"What the claim says, what the evidence says, why both cannot be true.\"\"\"
```

```toml
claim = "{ident}"
outcome = "survived"

[[attack]]                 # at least {attacks}; the first one aimed at the declared weakest point
tried = \"\"\"What you checked.\"\"\"
found = \"\"\"What you saw, with numbers.\"\"\"
```
"""


def render_packet(loom: Loom, ident: str) -> str:
    claim = loom.state()["claims"].get(ident)
    if claim is None:
        raise LoomError(f"unknown claim: {ident}")
    out = [PACKET_HEAD.format(ident=ident), "## Claim", "",
           f"**Assertion.** {claim['assertion']}", "",
           f"**Scope.** {claim['scope']}", "",
           f"**Weakest point, as declared by the author.** {claim['weakest_point']}", ""]
    for derived in claim["derived"]:
        out.append(f"- derived: {derived['value']} = {derived['from']}")
    out += ["", "## Evidence", ""]
    for item in claim["evidence"]:
        where = item["path"] + (f" lines {item['lines']}" if item.get("lines") else "")
        out += [f"### {item['id']} · `{where}` · sha256 `{item['sha256'][:12]}`", ""]
        if item["binary"]:
            out.append(f"Binary file. Frozen copy: `{item['stored']}`")
        else:
            fence = "````" if "```" in item["text"] else "```"
            out += [f"{fence}text", item["text"], fence]
        out.append("")
    out.append(PACKET_TAIL.format(ident=ident, attacks=MIN_ATTACKS))
    return "\n".join(out)


def cmd_blind(args) -> int:
    loom = Loom(args.home)
    if args.claim:
        sys.stdout.write(render_packet(loom, args.claim))
        return 0
    state = loom.state()
    waiting = [i for i, s in state["status"].items() if s == "asserted"]
    print(f"{len(waiting)} claim(s) waiting for a blind falsifier.")
    for ident in waiting:
        print(f"  {ident}  {clip(state['claims'][ident]['assertion'], 96)}")
    return 0


def cmd_verdict(args) -> int:
    loom = Loom(args.home)
    draft = load_toml(Path(args.draft))
    state = loom.state()
    ident, outcome = flat(draft.get("claim")), flat(draft.get("outcome"))
    claim = state["claims"].get(ident)
    problems: list[str] = []
    if claim is None:
        return rejected(args.draft, [f"unknown claim: {ident or '(missing `claim`)'}"])
    if state["status"][ident] != "asserted":
        problems.append(f"{ident} already has a verdict ({state['status'][ident]})")
    if outcome not in ("refuted", "survived"):
        problems.append("`outcome` must be \"refuted\" or \"survived\"")
    evidence = {e["id"]: e for e in claim["evidence"]}
    counters, attacks = [], []
    for index, item in enumerate(tables(draft, "counter"), start=1):
        cites, quote, argument = flat(item.get("cites")), flat(item.get("quote")), \
            flat(item.get("argument"))
        if cites not in evidence:
            problems.append(f"counter #{index}: `cites` must name evidence from the packet "
                            f"({', '.join(evidence)})")
        elif not quote or quote not in flat(evidence[cites]["text"]):
            problems.append(f"counter #{index}: quote not found in {cites}: {clip(quote, 70)!r}")
        if len(argument) < 40:
            problems.append(f"counter #{index}: `argument` must spell out the contradiction")
        counters.append({"cites": cites, "quote": quote, "argument": argument})
    for index, item in enumerate(tables(draft, "attack"), start=1):
        tried, found = flat(item.get("tried")), flat(item.get("found"))
        if len(tried) < 20 or len(found) < 20:
            problems.append(f"attack #{index}: say what you tried and what you found")
        attacks.append({"tried": tried, "found": found})
    if outcome == "refuted" and not counters:
        problems.append("a refutation needs at least one [[counter]] that quotes the evidence")
    if outcome == "survived" and counters:
        problems.append("a claim with a standing [[counter]] has not survived")
    if outcome == "survived" and len(attacks) < MIN_ATTACKS:
        problems.append(f"survival needs {MIN_ATTACKS} recorded attacks that failed; "
                        f"this verdict has {len(attacks)}")
    if problems:
        return rejected(args.draft, problems)
    try:
        handle = open(loom.dir / "verdicts" / f"{ident}.json", "x", encoding="utf-8")
    except FileExistsError:
        return rejected(args.draft, [f"{ident} already has a verdict"])
    with handle:
        json.dump({"claim": ident, "outcome": outcome, "ts": now(),
                   "counters": counters, "attacks": attacks}, handle, indent=2,
                  ensure_ascii=False)
    loom.log(kind="verdict", claim=ident, outcome=outcome)
    print(f"{ident} refuted. It goes back to its thread, not to the researcher."
          if outcome == "refuted" else
          f"{ident} survived {len(attacks)} attacks. It will appear in the next delta.")
    return 0


# ---------------------------------------------------------------------------
# the delta: the researcher reads only what survived
# ---------------------------------------------------------------------------

def build_view(loom: Loom, show_all: bool) -> dict:
    state = loom.state()
    claims, verdicts, status = state["claims"], state["verdicts"], state["status"]
    cursor = 0 if show_all else loom.cursor()
    fresh = [e for e in loom.events() if e["kind"] == "verdict" and e["seq"] > cursor]
    survived = [{**claims[e["claim"]], "attacks": verdicts[e["claim"]]["attacks"]}
                for e in fresh if e["outcome"] == "survived"]
    stuck = []
    for thread in sorted({c["thread"] for c in claims.values()}):
        judged = [i for i in claims if claims[i]["thread"] == thread and i in verdicts]
        judged.sort(key=lambda i: (verdicts[i]["ts"], i))
        tail = judged[-STUCK_AFTER:]
        if len(tail) == STUCK_AFTER and all(status[i] == "refuted" for i in tail) \
                and any(e["claim"] == tail[-1] for e in fresh):
            stuck.append({"thread": thread, "ids": tail,
                          "assertion": claims[tail[-1]]["assertion"],
                          "reason": verdicts[tail[-1]]["counters"][-1]["argument"]})
    count = {name: sum(1 for s in status.values() if s == name)
             for name in ("asserted", "refuted", "survived")}
    return {"generated": now(), "all": show_all or not cursor, "survived": survived,
            "stuck": stuck, "count": count}


THREAD_COLOURS = ["#d9573b", "#e08a2e", "#c9a227", "#6f9f3a", "#2f9e78",
                  "#1d8a8a", "#2f7fc2", "#5b61d6", "#9255c9", "#cf4f86"]


def thread_colour(name: str) -> str:
    """Each thread keeps one colour, so a reader learns to recognise it."""
    return THREAD_COLOURS[int(hashlib.sha256(name.encode()).hexdigest(), 16) % len(THREAD_COLOURS)]


def count_of(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def summary(view: dict) -> str:
    since = "so far" if view["all"] else "since your last ack"
    survived, waiting, refuted = len(view["survived"]), view["count"]["asserted"], \
        view["count"]["refuted"]
    parts = [f"{count_of(survived, 'claim')} survived falsification {since}." if survived
             else f"No claim has survived falsification {since}."]
    if view["stuck"]:
        parts.append(f"{count_of(len(view['stuck']), 'thread')} "
                     f"{'is' if len(view['stuck']) == 1 else 'are'} stuck.")
    if waiting:
        parts.append(f"{waiting} {'is' if waiting == 1 else 'are'} waiting for a falsifier.")
    if refuted:
        parts.append(f"{refuted} {'was' if refuted == 1 else 'were'} refuted and went back to "
                     f"{'its thread' if refuted == 1 else 'their threads'}.")
    return " ".join(parts)


def render_md(view: dict) -> str:
    out = [f"# Loom delta · {view['generated']}", "", summary(view), ""]
    for item in view["survived"]:
        out += [f"## {item['id']} · {item['thread']}", "", f"> {item['assertion']}", "",
                f"- **Holds for:** {item['scope']}",
                f"- **Weakest point:** {item['weakest_point']}",
                f"- **Attacks that failed ({len(item['attacks'])}):**"]
        out += [f"  {n}. {clip(a['found'])}" for n, a in enumerate(item["attacks"], start=1)]
        out += ["- **Evidence:** " + ", ".join(
            e["path"] + (f":{e['lines']}" if e.get("lines") else "") for e in item["evidence"]), ""]
    for item in view["stuck"]:
        out += [f"## Stuck · {item['thread']}", "",
                f"Refuted {STUCK_AFTER} times in a row ({' → '.join(item['ids'])}). "
                "The question may be wrong, not the wording.", "",
                f"- **Latest claim:** {item['assertion']}",
                f"- **Latest refutation:** {item['reason']}", ""]
    out += ["Run `loom ack` when you have read this.", ""]
    return "\n".join(out)


# The page borrows from the loom itself: indigo ink, and one coloured warp thread per
# research thread, crossed once for every attack that failed to break the claim.
# All text is the ink colour; labels are set apart by weight, never by a paler colour.
CSS = """
:root{--paper:#fff;--ink:#14193a;--rule:#c9cfe4;--wash:#eef1fa;--madder:#c2412d}
@media (prefers-color-scheme:dark){:root{--paper:#151c38;--ink:#f2f4fc;--rule:#3a4577;
--wash:#1d2647;--madder:#f0866f}}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);
font:17px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:740px;margin:0 auto;padding:56px 24px 80px}
h1,.claim{font-family:Charter,"Bitstream Charter","Iowan Old Style","Palatino Linotype",Georgia,serif}
header{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;
gap:4px 24px;padding-bottom:22px;border-bottom:2px solid var(--ink)}
h1{font-size:36px;line-height:1.1;font-weight:700;margin:0;letter-spacing:-.01em}
.when{margin:0;font-weight:500}
.lede{flex-basis:100%;margin:14px 0 0;font-size:18px;line-height:1.55}
.entry{display:grid;grid-template-columns:28px 1fr;column-gap:22px;padding:34px 0 30px;
border-bottom:1px solid var(--rule)}
.warp{position:relative;padding-top:6px}
.warp::before{content:"";position:absolute;left:12px;top:0;bottom:0;width:4px;border-radius:2px;
background:var(--thread);z-index:1}
.warp i{display:block;position:relative;height:4px;border-radius:2px;background:var(--ink);
margin-bottom:8px;z-index:0}
.warp i:nth-child(odd){z-index:2}
.origin{margin:0 0 8px;font-weight:600}
.claim{margin:0 0 20px;font-size:23px;line-height:1.42;font-variant-numeric:lining-nums}
dl{display:grid;grid-template-columns:132px 1fr;gap:8px 18px;margin:0}
dt{font-weight:600}dd{margin:0}
details{margin-top:16px}
summary{cursor:pointer;font-weight:600}
summary:focus-visible{outline:2px solid var(--ink);outline-offset:3px}
ol{margin:12px 0 0;padding-left:22px}li{margin:0 0 14px;padding-left:4px}
li em{font-style:normal;font-weight:600}
.source{margin:14px 0 6px;font-weight:600}
pre{margin:0;background:var(--wash);border-radius:6px;padding:12px 14px;overflow:auto;
font:14.5px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
code{font:15px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.foot{margin:28px 0 0;font-weight:500}
@media (max-width:560px){dl{grid-template-columns:1fr;gap:2px 0}dd{margin-bottom:8px}
.claim{font-size:20px}h1{font-size:30px}}
"""


def render_html(view: dict) -> str:
    esc = html.escape
    try:
        when = _dt.datetime.strptime(view["generated"], "%Y-%m-%dT%H:%M:%SZ") \
            .strftime("%-d %B %Y, %H:%M UTC")
    except ValueError:
        when = view["generated"]
    out = ["<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">",
           "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">",
           f"<title>Loom delta</title><style>{CSS}</style></head><body><main>",
           f"<header><h1>Loom delta</h1><p class=\"when\">{esc(when)}</p>",
           f"<p class=\"lede\">{esc(summary(view))}</p></header>"]
    for item in view["survived"]:
        crossings = "<i></i>" * len(item["attacks"])
        out.append(f"<article class=\"entry\" style=\"--thread:{thread_colour(item['thread'])}\">"
                   f"<div class=\"warp\" aria-hidden=\"true\">{crossings}</div><div>"
                   f"<p class=\"origin\">{esc(item['thread'])}, claim {esc(item['id'])}</p>"
                   f"<p class=\"claim\">{esc(item['assertion'])}</p><dl>"
                   f"<dt>Holds for</dt><dd>{esc(item['scope'])}</dd>"
                   f"<dt>Weakest point</dt><dd>{esc(item['weakest_point'])}</dd></dl>"
                   f"<details><summary>{count_of(len(item['attacks']), 'attack')} failed to "
                   "break it</summary><ol>")
        for attack in item["attacks"]:
            out.append(f"<li><em>Tried</em> {esc(attack['tried'])}<br>"
                       f"<em>Found</em> {esc(attack['found'])}</li>")
        out.append("</ol></details><details><summary>The evidence, as frozen</summary>")
        for record in item["evidence"]:
            where = record["path"] + (f", lines {record['lines']}" if record.get("lines") else "")
            out.append(f"<p class=\"source\">{esc(record['id'])}: {esc(where)}</p>")
            out.append("<p class=\"source\">Binary file.</p>" if record["binary"]
                       else f"<pre>{esc(record['text'])}</pre>")
        out.append("</details></div></article>")
    for item in view["stuck"]:
        out.append("<article class=\"entry\" style=\"--thread:var(--madder)\">"
                   "<div class=\"warp\" aria-hidden=\"true\"></div><div>"
                   f"<p class=\"origin\">{esc(item['thread'])} is stuck: refuted {STUCK_AFTER} "
                   f"times in a row ({esc(', '.join(item['ids']))})</p>"
                   f"<p class=\"claim\">{esc(item['assertion'])}</p><dl>"
                   f"<dt>Latest refutation</dt><dd>{esc(item['reason'])}</dd></dl></div></article>")
    out.append("<p class=\"foot\">Run <code>loom ack</code> when you have read this.</p>"
               "</main></body></html>")
    return "\n".join(out) + "\n"


def render_thread(loom: Loom, thread: str) -> str:
    """What a thread's own agent needs: where each of its claims stands, and why."""
    state = loom.state()
    own = [i for i, c in state["claims"].items() if c["thread"] == thread]
    out = [f"# Thread {thread}", ""]
    if not own:
        out.append("No claims yet.")
    for ident in reversed(own):
        out += [f"## {ident} · {state['status'][ident]}", "",
                f"> {state['claims'][ident]['assertion']}", ""]
        for counter in state["verdicts"].get(ident, {}).get("counters", []):
            out.append(f"- **Refuted because:** {counter['argument']} "
                       f"(quoting {counter['cites']}: `{clip(counter['quote'], 120)}`)")
        if state["status"][ident] == "refuted":
            out += ["", "Fix the work or narrow the claim, then assert a new one.", ""]
    return "\n".join(out) + "\n"


def cmd_delta(args) -> int:
    loom = Loom(args.home)
    if args.thread:
        sys.stdout.write(render_thread(loom, args.thread))
        return 0
    view = build_view(loom, args.all)
    if args.html:
        Path(args.html).write_text(render_html(view), encoding="utf-8")
        print(f"Delta written to {args.html}")
    else:
        sys.stdout.write(render_md(view))
    return 0


def cmd_ack(args) -> int:
    loom = Loom(args.home)
    seq = len(loom.events())
    (loom.dir / "seen.json").write_text(json.dumps({"seq": seq, "ts": now()}) + "\n")
    print("Acknowledged. The next delta shows only what lands after this.")
    return 0


def cmd_init(args) -> int:
    root = Path(args.folder or args.home or ".").expanduser().resolve()
    made = start_thread(root)
    for folder in ("claims", "verdicts", "evidence"):
        (root / STORE / folder).mkdir(parents=True, exist_ok=True)
    (root / STORE / "log.jsonl").touch()
    print(f"Thread ready at {root}" + (f" (new: {', '.join(made)})" if made else ""))
    print(f"  1. Fill in {CHARTER}: the goal, the question, when it is done, what is out of scope.")
    print("  2. loom seal")
    print("  3. loom run -- claude -p        (or: codex exec, grok -p, agy -p)")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="loom", description="Keep research agents on the goal, simple, within "
                                 "resources, and working.")
    parser.add_argument("--version", action="version", version=f"loom {__version__}")
    parser.add_argument("--home", help="the thread's folder (default: here, or the nearest "
                                       "folder above with a CHARTER.md). For claims: the "
                                       "folder that holds .loom/ (default: $LOOM_HOME)")
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("init", help="start a thread here, or in FOLDER")
    command.add_argument("folder", nargs="?")
    command.set_defaults(func=cmd_init)
    sub.add_parser("seal", help="freeze the charter and the budget").set_defaults(func=cmd_seal)
    sub.add_parser("brief", help="what this cycle must be").set_defaults(func=cmd_brief)
    command = sub.add_parser("done", help="close a cycle")
    command.add_argument("kind", choices=list(KINDS), metavar="KIND",
                         help="; ".join(f"{kind}: {meaning}" for kind, meaning in KINDS.items()))
    command.add_argument("note", help="one sentence: how this cycle moved toward the goal")
    command.set_defaults(func=cmd_done)
    sub.add_parser("check", help="the seal, the budget and the disk; exit 1 if any is broken") \
        .set_defaults(func=cmd_check)
    sub.add_parser("status", help="disk, GPU, CPU and the largest folders") \
        .set_defaults(func=cmd_status)
    command = sub.add_parser("threads", help="one short block per thread")
    command.add_argument("folders", nargs="*", help="threads, or folders that contain threads")
    command.set_defaults(func=cmd_threads)
    command = sub.add_parser("run", help="run cycle after cycle with a headless agent command")
    command.add_argument("--max-cycles", type=int, default=20, metavar="N",
                         help="stop after N agent runs (default 20)")
    command.add_argument("--hours", type=float, metavar="H", help="stop after H hours")
    command.add_argument("--pause", type=float, default=5, metavar="S",
                         help="seconds between cycles (default 5)")
    command.add_argument("agent", nargs=argparse.REMAINDER,
                         help="after --, the agent's headless command; the prompt is added "
                              "as its last argument, or replaces {prompt}")
    command.set_defaults(func=cmd_run)
    command = sub.add_parser("assert", help="type-check a claim, freeze its evidence, file it")
    command.add_argument("draft")
    command.set_defaults(func=cmd_assert)
    command = sub.add_parser("blind", help="print a claim's blind packet (no id: list waiting)")
    command.add_argument("claim", nargs="?")
    command.set_defaults(func=cmd_blind)
    command = sub.add_parser("verdict", help="type-check and file a falsifier's verdict")
    command.add_argument("draft")
    command.set_defaults(func=cmd_verdict)
    command = sub.add_parser("delta", help="what survived since the last ack")
    command.add_argument("--html", metavar="FILE", help="write a self-contained page")
    command.add_argument("--thread", metavar="NAME", help="one thread's own view instead")
    command.add_argument("--all", action="store_true", help="ignore the ack cursor")
    command.set_defaults(func=cmd_delta)
    sub.add_parser("ack", help="mark the delta as read").set_defaults(func=cmd_ack)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except LoomError as exc:
        print(f"loom: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
