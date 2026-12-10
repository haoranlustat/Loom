#!/usr/bin/env python3
"""Loom: keep research agents on the goal, simple, within resources, and working.

Standard library only, Python 3.11+. A thread is a folder with a CHARTER.md.

The researcher runs:
  loom init [FOLDER]             start a thread: CHARTER.md, STATE.md, loom.toml, scratch/
  loom seal                      freeze the charter and the budget
  loom run --agent SPEC          run cycle after cycle (claude, codex, agy, grok, dsh,
                                 deepseek, xai, openai, gemini, anthropic, api, app,
                                 model@provider, fallback lists, or `-- <cmd>`)
  loom stop [FOLDER ...]         stop one or more running threads cleanly
  loom threads [FOLDER ...]      one short block per thread: live state, goal, asks
  loom status                    disk, GPU, CPU, ready agents, and largest folders

An agent runs, every cycle:
  loom brief                     what this cycle must be, with the charter and the state
  loom done KIND "NOTE"          close the cycle: principle, detail, cleanup, stepback,
                                 finished or waiting
  loom check                     the seal, the budget and the disk, as an exit code

Optional, for a result that has to be trusted (see claims.py):
  loom assert / blind / verdict / delta / ack
"""
from __future__ import annotations

import argparse
import datetime as _dt
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

__version__ = "0.3.0"

STORE = ".loom"


class LoomError(Exception):
    pass


class _StopSignal(BaseException):
    pass


def _load_sibling(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_loom_{name}", path)
    if spec is None or spec.loader is None:
        raise LoomError(f"missing helper module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_agents = _load_sibling("agents")
_claims = _load_sibling("claims")

# Re-exported claim helpers for callers and tests that import loom.py directly.
grounded = _claims.grounded
safe_eval = _claims.safe_eval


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


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0, os.SEEK_END)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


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
    "cycle": {"step_back_every": 5, "detail_streak": 3, "timeout_seconds": 1800},
    "resources": {
        "disk_clean_at": 80,
        "disk_stop_at": 90,
        "thread_gb": 0,
        "scratch": "scratch",
        "gpu": "",
        "auto_clean_scratch": False,
    },
    "agents": {},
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
timeout_seconds = 1800  # kill a hung cycle after 30 minutes (0 = no limit)

[resources]
disk_clean_at = 80  # percent full: the next cycle may only clean up
disk_stop_at = 90   # percent full: `loom run` stops
scratch = "scratch" # temporary files go here and may be deleted at any time
# thread_gb = 50    # optional: per-thread folder size limit in GB (0 = unlimited)
# gpu = "0"         # optional: pin this thread to GPU 0 (sets CUDA_VISIBLE_DEVICES)
# auto_clean_scratch = false  # set true to auto-empty scratch/ if disk or thread_gb hits limit

# Optional per-role agent defaults (always overridable by CLI `--agent`).
# [agents]
# work = "claude,codex,deepseek"
# stepback = "opus@claude"
# cleanup = "deepseek"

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
or  {loom} done detail "<the same>"
If the charter's "Done when" is now met, close with
    {loom} done finished "<what shows it>"
Only if nothing at all can move until the researcher answers, write the question
under "Waiting on the researcher" in STATE.md and close with
    {loom} done waiting "<what you need>\""""

RUN_PROMPT = (
    "You are working on one research thread managed by Loom. In this folder, do the "
    "single cycle described in the brief below, then stop. Close the cycle with "
    "`{loom} done` as the brief describes. Nobody is watching, so do not ask questions; "
    "the brief says what to do when you need the researcher. You may run `{loom} brief` "
    "or `{loom} check` at any time."
)

NUDGE_PREFIX = (
    "NOTE: The previous attempt ended without closing this cycle with `loom done`. "
    "Inspect what is already done in this folder, finish the step, update STATE.md, "
    "and close the cycle with `{loom} done ...` (or `{loom} done waiting \"...\"` if "
    "nothing can move without the researcher).\n\n"
)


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
    seen: set[tuple[int, int]] = set()
    skip_nested = (path / CHARTER).is_file()
    for folder, dirs, names in os.walk(path, onerror=lambda _error: None):
        if skip_nested:
            dirs[:] = [d for d in dirs
                       if os.path.islink(os.path.join(folder, d))
                       or not (Path(folder) / d / CHARTER).is_file()]
        for name in names:
            try:
                st = os.lstat(os.path.join(folder, name))
            except OSError:
                continue
            if st.st_nlink > 1:
                key = (st.st_dev, st.st_ino)
                if key in seen:
                    continue
                seen.add(key)
            total += st.st_size
    return total


def parse_gpu_spec(raw) -> str:
    if raw is None:
        return ""
    if isinstance(raw, list):
        parts = [str(item).strip() for item in raw if str(item).strip()]
    else:
        parts = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not parts:
        return ""
    if len(parts) == 1 and parts[0].lower() == "none":
        return "none"
    return ",".join(parts)


def filter_gpus(found: list[dict], gpu_spec: str) -> list[dict]:
    if not gpu_spec:
        return found
    if gpu_spec.lower() == "none":
        return []
    allowed = {part.strip() for part in gpu_spec.split(",") if part.strip()}
    return [gpu for gpu in found if str(gpu["index"]) in allowed]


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
        _validate_config(merged)
        return merged

    def cycles(self) -> list[dict]:
        path = self.store / "cycles.jsonl"
        if not path.is_file():
            return []
        try:
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        except (OSError, json.JSONDecodeError) as exc:
            raise LoomError(f"{path} is corrupted: {exc}")

    def charter_hash(self) -> str:
        return hashlib.sha256(self.text(CHARTER).encode()).hexdigest()[:16]

    def fingerprint(self) -> str:
        return hashlib.sha256((self.text(CHARTER) + "\0" + self.text(CONFIG)).encode()).hexdigest()

    def seal(self) -> str:
        path = self.store / "seal.json"
        if not path.is_file():
            return "unsealed"
        try:
            sha = json.loads(path.read_text(encoding="utf-8"))["sha"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise LoomError(f"{path} is corrupted: {exc}")
        return "sealed" if sha == self.fingerprint() else "changed"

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


def _req_int(section: str, name: str, value, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LoomError(f"{CONFIG}: {section}.{name} must be an integer >= {minimum}")
    return value


def _req_num(section: str, name: str, value, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LoomError(f"{CONFIG}: {section}.{name} must be a number >= {minimum:g}")
    try:
        num = float(value)
    except OverflowError:
        raise LoomError(f"{CONFIG}: {section}.{name} must be a number >= {minimum:g}")
    if not math.isfinite(num) or num < minimum:
        raise LoomError(f"{CONFIG}: {section}.{name} must be a number >= {minimum:g}")
    return num


def _validate_config(config: dict) -> None:
    for table in ("budget", "cycle", "resources", "agents"):
        if not isinstance(config.get(table), dict):
            raise LoomError(f"{CONFIG}: [{table}] must be a table")
    budget = config["budget"]
    cycle = config["cycle"]
    resources = config["resources"]
    _req_int("budget", "files", budget.get("files"), 1)
    _req_int("budget", "depth", budget.get("depth"), 0)
    _req_int("budget", "state_lines", budget.get("state_lines"), 10)
    _req_int("cycle", "step_back_every", cycle.get("step_back_every"), 2)
    _req_int("cycle", "detail_streak", cycle.get("detail_streak"), 1)
    _req_num("cycle", "timeout_seconds", cycle.get("timeout_seconds"), 0)
    clean_at = _req_int("resources", "disk_clean_at", resources.get("disk_clean_at"), 1)
    stop_at = _req_int("resources", "disk_stop_at", resources.get("disk_stop_at"), 1)
    if stop_at < clean_at:
        raise LoomError(f"{CONFIG}: resources.disk_stop_at must be >= resources.disk_clean_at")
    _req_num("resources", "thread_gb", resources.get("thread_gb"), 0)
    if not isinstance(resources.get("auto_clean_scratch"), bool):
        raise LoomError(f"{CONFIG}: resources.auto_clean_scratch must be true or false")
    gpu_val = resources.get("gpu", "")
    if isinstance(gpu_val, bool) or not isinstance(gpu_val, (str, int, list)):
        raise LoomError(f"{CONFIG}: resources.gpu must be a string, integer, or list of GPU IDs")
    if isinstance(gpu_val, list) and any(isinstance(x, bool) or not isinstance(x, (str, int)) for x in gpu_val):
        raise LoomError(f"{CONFIG}: resources.gpu entries must be strings or integers")
    scratch_raw = resources.get("scratch", "")
    if not isinstance(scratch_raw, str):
        raise LoomError(f"{CONFIG}: resources.scratch must be a subfolder name inside the thread")
    scratch = scratch_raw.strip()
    scratch_path = Path(scratch)
    if not scratch or scratch_path.is_absolute() or ".." in scratch_path.parts or scratch in (".", ".loom"):
        raise LoomError(f"{CONFIG}: resources.scratch must be a subfolder name inside the thread")
    ignore = config.get("ignore")
    if not isinstance(ignore, list) or any(not isinstance(item, str) for item in ignore):
        raise LoomError(f"{CONFIG}: ignore must be a list of folder names")
    for key, val in config["agents"].items():
        if not isinstance(val, (str, list, dict)):
            raise LoomError(f"{CONFIG}: agents.{key} must be a string, list, or table")


# ---------------------------------------------------------------------------
# per-thread lock: two runners can never collide in the same thread folder
# ---------------------------------------------------------------------------

class ThreadLock:
    """Exclusive OS advisory lock on .loom/run.lock; automatically freed if process dies."""

    def __init__(self, thread: Thread):
        self.thread = thread
        self.path = thread.store / "run.lock"
        self._handle = None

    def acquire(self, meta: dict) -> None:
        self.thread.store.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+", encoding="utf-8")
        acquired = False
        for attempt in range(2):
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                if attempt == 0:
                    time.sleep(0.02)
        if not acquired:
            handle.close()
            info = _read_lock_json(self.path)
            detail = _format_runner_info(info)
            raise LoomError(f"thread {self.thread.root.name} is already running ({detail})")
        self._handle = handle
        self.update(meta)

    def update(self, meta: dict) -> None:
        if self._handle is None:
            return
        self._handle.seek(0)
        self._handle.truncate(0)
        self._handle.write(json.dumps(meta, ensure_ascii=False) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            self._handle.close()
        finally:
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.release()


def _read_lock_json(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8").strip()
        return json.loads(text) if text else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _format_runner_info(info: dict) -> str:
    parts = []
    if info.get("agent"):
        parts.append(str(info["agent"]))
    if info.get("pid"):
        parts.append(f"pid {info['pid']}")
    if info.get("gpu"):
        parts.append(f"gpu {info['gpu']}")
    if info.get("cycle"):
        parts.append(f"cycle {info['cycle']}")
    return ", ".join(parts) or "active lock"


def running_info(thread: Thread) -> dict | None:
    """Return live runner metadata if a process currently holds this thread's lock."""
    path = thread.store / "run.lock"
    if not path.is_file():
        return None
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError:
        return None
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return _read_lock_json(path) or {"pid": "?"}
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()
        return None


def clean_scratch(thread: Thread) -> int:
    """Safely empty this thread's scratch/ directory. Returns bytes freed."""
    scratch_name = thread.config()["resources"]["scratch"]
    raw_scratch = thread.root / scratch_name
    if raw_scratch.is_symlink():
        return 0
    scratch = raw_scratch.resolve()
    if not scratch.is_dir() or not scratch.is_relative_to(thread.root.resolve()) \
            or scratch == thread.root.resolve():
        return 0
    freed = 0
    for child in list(scratch.iterdir()):
        try:
            if child.is_symlink() or child.is_file():
                freed += child.lstat().st_size
                child.unlink()
            elif child.is_dir():
                freed += folder_size(child)
                shutil.rmtree(child)
        except OSError:
            pass
    return freed


# ---------------------------------------------------------------------------
# inspection, briefs, cycles
# ---------------------------------------------------------------------------

def inspect(thread: Thread) -> dict:
    """What can be checked without judgment: the seal, the budget, the state file, the disk."""
    config = thread.config()
    budget, scratch = config["budget"], config["resources"]["scratch"]
    sealed = thread.seal()
    cycles = thread.cycles()
    last = cycles[-1] if cycles else None
    is_finished = bool(
        last and last.get("kind") == "finished"
        and (not last.get("charter") or last.get("charter") == thread.charter_hash())
    )
    blocking, budget_problems, disk_problems = [], [], []
    if sealed == "unsealed":
        blocking.append(f"{CHARTER} is not sealed. The researcher fills it in and runs `loom seal`.")
    elif sealed == "changed":
        blocking.append(f"{CHARTER} or {CONFIG} changed after it was sealed. Only the researcher "
                        "edits them: put the change back, or the researcher runs `loom seal`.")
    files = thread.files()
    depth = max((len(path.parts) - 1 for path in files), default=0)
    if len(files) > budget["files"]:
        budget_problems.append(f"{len(files)} files; the budget is {budget['files']}. "
                               "Delete or merge files before adding anything.")
    if depth > budget["depth"]:
        deepest = max(files, key=lambda path: len(path.parts)).as_posix()
        budget_problems.append(f"Folders go {depth} levels deep ({deepest}); the budget is "
                               f"{budget['depth']}. Flatten them.")
    state = thread.text(STATE)
    lines = len(state.splitlines())
    next_problem = None
    if not state.strip():
        blocking.append(f"{STATE} is missing. Write it: Big picture, Next, Waiting on the researcher.")
    elif blank(sections(state).get("next")):
        next_problem = f'{STATE} has nothing under "## Next". Write the one next step.'
        if not is_finished:
            blocking.append(next_problem)
    if lines > budget["state_lines"]:
        budget_problems.append(f"{STATE} is {lines} lines; the limit is {budget['state_lines']}. "
                               "Rewrite it shorter: keep what the next cycle needs, drop the history.")
    used, free = disk(thread.root)
    cleaned_at = max((c.get("disk", 0) for c in cycles if c.get("kind") == "cleanup"),
                     default=-1)  # a clean-up is asked for again only once the disk is fuller
    if used >= config["resources"]["disk_stop_at"]:
        disk_problems.append(f"The disk is {used}% full. Stop writing. Free space now, starting "
                             f"with {scratch}/.")
    elif used >= config["resources"]["disk_clean_at"] and used > cleaned_at:
        disk_problems.append(f"The disk is {used}% full. Free space before any other work, starting "
                             f"with {scratch}/.")
    thread_gb = float(config["resources"]["thread_gb"])
    thread_bytes = None
    thread_quota_problem = None
    if thread_gb > 0:
        thread_bytes = folder_size(thread.root)
        if thread_bytes > thread_gb * 2 ** 30:
            thread_quota_problem = (
                f"This thread uses {human(thread_bytes)}; the limit is {thread_gb:g} GB. "
                f"Delete files before any other work, starting with {scratch}/."
            )
            disk_problems.append(thread_quota_problem)
    untidy = budget_problems + disk_problems
    facts = (f"{len(files)} of {budget['files']} files, {depth} of {budget['depth']} folder "
             f"levels, {STATE} {lines} of {budget['state_lines']} lines, disk {used}% full "
             f"({human(free)} free)")
    if thread_bytes is not None:
        facts += f", thread {human(thread_bytes)} of {thread_gb:g} GB"
    return {
        "sealed": sealed,
        "finished": is_finished,
        "has_state": bool(state.strip()),
        "blocking": blocking,
        "next_problem": next_problem,
        "budget_problems": budget_problems,
        "disk_problems": disk_problems,
        "thread_quota_problem": thread_quota_problem,
        "untidy": untidy,
        "facts": facts,
        "disk": used,
        "stop_at": config["resources"]["disk_stop_at"],
        "thread_bytes": thread_bytes,
        "thread_gb": thread_gb,
    }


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


def cycle_mode(thread: Thread, report: dict | None = None) -> str:
    report = report or inspect(thread)
    if report["sealed"] != "sealed":
        return "stop"
    if report["blocking"] or report["untidy"]:
        return "cleanup"
    if step_back_due(thread):
        return "stepback"
    return "work"


def render_brief(thread: Thread, gpu_override: str | None = None) -> str:
    report, cycles, due = inspect(thread), thread.cycles(), step_back_due(thread)
    config = thread.config()
    scratch = config["resources"]["scratch"]
    gpu_spec = parse_gpu_spec(
        gpu_override if gpu_override is not None
        else (os.environ.get("LOOM_GPU") or config["resources"].get("gpu", ""))
    )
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
    if gpu_spec:
        out.append(f"- Assigned GPU: {gpu_spec}")
    out += [f"- {line}" for line in gpu_lines(filter_gpus(gpus(), gpu_spec))]
    for cycle in cycles[-5:]:
        via = f" [{cycle['agent']}]" if cycle.get("agent") else ""
        out.append(f"- cycle {cycle['n']}, {cycle['kind']}{via}: {cycle['note']}")
    return "\n".join(out) + "\n"


def build_run_prompt(thread: Thread, *, nudge: bool = False, gpu_override: str | None = None) -> str:
    loom_cmd = me()
    prefix = NUDGE_PREFIX.format(loom=loom_cmd) if nudge else ""
    return prefix + RUN_PROMPT.format(loom=loom_cmd) + "\n\n" + render_brief(thread, gpu_override)


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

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
    if due and not problems and not report["finished"]:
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
    atomic_write(thread.store / "seal.json",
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
    if kind == "finished":
        refusal += [p for p in report["blocking"] if p != report["next_problem"]]
    else:
        refusal += report["blocking"]
        if report["next_problem"] and report["next_problem"] not in refusal:
            refusal.append(report["next_problem"])
    if kind in WORK:
        refusal += report["untidy"]
        if due:
            refusal.append(f"This cycle had to be a step back ({due}). Do the step back now and "
                           "close it with `loom done stepback`.")
    elif kind == "cleanup":
        refusal += report["budget_problems"]
        if report["thread_quota_problem"]:
            refusal.append(report["thread_quota_problem"])
    elif kind in ("stepback", "finished"):
        refusal += report["untidy"]
    cycles = thread.cycles()
    previous = cycles[-1].get("next") if cycles else \
        hashlib.sha256(flat(sections(STATE_TEMPLATE)["next"]).encode()).hexdigest()[:12]
    if kind in (*WORK, "stepback") and report["has_state"] and not report["next_problem"] \
            and next_step(thread) == previous:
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
    entry = {"n": number, "ts": now(), "kind": kind, "note": note,
             "disk": report["disk"], "next": next_step(thread)}
    if kind == "finished":
        entry["charter"] = thread.charter_hash()
    agent_label = os.environ.get("LOOM_CYCLE_AGENT", "").strip()
    if agent_label:
        entry["agent"] = agent_label
    append_jsonl(thread.store / "cycles.jsonl", entry)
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
    has_thread = (root / CHARTER).is_file()
    config = Thread(str(root)).config() if has_thread else DEFAULTS
    limits = config["resources"]
    used, free = disk(root)
    note = "stop writing" if used >= limits["disk_stop_at"] else \
        "clean up first" if used >= limits["disk_clean_at"] else "fine"
    print(f"Disk   {used}% full, {human(free)} free: {note} "
          f"(clean at {limits['disk_clean_at']}%, stop at {limits['disk_stop_at']}%)")
    if has_thread and limits["thread_gb"] > 0:
        sz = folder_size(root)
        qnote = "over limit" if sz > limits["thread_gb"] * 2 ** 30 else "fine"
        print(f"Thread {human(sz)} of {limits['thread_gb']:g} GB: {qnote}")
    found = gpus()
    for line in gpu_lines(found) or ["GPU    none found"]:
        print(line)
    try:
        print(f"CPU    load {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores")
    except (AttributeError, OSError):
        pass
    print("Agents " + ", ".join(_agents.available_summary()))
    sizes = sorted(((folder_size(child), child.name) for child in root.iterdir()
                    if child.is_dir() and not child.is_symlink()), reverse=True)[:6]
    if sizes:
        print(f"Largest folders in {root}")
        for size, name in sizes:
            mark = "  (temporary: delete freely)" if name == limits["scratch"] else ""
            print(f"  {human(size):>10}  {name}{mark}")
    return 0


def discover_threads(folders: list[str] | None, home: str | None = None) -> list[Path]:
    if not folders and home:
        return [Thread(home).root]
    targets = [Path(folder).expanduser().resolve() for folder in (folders or ["."])]
    roots: list[Path] = []
    for folder in targets:
        candidates = [folder, *sorted(p for p in folder.iterdir() if p.is_dir())] \
            if folder.is_dir() else []
        roots += [c for c in candidates if (c / CHARTER).is_file() and c not in roots]
    if not roots and not folders:
        try:
            roots.append(Thread(home).root)
        except LoomError:
            pass
    return roots


def describe(thread: Thread, live: dict | None = None) -> list[str]:
    cycles, report = thread.cycles(), inspect(thread)
    state, charter = sections(thread.text(STATE)), sections(thread.text(CHARTER))
    last = cycles[-1] if cycles else None
    progress = f"cycle {last['n']}, {ago(last['ts'])}, {last['kind']}" if last else "not started"
    if live:
        head = f"{thread.root.name}: RUNNING ({_format_runner_info(live)}) · {progress}"
    else:
        head = f"{thread.root.name}: {progress}"
    out = [head, f"  goal  {first_line(charter.get('goal'))}"]
    if last:
        via = f" [{last['agent']}]" if last.get("agent") else ""
        out.append(f"  last  {clip(last['note'], 110)}{via}")
    next_line = first_line(state.get("next"))
    if next_line or not report["finished"]:
        out.append(f"  next  {next_line}")
    asks = state.get("waiting on the researcher")
    if not blank(asks):
        out += [f"  asks  {line.strip(' -*')}" for line in asks.splitlines() if line.strip(" -*")]
    out += [f"  !     {problem}" for problem in report["blocking"] + report["untidy"]]
    return out


def cmd_threads(args) -> int:
    roots = discover_threads(args.folders, args.home)
    if not roots:
        print("No threads here. A thread is a folder with a CHARTER.md; `loom init NAME` makes one.")
        return 1
    gpu_owners: dict[str, list[str]] = {}
    had_error = False
    for root in roots:
        try:
            thread = Thread(str(root))
            live = running_info(thread)
            if live and live.get("gpu") and str(live["gpu"]).lower() != "none":
                for idx in str(live["gpu"]).split(","):
                    idx = idx.strip()
                    if idx:
                        gpu_owners.setdefault(idx, []).append(thread.root.name)
            print("\n".join(describe(thread, live)) + "\n")
        except LoomError as exc:
            had_error = True
            print(f"{root.name}: ERROR ({exc})\n")
    for idx, owners in sorted(gpu_owners.items()):
        if len(owners) > 1:
            print(f"! GPU conflict: GPU {idx} is assigned to {', '.join(owners)}.")
    used, free = disk(roots[0])
    print(f"Disk {used}% full, {human(free)} free.")
    for line in gpu_lines(gpus()):
        print(line)
    return 1 if had_error else 0


def cmd_stop(args) -> int:
    roots = discover_threads(args.folders, args.home)
    if not roots:
        print("No threads here to stop.")
        return 1
    for root in roots:
        thread = Thread(str(root))
        atomic_write(thread.store / "STOP", f"stopped at {now()}\n")
        live = running_info(thread)
        if live and args.force and isinstance(live.get("pid"), int) and live["pid"] != os.getpid():
            try:
                os.kill(live["pid"], signal.SIGTERM)
                print(f"{thread.root.name}: wrote .loom/STOP and sent SIGTERM to pid {live['pid']}.")
            except OSError as exc:
                print(f"{thread.root.name}: wrote .loom/STOP (could not signal pid {live['pid']}: {exc}).")
        elif live:
            print(f"{thread.root.name}: wrote .loom/STOP (pid {live.get('pid', '?')} will stop after "
                  "the current cycle).")
        else:
            print(f"{thread.root.name}: wrote .loom/STOP (not currently running).")
    return 0


def _strip_leading_dash(raw: list[str] | None) -> list[str]:
    items = list(raw or [])
    if items and items[0] == "--":
        return items[1:]
    return items


def _resolve_cycle_agents(args, config: dict, mode: str) -> list:
    """Resolve the ordered fallback list of AgentSpec objects for this cycle mode."""
    raw_cmd = _strip_leading_dash(args.cmd)
    role_flag = {
        "stepback": args.stepback_agent,
        "cleanup": args.cleanup_agent,
    }.get(mode)
    if role_flag:
        return _agents.resolve_specs(role_flag, config.get("agents"))
    if raw_cmd:
        return [_agents.raw_command_spec(raw_cmd)]
    if args.agent:
        return _agents.resolve_specs(args.agent, config.get("agents"))
    configured = config.get("agents") or {}
    for key in (mode, "work", "default"):
        if key in configured and configured[key]:
            return _agents.resolve_specs(key, configured)
    raise LoomError(
        "give an agent with `--agent NAME` (claude, codex, agy, grok, dsh, deepseek, xai, "
        "openai, gemini, anthropic, api, app) or after `--`, for example: "
        "`loom run --agent claude` or `loom run -- claude -p`"
    )


def _spawn_background(thread: Thread, args) -> int:
    log_path = thread.store / "run.log"
    thread.store.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--home", str(thread.root), "run",
           "--max-cycles", str(args.max_cycles), "--pause", str(args.pause)]
    if args.hours is not None:
        cmd.extend(["--hours", str(args.hours)])
    if args.timeout is not None:
        cmd.extend(["--timeout", str(args.timeout)])
    if args.gpu is not None:
        cmd.extend(["--gpu", args.gpu])
    if args.agent:
        cmd.extend(["--agent", args.agent])
    if args.stepback_agent:
        cmd.extend(["--stepback-agent", args.stepback_agent])
    if args.cleanup_agent:
        cmd.extend(["--cleanup-agent", args.cleanup_agent])
    raw_cmd = _strip_leading_dash(args.cmd)
    if raw_cmd:
        cmd.append("--")
        cmd.extend(raw_cmd)

    with log_path.open("a", encoding="utf-8") as log_handle:
        log_handle.write(f"\n--- loom run started {now()} ---\n")
        log_handle.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(thread.root),
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = log_path.read_text(encoding="utf-8").splitlines()[-10:]
            for line in tail:
                print(line)
            return rc
        if running_info(thread) is not None:
            break
        time.sleep(0.05)

    print(f"Started {thread.root.name} in background (pid {proc.pid}, log: {log_path}).")
    print("Watch with `loom threads` and stop cleanly with `loom stop`.")
    return 0


def cmd_run(args) -> int:
    if args.max_cycles < 1:
        raise LoomError("--max-cycles must be >= 1")
    if not math.isfinite(args.pause) or args.pause < 0:
        raise LoomError("--pause must be >= 0")
    if args.hours is not None and (not math.isfinite(args.hours) or args.hours <= 0):
        raise LoomError("--hours must be > 0")
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout < 0):
        raise LoomError("--timeout must be >= 0")

    thread = Thread(args.home)
    config = thread.config()
    if thread.seal() != "sealed":
        raise LoomError(inspect(thread)["blocking"][0])

    # Validate every reachable cycle role up front before touching locks or backgrounding.
    role_specs = {role: _resolve_cycle_agents(args, config, role)
                  for role in ("work", "stepback", "cleanup")}
    initial_specs = role_specs.get(cycle_mode(thread), role_specs["work"])

    if args.bg:
        info = running_info(thread)
        if info is not None:
            raise LoomError(f"thread {thread.root.name} is already running ({_format_runner_info(info)})")
        if any(all(spec.kind == "app" for spec in specs) for specs in role_specs.values()):
            raise LoomError("`--agent app` is interactive and cannot be run with `--bg`")
        return _spawn_background(thread, args)

    gpu_spec = parse_gpu_spec(args.gpu if args.gpu is not None else config["resources"].get("gpu", ""))
    timeout = float(config["cycle"]["timeout_seconds"]) if args.timeout is None else float(args.timeout)
    stop_file, started, unclosed, closed_in_run = thread.store / "STOP", time.monotonic(), 0, 0

    def say(text: str) -> None:
        print(f"[loom] {text}", flush=True)

    lock = ThreadLock(thread)
    lock.acquire({"pid": os.getpid(), "agent": initial_specs[0].label,
                  "started": now(), "cycle": len(thread.cycles()) + 1, "gpu": gpu_spec})
    # Clear any stale STOP marker only AFTER we exclusively own the thread lock.
    stop_file.unlink(missing_ok=True)

    prev_sigterm = None
    in_main_thread = threading.current_thread() is threading.main_thread()
    stopping = False
    if in_main_thread:
        def _on_sigterm(_signum, _frame):
            nonlocal stopping
            if not stopping:
                stopping = True
                raise _StopSignal()
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_sigterm)

    try:
        for _ in range(args.max_cycles):
            report = inspect(thread)
            if stop_file.exists():
                say("stopped: .loom/STOP is present.")
                return 0
            if report["sealed"] != "sealed":
                say("stopped: " + report["blocking"][0])
                return 1
            cycles = thread.cycles()
            if report["finished"] and cycles \
                    and (report["next_problem"] or next_step(thread) == cycles[-1].get("next")):
                say('stopped: the thread is already finished. Edit CHARTER.md and run `loom seal`, '
                    'or set a new "## Next" in STATE.md, to continue.')
                return 0
            if report["disk"] >= report["stop_at"]:
                scratch_dir = thread.root / config["resources"]["scratch"]
                if config["resources"].get("auto_clean_scratch") and scratch_dir.is_dir():
                    freed = clean_scratch(thread)
                    if freed:
                        say(f"auto-cleaned {config['resources']['scratch']}/ ({human(freed)} freed).")
                        report = inspect(thread)
                if report["disk"] >= report["stop_at"]:
                    extra = ""
                    if scratch_dir.is_dir():
                        sz = folder_size(scratch_dir)
                        if sz:
                            extra = f" ({config['resources']['scratch']}/ holds {human(sz)}.)"
                    say(f"stopped: the disk is {report['disk']}% full. Free space, then run again.{extra}")
                    return 1
            if report["thread_quota_problem"] and config["resources"].get("auto_clean_scratch"):
                scratch_dir = thread.root / config["resources"]["scratch"]
                if scratch_dir.is_dir():
                    freed = clean_scratch(thread)
                    if freed:
                        say(f"auto-cleaned {config['resources']['scratch']}/ ({human(freed)} freed).")
                        report = inspect(thread)
            if args.hours and time.monotonic() - started > args.hours * 3600:
                say(f"stopped: {args.hours:g} hours are up.")
                return 0

            before = len(thread.cycles())
            mode = cycle_mode(thread, report)
            specs = _resolve_cycle_agents(args, config, mode)
            cycle_closed = False
            all_unavailable = True
            attempted_in_cycle = False
            last_unavailable = ""

            for attempt_idx, spec in enumerate(specs):
                nudge = unclosed > 0 or attempted_in_cycle
                prompt = build_run_prompt(thread, nudge=nudge, gpu_override=gpu_spec)
                env = dict(os.environ)
                env["LOOM_THREAD"] = thread.root.name
                env["LOOM_ROOT"] = str(thread.root)
                env["LOOM_SCRATCH"] = str(thread.root / config["resources"]["scratch"])
                env["LOOM_CYCLE_AGENT"] = spec.label
                if gpu_spec:
                    env["LOOM_GPU"] = gpu_spec
                    env["CUDA_VISIBLE_DEVICES"] = "" if gpu_spec.lower() == "none" else gpu_spec

                lock.update({"pid": os.getpid(), "agent": spec.label, "started": now(),
                             "cycle": before + 1, "gpu": gpu_spec})
                say(f"cycle {before + 1}: starting {spec.label}"
                    + (f" ({mode})" if mode != "work" else ""))
                t0 = time.monotonic()
                result = _agents.invoke(
                    spec, prompt, thread.root, env,
                    timeout=timeout if timeout > 0 else None,
                    cycle_closed=lambda: len(thread.cycles()) > before,
                )
                elapsed = int(round(time.monotonic() - t0))

                if result.stopped:
                    say(f"stopped: {result.reason or 'stopped by you'}.")
                    return 0

                if not result.unavailable:
                    all_unavailable = False
                    attempted_in_cycle = True
                else:
                    last_unavailable = result.reason

                cycles = thread.cycles()
                if len(cycles) > before:
                    cycle_closed = True
                    unclosed = 0
                    closed_in_run += 1
                    last = cycles[-1]
                    say(f"cycle {last['n']} closed ({last['kind']}) [{spec.label}, {elapsed}s]: "
                        f"{last['note']}")
                    if last["kind"] == "finished":
                        say('stopped: the thread reports the charter\'s "Done when" is met.')
                        return 0
                    if last["kind"] == "waiting":
                        say(f"stopped: the thread is waiting on you. See {STATE}.")
                        return 0
                    break

                why = f" ({result.reason})" if result.reason else ""
                if attempt_idx + 1 < len(specs):
                    nxt = specs[attempt_idx + 1].label
                    say(f"cycle {before + 1}: {spec.label} did not close the cycle{why}; trying {nxt}")
                elif why:
                    say(f"cycle {before + 1}: {spec.label} did not close the cycle{why}.")

            if not cycle_closed:
                if all_unavailable:
                    raise LoomError(last_unavailable or "no configured agent is available")
                unclosed += 1
                if unclosed >= 3:
                    say("stopped: the agent ended three times without closing a cycle. "
                        "Run `loom brief` yourself to see what it was asked to do.")
                    return 1
            if args.pause > 0:
                pause_end = time.monotonic() + args.pause
                while time.monotonic() < pause_end:
                    if stop_file.exists():
                        say("stopped: .loom/STOP is present.")
                        return 0
                    time.sleep(min(0.5, max(0.0, pause_end - time.monotonic())))
        if closed_in_run == 0:
            say(f"stopped: {args.max_cycles} attempt(s) ended without closing a cycle.")
            return 1
        if unclosed > 0:
            say(f"stopped: {closed_in_run} cycle(s) closed across {args.max_cycles} attempts "
                "(last attempt unclosed).")
            return 1
        if closed_in_run < args.max_cycles:
            say(f"stopped: {closed_in_run} cycle(s) closed across {args.max_cycles} attempts. "
                "Run again to continue.")
            return 0
        say(f"stopped: {closed_in_run} cycles run. Run again to continue.")
        return 0
    except KeyboardInterrupt:
        say("stopped by you.")
        return 0
    except _StopSignal:
        say("stopped: received SIGTERM.")
        return 0
    finally:
        lock.release()
        if in_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


def start_thread(root: Path) -> list[str]:
    root.mkdir(parents=True, exist_ok=True)
    made = []
    for name, body in ((CHARTER, CHARTER_TEMPLATE), (STATE, STATE_TEMPLATE), (CONFIG, CONFIG_TEMPLATE)):
        if not (root / name).exists():
            (root / name).write_text(body, encoding="utf-8")
            made.append(name)
    (root / DEFAULTS["resources"]["scratch"]).mkdir(exist_ok=True)
    return made


def cmd_init(args) -> int:
    root = Path(args.folder or args.home or ".").expanduser().resolve()
    made = start_thread(root)
    _claims.ensure_store(root)
    print(f"Thread ready at {root}" + (f" (new: {', '.join(made)})" if made else ""))
    print(f"  1. Fill in {CHARTER}: the goal, the question, when it is done, what is out of scope.")
    print("  2. loom seal")
    print("  3. loom run --agent claude      (or: codex, agy, grok, dsh, deepseek, xai, app)")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="loom", description="Keep research agents on the goal, simple, within "
                                 "resources, and working.")
    parser.add_argument("--version", action="version", version=f"loom {__version__}")
    parser.add_argument("--home", help="the thread's folder (default: here, or the nearest "
                                       "folder above with a CHARTER.md). For claims: the "
                                       "folder that holds .loom/ (default: $LOOM_HOME)")
    home_parent = argparse.ArgumentParser(add_help=False)
    home_parent.add_argument("--home", default=argparse.SUPPRESS,
                             help="the thread's folder (default: here, or nearest parent with CHARTER.md)")

    sub = parser.add_subparsers(dest="command", required=True)

    command = sub.add_parser("init", parents=[home_parent], help="start a thread here, or in FOLDER")
    command.add_argument("folder", nargs="?")
    command.set_defaults(func=cmd_init)

    sub.add_parser("seal", parents=[home_parent], help="freeze the charter and the budget") \
        .set_defaults(func=cmd_seal)
    sub.add_parser("brief", parents=[home_parent], help="what this cycle must be") \
        .set_defaults(func=cmd_brief)

    command = sub.add_parser("done", parents=[home_parent], help="close a cycle")
    command.add_argument("kind", choices=list(KINDS), metavar="KIND",
                         help="; ".join(f"{kind}: {meaning}" for kind, meaning in KINDS.items()))
    command.add_argument("note", help="one sentence: how this cycle moved toward the goal")
    command.set_defaults(func=cmd_done)

    sub.add_parser("check", parents=[home_parent],
                   help="the seal, the budget and the disk; exit 1 if any is broken") \
        .set_defaults(func=cmd_check)
    sub.add_parser("status", parents=[home_parent],
                   help="disk, GPU, CPU, ready agents, and largest folders") \
        .set_defaults(func=cmd_status)

    command = sub.add_parser("threads", parents=[home_parent], help="one short block per thread")
    command.add_argument("folders", nargs="*", help="threads, or folders that contain threads")
    command.set_defaults(func=cmd_threads)

    command = sub.add_parser("stop", parents=[home_parent], help="stop one or more running threads cleanly")
    command.add_argument("--force", action="store_true",
                         help="also send SIGTERM to a currently running runner process")
    command.add_argument("folders", nargs="*", help="threads, or folders that contain threads")
    command.set_defaults(func=cmd_stop)

    command = sub.add_parser("run", parents=[home_parent],
                             help="run cycle after cycle with any agent, API, or app")
    command.add_argument("--agent", metavar="SPEC",
                         help="preset, model@provider, alias, or comma-separated fallback list "
                              "(claude, codex, agy, grok, dsh, deepseek, xai, openai, gemini, "
                              "anthropic, api, app)")
    command.add_argument("--stepback-agent", metavar="SPEC",
                         help="optional agent override used specifically for step-back cycles")
    command.add_argument("--cleanup-agent", metavar="SPEC",
                         help="optional agent override used specifically for clean-up cycles")
    command.add_argument("--gpu", metavar="IDS",
                         help="pin this thread to GPU index(es), e.g. 0, 0,1, or none "
                              "(sets CUDA_VISIBLE_DEVICES)")
    command.add_argument("--max-cycles", type=int, default=20, metavar="N",
                         help="stop after N cycles (default 20)")
    command.add_argument("--hours", type=float, metavar="H", help="stop after H hours")
    command.add_argument("--pause", type=float, default=5, metavar="S",
                         help="seconds between cycles (default 5)")
    command.add_argument("--timeout", type=float, metavar="S",
                         help="max seconds per cycle attempt (default from loom.toml; 0 = unlimited)")
    command.add_argument("--bg", action="store_true",
                         help="run in the background and log output to .loom/run.log")
    command.add_argument("cmd", nargs=argparse.REMAINDER,
                         help="optional raw command after -- (prompt is added as the last "
                              "argument, or replaces {prompt})")
    command.set_defaults(func=cmd_run)

    _claims.register(sub, parents=[home_parent])

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (LoomError, _agents.AgentError, _claims.ClaimError) as exc:
        print(f"loom: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
