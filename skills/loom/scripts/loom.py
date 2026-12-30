#!/usr/bin/env python3
"""Loom: keep research agents on the goal, simple, within resources, and working.

Standard library only, Python 3.11+. A thread is a folder with a CHARTER.md.

The researcher runs:
  loom init [FOLDER]             start a thread: CHARTER.md, STATE.md, loom.toml, scratch/
  loom seal                      freeze the charter and the budget
  loom run --agent SPEC          run cycle after cycle (claude, codex, agy, grok, dsh,
                                 deepseek, xai, openai, gemini, anthropic, api, app,
                                 model@provider, fallback lists, or `-- <cmd>`)
  loom up [FOLDER ...]           start all runnable threads in the background
  loom watch [FOLDER ...]        live portfolio view: threads, GPU pool leases, cooldowns
  loom stop [FOLDER ...]         stop one or more running threads cleanly
  loom threads [FOLDER ...]      one short block per thread: live state, goal, asks
  loom status                    disk, GPU/pool, CPU, ready agents, cooldowns, folders
  loom hooks [show|install]      Claude Code, Codex & Antigravity lifecycle hooks

An agent runs, every cycle:
  loom brief                     what this cycle must be, with the charter and the state
  loom done KIND "NOTE"          close the cycle: principle, detail, cleanup, stepback,
                                 finished or waiting
  loom check                     the seal, the budget and the disk, as an exit code
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import difflib
import errno
import fcntl
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

__version__ = "1.2.8"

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


_pool = _load_sibling("pool")
_agents = _load_sibling("agents")
_hooks = _load_sibling("hooks")
_ops = _load_sibling("ops") if (Path(__file__).resolve().parent / "ops.py").is_file() else None


class _SelfModule:
    """Live proxy to this module's globals even when loaded without sys.modules registration."""

    def __getattr__(self, name: str):
        g = globals()
        if name in g:
            return g[name]
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def __setattr__(self, name: str, value) -> None:
        globals()[name] = value

    def __dir__(self) -> list[str]:
        return sorted(globals())


def _self_module():
    mod = sys.modules.get(__name__)
    if mod is not None and getattr(mod, "__dict__", None) is globals():
        return mod
    return _SelfModule()

# Re-exported and shared primitives for callers, hooks, ops, and tests.
parse_gpu_spec = _pool.parse_gpu_spec
_open_lockfile = _pool._open_lockfile
_read_lock_json = _pool._read_json
now = _pool._now


def flat(value) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def clip(value: str, limit: int = 240) -> str:
    return value if len(value) <= limit else value[: limit - 1] + "…"


def atomic_write(path: Path, text: str) -> None:
    _pool._atomic_write_bytes(path, text.encode("utf-8"))


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = (
        os.O_RDWR | os.O_CREAT | os.O_APPEND
        | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    fd = os.open(str(path), flags, 0o666)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, f"{path} must be a regular file")
        os.set_blocking(fd, True)
        os.set_inheritable(fd, False)
        handle = os.fdopen(fd, "a+", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0, os.SEEK_END)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RESERVED_SCRATCH_ROOTS = frozenset({".loom", ".git", "charter.md", "state.md", "loom.toml"})


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_is_symlink(path: Path) -> bool:
    try:
        return path.is_symlink()
    except OSError:
        return False


def _has_lstat_entry(path: Path) -> bool:
    try:
        os.lstat(path)
        return True
    except OSError:
        return False


def _reject_json_const(tok: str) -> None:
    raise ValueError(f"invalid JSON constant: {tok}")


def _read_regular_text(
    path: Path,
    *,
    label: str = "",
    missing_ok: bool = False,
    corrupt_msg: bool = False,
    reject_nul: bool = False,
) -> str | None:
    name, verb = (label or str(path)), ("is corrupted" if corrupt_msg else "could not be read")
    try:
        fh, _st, kind = _pool._open_regular_read(path, nofollow=True)
    except OSError as exc:
        raise LoomError(f"{name} {verb}: {exc}") from exc
    if kind == "missing":
        if missing_ok:
            return None
        raise LoomError(f"file not found: {name}")
    if kind == "symlink":
        raise LoomError(f"{name} must be a regular file, not a symlink")
    if kind == "nonregular":
        raise LoomError(f"{name} must be a regular file")
    assert fh is not None
    try:
        with fh:
            raw = fh.read()
        if reject_nul and b"\x00" in raw:
            raise ValueError("contains NUL bytes")
        return raw.decode("utf-8-sig")
    except (UnicodeDecodeError, OSError, ValueError) as exc:
        raise LoomError(f"{name} {verb}: {exc}") from exc


def _rel_under_prefix(repo_rel: str, thread_prefix: Path) -> str | None:
    if thread_prefix == Path("."):
        return repo_rel
    try:
        return Path(repo_rel).relative_to(thread_prefix).as_posix()
    except ValueError:
        return None


def _validate_rel_subpath(raw: str, *, allow_trailing_slash: bool = True) -> Path | None:
    """Validate a clean relative path strictly inside a root (no `..`, `.`, `~`, `\\`, NUL, or abs)."""
    if not isinstance(raw, str):
        return None
    tok = raw.strip()
    if not tok or "\x00" in tok or "\\" in tok or tok.startswith("~"):
        return None
    if allow_trailing_slash:
        tok = tok.rstrip("/")
        if not tok:
            return None
    if tok.startswith("/"):
        return None
    segs = tok.split("/")
    if any(seg in ("", ".", "..") for seg in segs):
        return None
    rel = Path(*segs)
    if rel.is_absolute() or not rel.parts:
        return None
    return rel


def _safe_thread_path(
    root: Path,
    raw_rel: str,
    *,
    reject_symlinks: bool = True,
    reject_parent_symlinks: bool = True,
    allow_file_parent: bool = False,
) -> Path:
    """Resolve a relative path strictly inside `root` without escaping or traversing symlinks."""
    rel = _validate_rel_subpath(raw_rel)
    if rel is None:
        raise LoomError(f"unsafe path outside thread root: {raw_rel!r}")
    root_resolved = root.resolve()
    cur = root_resolved
    for idx, part in enumerate(rel.parts):
        cur = cur / part
        is_last = idx == len(rel.parts) - 1
        if cur.is_symlink():
            if (is_last and reject_symlinks) or (not is_last and reject_parent_symlinks):
                bad = cur.relative_to(root_resolved).as_posix()
                kind = "symlink" if is_last else "symlink directory"
                raise LoomError(f"refusing to traverse {kind} inside thread: {bad}")
        if not is_last and allow_file_parent and cur.exists() and not cur.is_dir():
            break
    dest = root_resolved / rel
    if dest == root_resolved or not dest.is_relative_to(root_resolved):
        raise LoomError(f"path escapes thread root: {raw_rel!r}")
    if reject_symlinks:
        try:
            resolved = dest.resolve()
        except OSError as exc:
            raise LoomError(f"cannot resolve thread path {raw_rel!r}: {exc}") from exc
        if resolved == root_resolved or not resolved.is_relative_to(root_resolved):
            raise LoomError(f"path escapes thread root: {raw_rel!r}")
    return dest


def load_toml(path: Path) -> dict:
    raw = _read_regular_text(path)
    try:
        return tomllib.loads(raw or "")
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
    "cycle": {
        "step_back_every": 5,
        "detail_streak": 3,
        "timeout_seconds": 1800,
        "verify_cmd": "",
        "verify_timeout_seconds": 300,
        "auto_commit": False,
    },
    "resources": {
        "disk_clean_at": 80,
        "disk_stop_at": 90,
        "thread_gb": 0,
        "scratch": "scratch",
        "gpu": "",
        "gpu_pool": "",
        "gpu_wait_seconds": 0,
        "auto_clean_scratch": False,
        "log_max_mb": 5,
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

# Folders that hold data and outputs, not code. They are not counted against the budget.
ignore = ["data", "results", "checkpoints", "wandb", "venv", "node_modules"]

[budget]
files = 12          # files the project may hold (loom's own files and ignored folders excluded)
depth = 2           # folder levels below the project root
state_lines = 120   # STATE.md is the thread's only memory, and it stays short

[cycle]
step_back_every = 5 # every fifth cycle is a step back: no code, only the big picture
detail_streak = 3   # three detail cycles in a row also force a step back
timeout_seconds = 1800  # kill a hung cycle after 30 minutes (0 = no limit)
# verify_cmd = "pytest -q"  # optional: gate command that must pass before `loom done finished`
# auto_commit = false       # optional: git-commit each closed cycle when thread is a git repo

[resources]
disk_clean_at = 80  # percent full: the next cycle may only clean up
disk_stop_at = 90   # percent full: `loom run` stops
scratch = "scratch" # temporary files go here and may be deleted at any time
# thread_gb = 50    # optional: per-thread folder size limit in GB (0 = unlimited)
# gpu = "0"         # optional: pin GPU ("0", "0,1", "none") or lease dynamically ("pool", "pool:2")
# gpu_pool = "0,1,2,3"  # optional: candidate GPUs for dynamic pool leasing (default: auto-detect)
# auto_clean_scratch = false  # set true to auto-empty scratch/ if disk or thread_gb hits limit
# log_max_mb = 5    # optional: rotate .loom/run.log above this size in MB (0 = disabled)

# Optional per-role agent defaults (always overridable by CLI `--agent`).
# [agents]
# work = "claude,codex,deepseek"
# stepback = "opus@claude"
# cleanup = "deepseek"
"""

STEPBACK_TEXT = """Forbidden: writing or editing any code file, editing CHARTER.md or loom.toml, or running experiments.

1. Re-read the charter, inspect the project files, and review recent cycles below.
2. Rewrite "## Big picture" in STATE.md answering:
   - What is the biggest unknown between here and "Done when"?
   - Were recent cycles aimed at it? If not, what should be dropped?
   - What can be deleted or merged?
3. Write a new "## Next" in STATE.md targeting that biggest unknown.

Close this cycle with:
    {loom} done stepback "<what changed in the plan>"
If "Done when" is already met:
    {loom} done finished "<what shows it>\""""

CLEANUP_TEXT = """Fix every item below by deleting, merging, or freeing space before any other work:

{problems}

Forbidden: adding new files, increasing code size, editing CHARTER.md or loom.toml, or moving files into `{scratch}/` or ignored folders to hide them.

Close this cycle (with STATE.md valid and within budget) with:
    {loom} done cleanup "<what you removed>\""""

WAITING_TEXT = """This thread is paused on a question under "## Waiting on the researcher" below.

Forbidden: speculative code edits or experiments until the researcher answers.
Researcher unblocks with `loom answer "<decision>"` (or by updating "## Next" in STATE.md)."""

FINISHED_TEXT = """This thread already met "Done when".

To continue, edit CHARTER.md and run `loom seal`, or write a new "## Next" in STATE.md."""

WORK_TEXT = """Do the single smallest step under "## Next" in STATE.md toward "Done when".

Rules:
- Forbidden: editing CHARTER.md, loom.toml, or `.loom/`; putting temporary files outside `{scratch}/`.
- Edit an existing file before creating a new one; keep the project small.
- Start a ready experiment on an idle GPU before refactoring.
- Need the researcher? Write the question under "## Waiting on the researcher" in STATE.md and keep going on what you can. Do not stop to ask.

Step kinds:
- principle: changes the method/experiment or runs an experiment that decides something.
- detail: anything else that adds (options, logging, plots, polish, refactoring). Skip unless the goal needs it.

Close this cycle by rewriting STATE.md with a new "## Next" (and "## Big picture" if changed), then run ONE of:
    {loom} done principle "<one sentence: how this moved toward the goal>"
    {loom} done detail "<one sentence: how this moved toward the goal>"
When "Done when" is met:
    {loom} done finished "<what shows it>"
Only if nothing at all can move until the researcher answers (write the question in STATE.md first):
    {loom} done waiting "<what you need>\""""

RUN_PROMPT = (
    "Loom unattended run. Do only the single cycle in the brief below, then stop. "
    "Nobody is watching—do not ask interactive questions. "
    "Run `{loom} check` anytime and close the cycle with the exact `done` command in the brief."
)

NUDGE_PREFIX = (
    "NOTE: The previous attempt ended without closing this cycle with `loom done`. "
    "Inspect what is already done here, finish the step, update STATE.md, and run "
    "the closing `done` command in the brief below.\n\n"
)


def me() -> str:
    """How to call this script from a shell, whatever name it was installed under."""
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))}"


_MD_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def _iter_md_lines(text: str):
    """Yield `(line, in_fence)` across Markdown lines, tracking CommonMark ```/~~~ fences."""
    fence_char, fence_len = "", 0
    for line in text.lstrip("\ufeff").splitlines():
        if fence_char:
            stripped = line.lstrip(" ")
            if (
                len(line) - len(stripped) <= 3
                and stripped.startswith(fence_char * fence_len)
                and not stripped.lstrip(fence_char).strip(" \t")
            ):
                fence_char, fence_len = "", 0
            yield line, True
            continue
        match = _MD_FENCE_OPEN_RE.match(line)
        if match:
            marker, rest = match.group(1), match.group(2)
            if marker[0] != "`" or "`" not in rest:
                fence_char, fence_len = marker[0], len(marker)
                yield line, True
                continue
        yield line, False


def _render_state_for_brief(text: str) -> str:
    """Drop STATE.md title preamble and demote real (non-fenced) `## ` headings to `### `."""
    lines = list(_iter_md_lines(text))
    first_h2 = next(
        (idx for idx, (line, in_fence) in enumerate(lines) if not in_fence and line.startswith("## ")),
        None,
    )
    chosen = lines[first_h2:] if first_h2 is not None else lines
    return "\n".join(
        ("### " + line[3:].strip()) if (not in_fence and line.startswith("## ")) else line
        for line, in_fence in chosen
    ).strip()


def sections(text: str) -> dict[str, str]:
    found, name = {}, None
    for line, in_fence in _iter_md_lines(text):
        if not in_fence and line.startswith("## "):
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
    if not isinstance(stamp, str) or not stamp:
        return str(stamp or "")
    then, cur = _parse_utc(stamp), _parse_utc(now())
    if then is None or cur is None:
        return stamp
    minutes = int((cur - then).total_seconds() // 60)
    if minutes < 1:
        return "just now"
    if minutes < 90:
        return f"{minutes} min ago"
    return f"{minutes // 60} h ago" if minutes < 48 * 60 else f"{minutes // 1440} days ago"


# The machine. Each probe is a plain function so a test can replace it.

def disk(path: Path) -> tuple[int, int]:
    """Percent of the disk in use, and bytes free."""
    usage = shutil.disk_usage(path)
    if usage.total <= 0:
        return 0, max(0, usage.free)
    return round(100 * (usage.total - usage.free) / usage.total), usage.free


def gpus() -> list[dict]:
    tool = shutil.which("nvidia-smi")
    if not tool:
        return []
    try:
        proc = subprocess.run(
            [tool, "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    found = []
    for line in proc.stdout.splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) < 4 or not cells[0] or not _pool._valid_gpu_id(cells[0]):
            continue
        found.append({
            "index": cells[0],
            "busy": int(_pool._finite_nonneg(cells[1])),
            "used": _pool._finite_nonneg(cells[2]) * 2 ** 20,
            "total": _pool._finite_nonneg(cells[3]) * 2 ** 20,
        })
    return found


def folder_size(path: Path) -> int:
    total = 0
    seen: set[tuple[int, int]] = set()
    skip_nested = _safe_is_file(path / CHARTER)
    for folder, dirs, names in os.walk(path, onerror=lambda _error: None):
        if skip_nested:
            dirs[:] = [d for d in dirs
                       if os.path.islink(os.path.join(folder, d))
                       or not _safe_is_file(Path(folder) / d / CHARTER)]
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


def filter_gpus(found: list[dict], gpu_spec: str) -> list[dict]:
    if not gpu_spec or _pool.pool_request_count(gpu_spec) > 0:
        return found
    if gpu_spec.lower() == "none":
        return []
    allowed = {part.strip() for part in gpu_spec.split(",") if part.strip()}
    return [gpu for gpu in found if str(gpu["index"]) in allowed]


def gpu_lines(found: list[dict], *, encourage_start: bool = True) -> list[str]:
    lines = []
    for gpu in found:
        if gpu["busy"] < 10:
            lines.append(
                f"GPU {gpu['index']}  idle. Start the next experiment on it."
                if encourage_start else f"GPU {gpu['index']}  idle"
            )
        else:
            lines.append(f"GPU {gpu['index']}  {gpu['busy']}% busy, "
                         f"{human(gpu['used'])} of {human(gpu['total'])} memory")
    return lines


class Thread:
    def __init__(self, start: str | None = None):
        here = Path(start).expanduser().resolve() if start else Path.cwd().resolve()
        for folder in ([here] if start else [here, *here.parents]):
            charter = folder / CHARTER
            try:
                cst = os.lstat(charter)
            except OSError:
                continue
            if stat.S_ISLNK(cst.st_mode):
                raise LoomError(f"{CHARTER} must be a regular file, not a symlink")
            if not stat.S_ISREG(cst.st_mode):
                raise LoomError(f"{CHARTER} must be a regular file")
            store = folder / STORE
            try:
                sst = os.lstat(store)
            except FileNotFoundError:
                sst = None
            except OSError as exc:
                raise LoomError(f"{STORE} could not be accessed: {exc}") from exc
            if sst is not None:
                if stat.S_ISLNK(sst.st_mode):
                    raise LoomError(f"{STORE} must be a regular directory, not a symlink")
                if not stat.S_ISDIR(sst.st_mode):
                    raise LoomError(f"{STORE} must be a directory")
            self.root, self.store = folder, store
            return
        raise LoomError(f"no {CHARTER} here; run `loom init` to start a thread")

    def text(self, name: str) -> str:
        path = self.root / name
        try:
            fh, _st, kind = _pool._open_regular_read(path, nofollow=True)
        except OSError as exc:
            raise LoomError(f"{path} could not be read: {exc}") from exc
        if kind is not None or fh is None:
            return ""
        try:
            with fh:
                raw = fh.read()
            if b"\x00" in raw:
                raise ValueError("contains NUL bytes")
            return raw.decode("utf-8-sig")
        except (UnicodeDecodeError, OSError, ValueError) as exc:
            raise LoomError(f"{path} could not be read: {exc}") from exc

    def config(self) -> dict:
        merged = {key: dict(value) if isinstance(value, dict) else list(value)
                  for key, value in DEFAULTS.items()}
        cfg_path = self.root / CONFIG
        raw_cfg = _read_regular_text(cfg_path, label=CONFIG, missing_ok=True)
        try:
            given = tomllib.loads(raw_cfg) if raw_cfg is not None else {}
        except tomllib.TOMLDecodeError as exc:
            raise LoomError(f"{cfg_path} is not valid TOML: {exc}")
        for key, value in given.items():
            if isinstance(merged.get(key), dict) and isinstance(value, dict):
                merged[key].update(value)
            else:
                merged[key] = value
        _validate_config(merged)
        return merged

    def cycles(self) -> list[dict]:
        path = self.store / "cycles.jsonl"
        raw = _read_regular_text(path, missing_ok=True, corrupt_msg=True, reject_nul=True)
        if raw is None:
            return []
        records: list[dict] = []
        for lineno, line in enumerate(raw.splitlines(), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line, parse_constant=_reject_json_const)
            except (json.JSONDecodeError, ValueError) as exc:
                raise LoomError(f"{path} is corrupted (line {lineno}): {exc}")
            if not isinstance(obj, dict):
                raise LoomError(f"{path} is corrupted (line {lineno}): expected JSON object")
            records.append(obj)
        return records

    def charter_hash(self) -> str:
        return hashlib.sha256(self.text(CHARTER).encode()).hexdigest()[:16]

    def fingerprint(self) -> str:
        return hashlib.sha256((self.text(CHARTER) + "\0" + self.text(CONFIG)).encode()).hexdigest()

    def seal(self) -> str:
        path = self.store / "seal.json"
        raw = _read_regular_text(path, missing_ok=True, corrupt_msg=True, reject_nul=True)
        if raw is None:
            return "unsealed"
        try:
            data = json.loads(raw)
            if not isinstance(data, dict) or not isinstance(data.get("sha"), str):
                raise TypeError("seal.json must contain a string 'sha'")
            sha = data["sha"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise LoomError(f"{path} is corrupted: {exc}")
        return "sealed" if sha == self.fingerprint() else "changed"

    def _walk_tree(self) -> tuple[list[Path], list[str]]:
        """Walk budget-counted files and record pruned child-thread subdirectories."""
        config = self.config()
        skipped = _normalized_ignores(config)
        found: list[Path] = []
        children: list[str] = []
        for folder, dirs, names in os.walk(self.root, onerror=lambda _error: None):
            inside = Path(folder).relative_to(self.root)
            keep_dirs: list[str] = []
            for d in sorted(dirs):
                if d.startswith((".", "__")):
                    continue
                rel_dir = (inside / d).as_posix()
                if rel_dir in skipped:
                    continue
                dpath = Path(folder) / d
                if dpath.is_symlink():
                    continue
                if _safe_is_file(dpath / CHARTER):
                    children.append(rel_dir)
                    continue
                keep_dirs.append(d)
            dirs[:] = keep_dirs
            for name in sorted(names):
                if name.startswith(".") or (inside == Path(".") and name in (CHARTER, STATE, CONFIG)):
                    continue
                found.append(inside / name)
        return found, sorted(children)

    def files(self) -> list[Path]:
        """Every file that counts against the budget, relative to the thread's root."""
        return self._walk_tree()[0]


def _normalized_ignores(config: dict) -> set[str]:
    out = {Path(item.strip()).as_posix() for item in config["ignore"] if item.strip()}
    scratch = config["resources"]["scratch"].strip()
    if scratch:
        out.add(Path(scratch).as_posix())
    return out


def _req_int(section: str, name: str, value, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        bound = f"in {minimum}..{maximum}" if maximum is not None else f">= {minimum}"
        raise LoomError(f"{CONFIG}: {section}.{name} must be an integer {bound}")
    if maximum is not None and value > maximum:
        raise LoomError(f"{CONFIG}: {section}.{name} must be an integer in {minimum}..{maximum}")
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


_CONFIG_SECTION_HINTS: dict[tuple[str, str], str] = {
    ("resources", "ignore"): "did you mean top-level ignore = [...] before [budget]?",
    ("cycle", "verify"): "did you mean cycle.verify_cmd?",
    ("cycle", "verify_timeout"): "did you mean cycle.verify_timeout_seconds?",
    ("cycle", "timeout"): "did you mean cycle.timeout_seconds?",
    ("budget", "max_files"): "did you mean budget.files?",
    ("budget", "max_depth"): "did you mean budget.depth?",
    ("budget", "max_state_lines"): "did you mean budget.state_lines?",
    ("resources", "gpu_wait"): "did you mean resources.gpu_wait_seconds?",
}


def _unknown_top_key_hint(key: str) -> str:
    allowed = sorted(DEFAULTS)
    for sec in ("budget", "cycle", "resources"):
        if key in DEFAULTS[sec]:
            return f"did you mean [{sec}] {key} = ...?"
    close = difflib.get_close_matches(key, allowed, n=1, cutoff=0.6)
    if close:
        suggestion = f"[{close[0]}]" if isinstance(DEFAULTS[close[0]], dict) else close[0]
        return f"did you mean {suggestion}?"
    return f"valid top-level keys: {', '.join(allowed)}"


def _unknown_section_key_hint(section: str, key: str) -> str:
    explicit = _CONFIG_SECTION_HINTS.get((section, key))
    if explicit:
        return explicit
    if key == "ignore":
        return "did you mean top-level ignore = [...] before [budget]?"
    for other in ("budget", "cycle", "resources"):
        if other != section and key in DEFAULTS[other]:
            return f"did you mean {other}.{key}?"
    allowed = sorted(DEFAULTS[section])
    close = difflib.get_close_matches(key, allowed, n=1, cutoff=0.6)
    if close:
        return f"did you mean {section}.{close[0]}?"
    return f"valid keys in [{section}]: {', '.join(allowed)}"


def _validate_config(config: dict) -> None:
    allowed_top = set(DEFAULTS)
    for key in sorted(config):
        if key not in allowed_top:
            raise LoomError(f"{CONFIG}: unknown top-level key {key!r} ({_unknown_top_key_hint(key)})")
    for table in ("budget", "cycle", "resources", "agents"):
        if not isinstance(config.get(table), dict):
            raise LoomError(f"{CONFIG}: [{table}] must be a table")
    for table in ("budget", "cycle", "resources"):
        allowed_keys = set(DEFAULTS[table])
        for key in sorted(config[table]):
            if key not in allowed_keys:
                raise LoomError(
                    f"{CONFIG}: unknown key {table}.{key} ({_unknown_section_key_hint(table, key)})"
                )
    budget = config["budget"]
    cycle = config["cycle"]
    resources = config["resources"]
    _req_int("budget", "files", budget.get("files"), 1)
    _req_int("budget", "depth", budget.get("depth"), 0)
    _req_int("budget", "state_lines", budget.get("state_lines"), 10)
    _req_int("cycle", "step_back_every", cycle.get("step_back_every"), 2)
    _req_int("cycle", "detail_streak", cycle.get("detail_streak"), 1)
    _req_num("cycle", "timeout_seconds", cycle.get("timeout_seconds"), 0)
    verify_cmd = cycle.get("verify_cmd", "")
    if isinstance(verify_cmd, str):
        if "\x00" in verify_cmd or (verify_cmd != "" and not verify_cmd.strip()):
            raise LoomError(f"{CONFIG}: cycle.verify_cmd cannot be whitespace-only or contain NUL")
    elif isinstance(verify_cmd, list):
        if not verify_cmd or any(not isinstance(x, str) or not x.strip() or "\x00" in x for x in verify_cmd):
            raise LoomError(f"{CONFIG}: cycle.verify_cmd list must contain non-empty strings")
    else:
        raise LoomError(f"{CONFIG}: cycle.verify_cmd must be a string or list of strings")
    _req_num("cycle", "verify_timeout_seconds", cycle.get("verify_timeout_seconds", 300), 0)
    if not isinstance(cycle.get("auto_commit", False), bool):
        raise LoomError(f"{CONFIG}: cycle.auto_commit must be true or false")
    # 1..100 enforces disk %; 101 is the established sentinel that disables disk thresholds.
    clean_at = _req_int("resources", "disk_clean_at", resources.get("disk_clean_at"), 1, 101)
    stop_at = _req_int("resources", "disk_stop_at", resources.get("disk_stop_at"), 1, 101)
    if stop_at < clean_at:
        raise LoomError(f"{CONFIG}: resources.disk_stop_at must be >= resources.disk_clean_at")
    _req_num("resources", "thread_gb", resources.get("thread_gb"), 0)
    _req_num("resources", "gpu_wait_seconds", resources.get("gpu_wait_seconds", 0), 0)
    _req_num("resources", "log_max_mb", resources.get("log_max_mb", 5), 0)
    if not isinstance(resources.get("auto_clean_scratch"), bool):
        raise LoomError(f"{CONFIG}: resources.auto_clean_scratch must be true or false")
    for key, parser_fn in (("gpu", parse_gpu_spec), ("gpu_pool", _pool.parse_gpu_pool_list)):
        val = resources.get(key, "")
        if isinstance(val, bool) or not isinstance(val, (str, int, list)):
            raise LoomError(f"{CONFIG}: resources.{key} must be a string, integer, or list of GPU IDs")
        if isinstance(val, list) and any(isinstance(x, bool) or not isinstance(x, (str, int)) for x in val):
            raise LoomError(f"{CONFIG}: resources.{key} entries must be strings or integers")
        try:
            parser_fn(val)
        except _pool.PoolError as exc:
            raise LoomError(f"{CONFIG}: resources.{key}: {exc}")
    scratch_raw = resources.get("scratch", "")
    scratch_rel = _validate_rel_subpath(scratch_raw) if isinstance(scratch_raw, str) else None
    if scratch_rel is None or scratch_rel.parts[0].lower() in _RESERVED_SCRATCH_ROOTS:
        raise LoomError(f"{CONFIG}: resources.scratch must be a subfolder name inside the thread")
    ignore = config.get("ignore")
    if not isinstance(ignore, list) or any(not isinstance(item, str) for item in ignore):
        raise LoomError(f"{CONFIG}: ignore must be a list of folder names")
    for item in ignore:
        tok = item.strip()
        if tok and _validate_rel_subpath(tok) is None:
            raise LoomError(f"{CONFIG}: ignore entry {item!r} must be a relative subfolder inside the thread")
    for key, val in config["agents"].items():
        bad_str = isinstance(val, str) and ("\x00" in val or not val.strip())
        bad_list = isinstance(val, list) and (not val or any(not isinstance(x, str) or not x.strip() or "\x00" in x for x in val))
        if not isinstance(val, (str, list, dict)) or bad_str or bad_list:
            raise LoomError(f"{CONFIG}: agents.{key} must be a non-empty string, list of strings, or table")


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
        handle = _open_lockfile(self.path)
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
        self._handle.write(json.dumps(meta, ensure_ascii=False) + "\n")
        self._handle.flush()
        self._handle.truncate(self._handle.tell())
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


def _parse_utc(stamp: str | None) -> _dt.datetime | None:
    if not isinstance(stamp, str) or not stamp.strip():
        return None
    val = stamp.strip()
    if "T" not in val and " " not in val:
        return None
    try:
        dt = _dt.datetime.fromisoformat(val)
        return dt.replace(tzinfo=_dt.timezone.utc) if dt.tzinfo is None else dt
    except ValueError:
        return None


def _format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"{secs}s"
    mins, rem_s = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m{rem_s:02d}s" if rem_s else f"{mins}m"
    hours, rem_m = divmod(mins, 60)
    return f"{hours}h{rem_m:02d}m" if rem_m else f"{hours}h"


def _cycle_elapsed_seconds(info: dict) -> int | None:
    started = _parse_utc(info.get("cycle_started"))
    cur = _parse_utc(now())
    if started is None or cur is None:
        return None
    return max(0, int((cur - started).total_seconds()))


def _cooldown_remaining_seconds(info: dict) -> int | None:
    raw = info.get("cooldown_until")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
        return max(0, int(math.ceil(float(raw) - time.time())))
    parsed = _parse_utc(raw) if isinstance(raw, str) else None
    cur = _parse_utc(now())
    if parsed is not None and cur is not None:
        return max(0, int(math.ceil((parsed - cur).total_seconds())))
    return None


def _format_runner_info(info: dict) -> str:
    parts = []
    if info.get("agent"):
        parts.append(str(info["agent"]))
    if info.get("pid"):
        parts.append(f"pid {info['pid']}")
    state = info.get("state")
    if state == "cooldown":
        prov = info.get("cooldown_provider") or info.get("agent") or "provider"
        rem = _cooldown_remaining_seconds(info)
        parts.append(f"cooldown {prov} ({rem}s left)" if rem is not None else f"cooldown {prov}")
        if info.get("gpu"):
            parts.append(f"gpu {info['gpu']}")
    elif state == "wait_gpu" or info.get("gpu_mode") == "pool:waiting":
        parts.append("waiting for gpu")
    elif info.get("gpu"):
        suffix = " [pool]" if info.get("gpu_mode") == "pool" else ""
        parts.append(f"gpu {info['gpu']}{suffix}")
    if info.get("cycle"):
        elapsed = _cycle_elapsed_seconds(info) if state != "cooldown" else None
        if elapsed is not None:
            parts.append(f"cycle {info['cycle']} ({_format_duration(elapsed)})")
        else:
            parts.append(f"cycle {info['cycle']}")
    return ", ".join(parts) or "active lock"


def running_info(thread: Thread) -> dict | None:
    """Return live runner metadata if a process currently holds this thread's lock."""
    return _pool._probe_lock(thread.store / "run.lock", {"pid": "?"})


def load_last_run(thread: Thread) -> dict | None:
    """Load the latest `.loom/last_run.json` run-termination summary, or None."""
    try:
        raw = _read_regular_text(thread.store / "last_run.json", missing_ok=True, reject_nul=True)
        data = json.loads(raw) if raw is not None else None
        return data if isinstance(data, dict) else None
    except (LoomError, json.JSONDecodeError):
        return None


def _save_last_run(thread: Thread, record: dict) -> None:
    try:
        atomic_write(thread.store / "last_run.json", json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def clear_last_run(thread: Thread) -> None:
    """Remove `.loom/last_run.json` so stale run failures never linger."""
    try:
        (thread.store / "last_run.json").unlink(missing_ok=True)
    except OSError:
        pass


def _safe_int(value, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def is_last_run_failed(
    last_run: dict | None,
    cycles: list[dict],
    finished: bool = False,
) -> bool:
    """Return True iff `last_run` represents an active (non-stale) failed run."""
    if finished or not isinstance(last_run, dict):
        return False
    if _safe_int(last_run.get("exit_code"), 0) == 0:
        return False
    recorded_n = last_run.get("last_cycle_n")
    if isinstance(recorded_n, bool) or not isinstance(recorded_n, int):
        recorded_n = last_run.get("cycles_total")
    if isinstance(recorded_n, int) and not isinstance(recorded_n, bool):
        return len(cycles) <= recorded_n
    if not cycles:
        return True
    return str(last_run.get("ts", "")) >= str(cycles[-1].get("ts", ""))


def is_thread_waiting(
    thread: Thread,
    cycles: list[dict] | None = None,
    state: dict | None = None,
) -> bool:
    """Return True iff the thread is actively blocked waiting on a researcher answer."""
    cyc = thread.cycles() if cycles is None else cycles
    if not cyc or cyc[-1].get("kind") != "waiting":
        return False
    sec = sections(thread.text(STATE)) if state is None else state
    return (
        next_step(thread) == cyc[-1].get("next")
        and not blank(sec.get("waiting on the researcher"))
    )


def _safe_scratch_dir(thread: Thread, config: dict | None = None) -> Path | None:
    """Return resolved scratch directory strictly inside `thread.root` with zero symlink traversal."""
    cfg = thread.config() if config is None else config
    scratch_raw = cfg["resources"]["scratch"]
    rel = _validate_rel_subpath(scratch_raw) if isinstance(scratch_raw, str) else None
    if rel is None or rel.parts[0].lower() in _RESERVED_SCRATCH_ROOTS:
        return None
    try:
        dest = _safe_thread_path(thread.root, rel.as_posix(), reject_symlinks=True)
        resolved = dest.resolve()
        store_resolved = thread.store.resolve()
        if resolved == store_resolved or resolved.is_relative_to(store_resolved):
            return None
        return resolved if resolved.is_dir() else None
    except (LoomError, OSError):
        return None


def clean_scratch(thread: Thread) -> int:
    """Safely empty this thread's scratch/ directory. Returns bytes freed."""
    scratch = _safe_scratch_dir(thread)
    if scratch is None:
        return 0
    freed = 0
    for child in list(scratch.iterdir()):
        try:
            if child.is_symlink():
                freed += child.lstat().st_size
                child.unlink()
            elif child.is_dir():
                freed += folder_size(child)
                shutil.rmtree(child)
            else:
                freed += child.lstat().st_size
                child.unlink()
        except OSError:
            pass
    return freed


# ---------------------------------------------------------------------------
# cycle-diff snapshots, finish verification gate, optional git checkpointing
# ---------------------------------------------------------------------------

MAX_TEXT_SNAPSHOT_BYTES = 2 * 1024 * 1024  # 2 MiB cap for line counting
MAX_CACHE_BYTES = 256 * 1024               # 256 KiB cap for difflib text cache
MAX_IGNORED_SCAN_ENTRIES = 10000           # entry cap when sizing ignored folders
MAX_NOTE_CHARS = 500                       # cap cycle notes to keep cycles.jsonl & briefs compact
SPACE_REDUCTIONS = {
    "smaller code",
    "smaller scratch/",
    "less ignored data",
    "less thread disk usage",
    "less disk used",
}
AUTO_COMMIT_EXCLUDED_NAMES = {".git", ".env", "__pycache__", ".pytest_cache", ".ds_store"}
CODE_EXTENSIONS = {
    ".py", ".ipynb", ".sh", ".bash", ".zsh", ".c", ".cc", ".cpp", ".h", ".hpp",
    ".cu", ".cuh", ".rs", ".go", ".js", ".jsx", ".ts", ".tsx", ".r", ".jl",
    ".m", ".sql", ".yaml", ".yml", ".json", ".toml",
}
CODE_FILENAMES = {"makefile", "dockerfile", "justfile", "rakefile", "procfile", "cmakelists.txt"}
PROSE_EXTENSIONS = {".txt", ".md", ".rst"}


def _read_head_bytes(path: Path, size: int = 64) -> bytes:
    fh, _st, kind = _pool._open_regular_read(path, nofollow=True)
    if kind is not None or fh is None:
        return b""
    with fh:
        return fh.read(size)


def is_code_file(thread_root: Path, rel_path: Path) -> bool:
    """Distinguish code/config/script files from plain prose notes (.txt/.md/.rst)."""
    if rel_path.name.lower() in CODE_FILENAMES:
        return True
    ext = rel_path.suffix.lower()
    full = thread_root / rel_path
    if ext in PROSE_EXTENSIONS:
        if _safe_is_file(full) and not _safe_is_symlink(full):
            try:
                if _agents._has_shebang_bytes(_read_head_bytes(full, 64)):
                    return True
            except OSError:
                pass
        return False
    if ext in CODE_EXTENSIONS:
        return True
    if _safe_is_symlink(full):
        try:
            link_target = Path(os.readlink(full))
            if link_target.name.lower() in CODE_FILENAMES or link_target.suffix.lower() in CODE_EXTENSIONS:
                return True
        except OSError:
            pass
    if _safe_is_file(full) and not _safe_is_symlink(full):
        try:
            head = _read_head_bytes(full, 64)
            if _agents._has_shebang_bytes(head) or os.access(full, os.X_OK):
                return True
        except OSError:
            pass
    return ext != ""


def _file_fingerprint(path: Path, cache_dir: Path | None = None) -> dict:
    if path.is_symlink():
        try:
            target = os.readlink(path)
        except OSError:
            target = ""
        sha = hashlib.sha256(f"symlink:{target}".encode("utf-8", errors="replace")).hexdigest()
        return {"sha256": sha, "bytes": 0, "lines": None}
    try:
        st = path.lstat()
    except OSError:
        return {"sha256": "unreadable", "bytes": 0, "lines": None}
    if not stat.S_ISREG(st.st_mode):
        tag = f"special:{stat.S_IFMT(st.st_mode)}"
        sha = hashlib.sha256(tag.encode("ascii")).hexdigest()
        return {"sha256": sha, "bytes": 0, "lines": None}
    size = st.st_size
    digest = hashlib.sha256()
    collect = size <= MAX_TEXT_SNAPSHOT_BYTES
    chunks: list[bytes] = []
    actual_size = 0
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(65536)
                if not chunk:
                    break
                digest.update(chunk)
                actual_size += len(chunk)
                if collect:
                    if actual_size <= MAX_TEXT_SNAPSHOT_BYTES:
                        chunks.append(chunk)
                    else:
                        collect = False
                        chunks.clear()
    except OSError:
        return {"sha256": "unreadable", "bytes": size, "lines": None}
    sha = digest.hexdigest()
    lines: int | None = None
    if collect:
        raw = b"".join(chunks)
        if b"\x00" not in raw:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = None
            if text is not None:
                lines = len(text.splitlines())
                if cache_dir is not None and len(raw) <= MAX_CACHE_BYTES:
                    cache_path = cache_dir / f"{sha}.txt"
                    if not cache_path.is_file():
                        atomic_write(cache_path, text)
    return {"sha256": sha, "bytes": actual_size, "lines": lines}


def _ignored_folder_stats(
    thread: Thread, config: dict, max_entries: int | None = None,
) -> tuple[dict[str, int | None], int, bool]:
    """Measure each configured `ignore` folder independently (excluding scratch), bounded per folder."""
    limit = MAX_IGNORED_SCAN_ENTRIES if max_entries is None else max_entries
    root_resolved = thread.root.resolve()
    scratch_norm = Path(config["resources"]["scratch"].strip()).as_posix()
    raw_paths: list[Path] = []
    for item in config.get("ignore") or []:
        rel = _validate_rel_subpath(item)
        if rel is not None and rel.as_posix() not in (".", STORE, scratch_norm):
            raw_paths.append(rel)
    raw_paths.sort(key=lambda p: (len(p.parts), p.as_posix()))

    selected: list[Path] = []
    for rel in raw_paths:
        if any(rel == prev or rel.is_relative_to(prev) for prev in selected):
            continue
        selected.append(rel)

    folders: dict[str, int | None] = {}
    for rel in selected:
        try:
            cand = _safe_thread_path(thread.root, rel.as_posix(), reject_symlinks=True)
            resolved = cand.resolve()
        except (LoomError, OSError):
            continue
        if resolved == root_resolved or not resolved.is_relative_to(root_resolved) or not cand.is_dir():
            continue
        folder_total = 0
        seen_inodes: set[tuple[int, int]] = set()
        entries_seen = 0
        capped = False
        stack: list[Path] = [cand]
        while stack and not capped:
            cur_dir = stack.pop()
            try:
                with os.scandir(cur_dir) as it:
                    for entry in it:
                        entries_seen += 1
                        if entries_seen > limit:
                            capped = True
                            break
                        try:
                            if entry.is_symlink():
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                stack.append(Path(entry.path))
                                continue
                            st = entry.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        if st.st_nlink > 1:
                            key = (st.st_dev, st.st_ino)
                            if key in seen_inodes:
                                continue
                            seen_inodes.add(key)
                        folder_total += st.st_size
            except OSError:
                continue
        folders[rel.as_posix()] = None if capped else folder_total

    total = sum(v for v in folders.values() if v is not None)
    any_capped = any(v is None for v in folders.values())
    return folders, total, any_capped


def _ignored_folder_bytes(
    thread: Thread, config: dict, max_entries: int | None = None,
) -> tuple[int, bool]:
    """Measure bytes inside configured `ignore` folders (excluding scratch), bounded per folder."""
    _, total, any_capped = _ignored_folder_stats(thread, config, max_entries=max_entries)
    return total, any_capped


def _ignored_grew(base: dict, cur: dict) -> bool:
    bf, cf = base.get("ignored_folders"), cur.get("ignored_folders")
    if isinstance(bf, dict) and isinstance(cf, dict):
        return any(
            cur_sz is not None and (
                (bf[rel] is not None and cur_sz > bf[rel]) if rel in bf else cur_sz > 0
            )
            for rel, cur_sz in cf.items()
        )
    return (
        "ignored_bytes" in base and "ignored_bytes" in cur
        and not cur.get("ignored_capped") and not base.get("ignored_capped")
        and cur["ignored_bytes"] > base["ignored_bytes"]
    )


def _ignored_shrank(prev: dict, cur: dict) -> bool:
    pf, cf = prev.get("ignored_folders"), cur.get("ignored_folders")
    if isinstance(pf, dict) and isinstance(cf, dict):
        pairs = [(pf.get(r, 0), cf.get(r, 0)) for r in set(pf) | set(cf)]
        valid = [(int(p), int(c)) for p, c in pairs if p is not None and c is not None]
        return sum(c for _, c in valid) < sum(p for p, _ in valid)
    return (
        "ignored_bytes" in prev and "ignored_bytes" in cur
        and not cur.get("ignored_capped") and not prev.get("ignored_capped")
        and cur["ignored_bytes"] < prev["ignored_bytes"]
    )


def take_snapshot(thread: Thread, report: dict | None = None, *, cache_text: bool = False) -> dict:
    """Capture lightweight file-fingerprint & resource metrics for cycle-diff enforcement."""
    config = thread.config()
    cache_dir = (thread.store / "snapshot_cache") if cache_text else None
    files_map: dict[str, dict] = {}
    code_bytes = 0
    total_bytes = 0
    max_depth = 0
    budget_files, child_threads = thread._walk_tree()
    for rel in budget_files:
        key = rel.as_posix()
        fp = _file_fingerprint(thread.root / rel, cache_dir=cache_dir)
        fp["is_code"] = is_code_file(thread.root, rel)
        files_map[key] = fp
        total_bytes += fp["bytes"]
        if fp["is_code"]:
            code_bytes += fp["bytes"]
        depth = len(rel.parts) - 1
        if depth > max_depth:
            max_depth = depth
    state_lines = len(thread.text(STATE).splitlines())
    scratch_dir = _safe_scratch_dir(thread, config)
    scratch_bytes = folder_size(scratch_dir) if scratch_dir is not None else 0
    ignored_folders, ignored_bytes, ignored_capped = _ignored_folder_stats(thread, config)
    if report is not None and "disk_free" in report:
        used, free = report["disk"], report["disk_free"]
    elif report is not None:
        used, free = report["disk"], disk(thread.root)[1]
    else:
        used, free = disk(thread.root)
    thread_bytes = None
    if report is not None and report.get("thread_bytes") is not None:
        thread_bytes = report["thread_bytes"]
    elif float(config["resources"]["thread_gb"]) > 0 or used >= config["resources"]["disk_clean_at"]:
        thread_bytes = folder_size(thread.root)
    return {
        "version": 1, "ts": now(), "files": files_map, "child_threads": child_threads,
        "file_count": len(files_map), "depth": max_depth, "code_bytes": code_bytes,
        "total_bytes": total_bytes, "state_lines": state_lines, "scratch_bytes": scratch_bytes,
        "ignored_folders": ignored_folders, "ignored_bytes": ignored_bytes,
        "ignored_capped": ignored_capped, "thread_bytes": thread_bytes,
        "disk": used, "disk_free": free,
    }


def _load_snap_file(path: Path) -> dict | None:
    raw = _read_regular_text(path, missing_ok=True, corrupt_msg=True, reject_nul=True)
    if raw is None:
        return None
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
            raise ValueError("missing files map")
        return data
    except (json.JSONDecodeError, ValueError) as exc:
        raise LoomError(f"{path} is corrupted: {exc}")


def load_snapshot(thread: Thread) -> dict | None:
    return _load_snap_file(thread.store / "snapshot.json")


def _safe_cache_dir(thread: Thread) -> Path | None:
    if thread.store.is_symlink():
        return None
    cache_dir = thread.store / "snapshot_cache"
    if cache_dir.is_symlink():
        return None
    try:
        resolved = cache_dir.resolve()
        if not resolved.is_relative_to(thread.root.resolve()):
            return None
        return resolved if resolved.is_dir() else None
    except OSError:
        return None


def _prune_snapshot_cache(thread: Thread, snap: dict) -> None:
    cache_dir = _safe_cache_dir(thread)
    if cache_dir is None:
        return
    try:
        base = load_cleanup_baseline(thread)
    except LoomError:
        base = None
    active_shas = {
        meta["sha256"]
        for source in (snap, base) if source is not None
        for meta in source.get("files", {}).values()
        if isinstance(meta, dict) and isinstance(meta.get("sha256"), str)
        and _SHA256_RE.fullmatch(meta["sha256"])
    }
    for cached in cache_dir.glob("*.txt"):
        if cached.stem not in active_shas and (cached.is_symlink() or not cached.is_dir()):
            cached.unlink(missing_ok=True)


def _read_small_verified_text(thread: Thread, rel_str: str, expected_sha: str | None) -> str | None:
    if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
        return None
    try:
        full = _safe_thread_path(thread.root, rel_str, reject_symlinks=True)
    except LoomError:
        return None
    if full.is_symlink() or not _safe_is_file(full):
        return None
    try:
        if full.lstat().st_size > MAX_CACHE_BYTES:
            return None
        raw = full.read_bytes()
    except OSError:
        return None
    if len(raw) > MAX_CACHE_BYTES or b"\x00" in raw or hashlib.sha256(raw).hexdigest() != expected_sha:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _cache_snapshot_texts(thread: Thread, snap: dict) -> None:
    if thread.store.is_symlink() or (thread.store / "snapshot_cache").is_symlink():
        return
    cache_dir = thread.store / "snapshot_cache"
    for rel_str, meta in snap.get("files", {}).items():
        if not isinstance(meta, dict):
            continue
        sha = meta.get("sha256")
        size = meta.get("bytes")
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha) or meta.get("lines") is None:
            continue
        if not isinstance(size, int) or size > MAX_CACHE_BYTES:
            continue
        cache_path = cache_dir / f"{sha}.txt"
        if cache_path.is_file():
            continue
        text = _read_small_verified_text(thread, rel_str, sha)
        if text is not None:
            atomic_write(cache_path, text)


def save_snapshot(thread: Thread, snap: dict) -> None:
    _cache_snapshot_texts(thread, snap)
    atomic_write(thread.store / "snapshot.json", json.dumps(snap, ensure_ascii=False) + "\n")
    _prune_snapshot_cache(thread, snap)


def load_cleanup_baseline(thread: Thread) -> dict | None:
    return _load_snap_file(thread.store / "cleanup_baseline.json")


def ensure_cleanup_baseline(thread: Thread, snap: dict) -> None:
    path = thread.store / "cleanup_baseline.json"
    if not path.is_file():
        atomic_write(path, json.dumps(snap, ensure_ascii=False) + "\n")


def clear_cleanup_baseline(thread: Thread) -> None:
    (thread.store / "cleanup_baseline.json").unlink(missing_ok=True)


def diff_snapshots(prev: dict, cur: dict, thread: Thread | None = None) -> dict:
    pf = prev.get("files", {})
    cf = cur.get("files", {})
    added_paths = sorted(p for p in cf if p not in pf)
    removed_paths = sorted(p for p in pf if p not in cf)
    modified_paths = sorted(
        p for p in cf if p in pf and cf[p].get("sha256") != pf[p].get("sha256")
    )

    def _entry_is_code(path_str: str, meta: dict) -> bool:
        if "is_code" in meta:
            return bool(meta["is_code"])
        if thread is not None:
            return is_code_file(thread.root, Path(path_str))
        return Path(path_str).suffix.lower() not in PROSE_EXTENSIONS

    prev_children = set(prev.get("child_threads") or [])
    cur_children = set(cur.get("child_threads") or [])
    added_children = sorted(cur_children - prev_children)
    removed_children = sorted(prev_children - cur_children)
    child_charter_paths = [f"{d}/{CHARTER}" for d in (*added_children, *removed_children)]

    code_changed_paths = sorted({
        *(p for p in added_paths if _entry_is_code(p, cf[p])),
        *(p for p in modified_paths if _entry_is_code(p, cf[p]) or _entry_is_code(p, pf[p])),
        *(p for p in removed_paths if _entry_is_code(p, pf[p])),
        *child_charter_paths,
    })

    cache_dir = _safe_cache_dir(thread) if thread is not None else None

    def _cached_lines(sha: str | None) -> list[str] | None:
        if cache_dir is None or not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            return None
        cp = cache_dir / f"{sha}.txt"
        if not cp.is_symlink() and _safe_is_file(cp):
            try:
                return cp.read_text(encoding="utf-8").splitlines()
            except (UnicodeDecodeError, OSError):
                return None
        return None

    def _live_lines(rel_path: str, expected_sha: str | None) -> list[str] | None:
        if thread is None:
            return None
        text = _read_small_verified_text(thread, rel_path, expected_sha)
        return text.splitlines() if text is not None else None

    lines_added = 0
    lines_deleted = 0
    for p in added_paths:
        cl = cf[p].get("lines")
        if isinstance(cl, int):
            lines_added += cl
    for p in removed_paths:
        pl = pf[p].get("lines")
        if isinstance(pl, int):
            lines_deleted += pl
    for p in modified_paths:
        old_lines = _cached_lines(pf[p].get("sha256"))
        new_lines = _cached_lines(cf[p].get("sha256"))
        if new_lines is None:
            new_lines = _live_lines(p, cf[p].get("sha256"))
        if old_lines is not None and new_lines is not None:
            sm = difflib.SequenceMatcher(None, old_lines, new_lines)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag in ("replace", "delete"):
                    lines_deleted += i2 - i1
                if tag in ("replace", "insert"):
                    lines_added += j2 - j1
        else:
            cl, pl = cf[p].get("lines"), pf[p].get("lines")
            if isinstance(cl, int) and isinstance(pl, int):
                delta = cl - pl
                if delta >= 0:
                    lines_added += delta
                else:
                    lines_deleted += -delta

    loc_delta = lines_added - lines_deleted
    bytes_before = int(prev.get("total_bytes", sum(v.get("bytes", 0) for v in pf.values())))
    bytes_after = int(cur.get("total_bytes", sum(v.get("bytes", 0) for v in cf.values())))
    bytes_delta = bytes_after - bytes_before
    state_delta = int(cur.get("state_lines", 0)) - int(prev.get("state_lines", 0))

    reduced: list[str] = []
    if cur.get("file_count", 0) < prev.get("file_count", 0):
        reduced.append("fewer files")
    if cur.get("depth", 0) < prev.get("depth", 0):
        reduced.append("shallower folders")
    if cur.get("state_lines", 0) < prev.get("state_lines", 0):
        reduced.append("shorter STATE.md")
    if cur.get("code_bytes", 0) < prev.get("code_bytes", 0) or bytes_after < bytes_before:
        reduced.append("smaller code")
    if cur.get("scratch_bytes", 0) < prev.get("scratch_bytes", 0):
        reduced.append("smaller scratch/")
    if _ignored_shrank(prev, cur):
        reduced.append("less ignored data")
    if cur.get("thread_bytes") is not None and prev.get("thread_bytes") is not None \
            and cur["thread_bytes"] < prev["thread_bytes"]:
        reduced.append("less thread disk usage")
    if cur.get("disk", 0) < prev.get("disk", 0) or (
        cur.get("disk_free") is not None
        and prev.get("disk_free") is not None
        and (cur["disk_free"] - prev["disk_free"]) >= 2 ** 20
    ):
        reduced.append("less disk used")
    return {
        "added": len(added_paths), "removed": len(removed_paths), "modified": len(modified_paths),
        "code_changed": len(code_changed_paths), "loc_delta": loc_delta,
        "lines_added": lines_added, "lines_deleted": lines_deleted,
        "bytes_delta": bytes_delta, "state_delta": state_delta,
        "added_paths": added_paths, "removed_paths": removed_paths,
        "modified_paths": modified_paths, "code_changed_paths": code_changed_paths,
        "added_child_threads": added_children, "removed_child_threads": removed_children,
        "reduced": reduced,
    }


def format_diff(diff: dict | None) -> str:
    if not isinstance(diff, dict):
        return ""
    a = _safe_int(diff.get("added"), 0)
    r = _safe_int(diff.get("removed"), 0)
    m = _safe_int(diff.get("modified"), 0)
    loc = _safe_int(diff.get("loc_delta"), 0)
    if a == 0 and r == 0 and m == 0 and loc == 0:
        return ""
    sign = "+" if loc >= 0 else ""
    return f"+{a}/-{r}/~{m} files, {sign}{loc} LOC"


_CYCLE_ENV_KEYS = (
    "LOOM_CYCLE_STARTED", "LOOM_CYCLE_GPU", "LOOM_CYCLE_MODE",
    "LOOM_CYCLE_TOKENS_IN", "LOOM_CYCLE_TOKENS_OUT",
)
_DIFF_SUMMARY_KEYS = (
    "added", "removed", "modified", "code_changed", "loc_delta",
    "lines_added", "lines_deleted", "bytes_delta", "state_delta",
)


def run_verify_cmd(thread: Thread, config: dict) -> tuple[bool, str]:
    raw = config["cycle"].get("verify_cmd")
    if not raw or (isinstance(raw, str) and not raw.strip()):
        return True, ""
    cmd = [_agents._posix_shell(), "-c", raw] if isinstance(raw, str) else [str(p) for p in raw]
    timeout = float(config["cycle"].get("verify_timeout_seconds", 300))
    env = dict(os.environ)
    env["LOOM_THREAD"] = thread.root.name
    env["LOOM_ROOT"] = str(thread.root)
    env["LOOM_SCRATCH"] = str(thread.root / config["resources"]["scratch"])
    env["LOOM_IN_VERIFY"] = "1"
    for key in _CYCLE_ENV_KEYS:
        env.pop(key, None)
    try:
        rc, output, timed_out = _agents._run_subprocess(
            cmd, thread.root, env,
            timeout=timeout if timeout > 0 else None,
            capture=True, devnull_stdin=True, reap_group=True,
        )
    except OSError as exc:
        return False, f"verify_cmd could not run: {exc}"
    if timed_out:
        return False, f"verify_cmd timed out after {int(timeout)}s"
    if rc != 0:
        tail = " | ".join(line.strip() for line in output.splitlines()[-4:] if line.strip())
        detail = f": {clip(tail, 200)}" if tail else ""
        return False, f"verify_cmd failed (exit {rc}){detail}"
    return True, ""


def _path_is_excluded_for_commit(rel_path: str, thread: Thread, config: dict) -> bool:
    parts = Path(rel_path).parts
    if not parts:
        return True
    skipped = _normalized_ignores(config) | {STORE}
    cur = Path(".")
    for idx, part in enumerate(parts):
        part_low = part.lower()
        if part_low in AUTO_COMMIT_EXCLUDED_NAMES or part_low.startswith(".env."):
            return True
        cur = cur / part
        if cur.as_posix() in skipped or part == STORE:
            return True
        if idx < len(parts) - 1 and _safe_is_file(thread.root / cur / CHARTER):
            return True
    return False


_GIT_OP_MARKERS = (
    "MERGE_HEAD",
    "REBASE_HEAD",
    "rebase-merge",
    "rebase-apply",
    "CHERRY_PICK_HEAD",
    "BISECT_LOG",
)


def _run_git(
    git_bin: str,
    cwd: Path,
    git_args: list[str],
    *,
    text: bool = True,
    input_data: bytes | str | None = None,
) -> subprocess.CompletedProcess:
    kwargs: dict = {
        "cwd": str(cwd),
        "capture_output": True,
        "text": text,
        "timeout": 30,
        "env": {**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    }
    if input_data is not None:
        kwargs["input"] = input_data
    else:
        kwargs["stdin"] = subprocess.DEVNULL
    return subprocess.run([git_bin, "-C", str(cwd), *git_args], **kwargs)


def _resolve_git_repo(git_bin: str, thread: Thread) -> tuple[tuple[Path, Path, Path, Path] | None, str | None]:
    probe = _run_git(git_bin, thread.root, ["rev-parse", "--show-toplevel", "--git-dir", "--git-common-dir"])
    if probe.returncode != 0:
        return None, "thread is not inside a git repository"
    lines = probe.stdout.splitlines()
    if len(lines) < 3:
        return None, "could not resolve git repository directories"
    toplevel = Path(lines[0]).resolve()
    raw_git_dir, raw_common = Path(lines[1]), Path(lines[2])
    git_dir = raw_git_dir if raw_git_dir.is_absolute() else (thread.root / raw_git_dir).resolve()
    common_dir = raw_common if raw_common.is_absolute() else (thread.root / raw_common).resolve()
    for marker in _GIT_OP_MARKERS:
        if (git_dir / marker).exists():
            return None, f"git operation in progress ({marker})"
    try:
        thread_prefix = thread.root.resolve().relative_to(toplevel)
    except ValueError:
        return None, "thread path is outside git worktree"
    return (toplevel, git_dir, common_dir, thread_prefix), None


def _git_check_clean_index(git_bin: str, toplevel: Path) -> tuple[bool, bool]:
    """Return (has_head, is_clean) for the repository index."""
    has_head = _run_git(git_bin, toplevel, ["rev-parse", "--verify", "HEAD"]).returncode == 0
    probe = (
        _run_git(git_bin, toplevel, ["diff", "--cached", "--name-only"])
        if has_head else _run_git(git_bin, toplevel, ["ls-files", "--stage"])
    )
    return has_head, (probe.returncode == 0 and not probe.stdout.strip())


def _git_status_entries(
    git_bin: str, root: Path, *, ignore_case: bool | None = None,
) -> list[tuple[str, str, str]] | None:
    cmd = ["status", "--porcelain=v1", "-z", "--untracked-files=all", "--", "."]
    if ignore_case is False:
        cmd = ["-c", "core.ignorecase=false", *cmd]
    status = _run_git(git_bin, root, cmd, text=False)
    if status.returncode != 0:
        return None
    entries: list[tuple[str, str, str]] = []
    tokens = status.stdout.split(b"\x00")
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        idx += 1
        if not tok:
            continue
        entry = tok.decode("utf-8", errors="surrogateescape")
        if len(entry) < 4:
            continue
        x, y, repo_rel = entry[0], entry[1], entry[3:]
        if x in ("R", "C") or y in ("R", "C"):
            idx += 1
        entries.append((x, y, repo_rel))
    return entries


def _git_stage_and_commit(
    git_bin: str,
    toplevel: Path,
    thread_prefix: Path,
    stage_repo_paths: list[str],
    has_head: bool,
    commit_msg_args: list[str],
    *,
    prefix: str,
    remove_repo_paths: list[str] | None = None,
) -> tuple[str | None, str | None]:
    """Stage literal paths, verify thread containment, and commit without hooks/GPG."""
    rm_paths = list(dict.fromkeys(remove_repo_paths or []))
    add_paths = list(dict.fromkeys(stage_repo_paths))
    all_touched = list(dict.fromkeys([*rm_paths, *add_paths]))
    if not all_touched:
        return None, None
    staged = False

    def _lit(paths: list[str]) -> list[str]:
        return [f":(literal){p}" for p in paths]

    def _unstage(paths: list[str]) -> None:
        if not paths:
            return
        lit_paths = _lit(paths)
        if has_head:
            res = _run_git(git_bin, toplevel, ["reset", "-q", "--", *lit_paths])
            if res.returncode != 0:
                _run_git(git_bin, toplevel, ["reset", "-q"])
        else:
            res = _run_git(git_bin, toplevel, ["rm", "--cached", "-r", "--ignore-unmatch", "-q", "--", *lit_paths])
            if res.returncode != 0:
                _run_git(git_bin, toplevel, ["read-tree", "--empty"])

    try:
        if rm_paths:
            rm_res = _run_git(
                git_bin, toplevel, ["rm", "--cached", "--ignore-unmatch", "-q", "--", *_lit(rm_paths)],
            )
            if rm_res.returncode != 0:
                _unstage(all_touched)
                err = clip((rm_res.stderr or rm_res.stdout).strip(), 120)
                return None, f"{prefix} skipped: git rm failed ({err})"
            staged = True
        if add_paths:
            add_res = _run_git(git_bin, toplevel, ["add", "--", *_lit(add_paths)])
            if add_res.returncode != 0:
                _unstage(all_touched)
                err = clip((add_res.stderr or add_res.stdout).strip(), 120)
                return None, f"{prefix} skipped: git add failed ({err})"
            staged = True

        staged_check = _run_git(git_bin, toplevel, ["diff", "--cached", "--name-only", "-z"], text=False)
        if staged_check.returncode != 0 and not has_head:
            staged_check = _run_git(git_bin, toplevel, ["ls-files", "--cached", "-z"], text=False)
        if staged_check.returncode != 0:
            _unstage(all_touched)
            return None, f"{prefix} aborted: could not verify staged paths"
        staged_paths = [
            tok.decode("utf-8", errors="surrogateescape")
            for tok in staged_check.stdout.split(b"\x00")
            if tok
        ]
        if not staged_paths:
            return None, None
        if thread_prefix != Path("."):
            for sp in staged_paths:
                sp_path = Path(sp)
                outside = ".." in sp_path.parts or not sp_path.is_relative_to(thread_prefix)
                if outside:
                    _unstage(list(dict.fromkeys([*all_touched, *staged_paths])))
                    return None, f"{prefix} aborted: staged path outside thread ({sp})"

        commit_cmd = ["-c", "commit.gpgsign=false"]
        if _run_git(git_bin, toplevel, ["config", "user.name"]).returncode != 0:
            commit_cmd.extend(["-c", "user.name=Loom"])
        if _run_git(git_bin, toplevel, ["config", "user.email"]).returncode != 0:
            commit_cmd.extend(["-c", "user.email=loom@local"])
        commit_cmd.extend(["commit", "--no-verify", *commit_msg_args])
        commit_res = _run_git(git_bin, toplevel, commit_cmd)
        if commit_res.returncode != 0:
            _unstage(list(dict.fromkeys([*all_touched, *staged_paths])))
            err = clip((commit_res.stderr or commit_res.stdout).strip(), 140)
            return None, f"{prefix} failed: {err}"

        sha_res = _run_git(git_bin, toplevel, ["rev-parse", "--short", "HEAD"])
        return (sha_res.stdout.strip() if sha_res.returncode == 0 else None), None
    except (OSError, subprocess.SubprocessError) as exc:
        if staged and all_touched:
            try:
                _unstage(all_touched)
            except (OSError, subprocess.SubprocessError):
                pass
        return None, f"{prefix} failed: {clip(str(exc), 140)}"


def auto_commit_cycle(
    thread: Thread, config: dict, number: int, kind: str, note: str,
) -> tuple[str | None, str | None]:
    """Safely commit cycle changes scoped to this thread without clobbering user git state."""
    git = shutil.which("git")
    if not git:
        return None, "auto_commit skipped: git not found"
    try:
        ctx, ctx_err = _resolve_git_repo(git, thread)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"auto_commit skipped: {exc}"
    if ctx is None:
        return None, f"auto_commit skipped: {ctx_err}"
    toplevel, _git_dir, common_dir, thread_prefix = ctx

    with _pool._exclusive_lock(common_dir / "loom-commit.lock"):
        try:
            has_head, clean = _git_check_clean_index(git, toplevel)
            if not clean:
                return None, "auto_commit skipped: git index has pre-existing staged changes"
            entries = _git_status_entries(git, thread.root)
            if entries is None:
                return None, "auto_commit skipped: git status failed"

            stage_repo_paths: list[str] = []
            remove_repo_paths: list[str] = []
            for x, y, repo_rel in entries:
                if x not in (" ", "?"):
                    return None, "auto_commit skipped: git index has pre-existing staged changes"
                if repo_rel.endswith("/") or (toplevel / repo_rel / ".git").exists():
                    continue
                rel_to_thread = _rel_under_prefix(repo_rel, thread_prefix)
                if rel_to_thread is None:
                    continue
                if not _path_is_excluded_for_commit(rel_to_thread, thread, config):
                    (remove_repo_paths if y == "D" else stage_repo_paths).append(repo_rel)

            if not stage_repo_paths and not remove_repo_paths:
                if has_head:
                    head_res = _run_git(git, toplevel, ["rev-parse", "--short", "HEAD"])
                    return (head_res.stdout.strip() if head_res.returncode == 0 else None), None
                return None, None
            return _git_stage_and_commit(
                git, toplevel, thread_prefix, stage_repo_paths, has_head,
                ["-m", f"loom: cycle {number} ({kind})", "-m", note],
                prefix="auto_commit",
                remove_repo_paths=remove_repo_paths,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return None, f"auto_commit failed: {clip(str(exc), 140)}"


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
    state_path = thread.root / STATE
    try:
        state_st = os.lstat(state_path)
    except OSError:
        state_st = None
    state_is_symlink = state_st is not None and stat.S_ISLNK(state_st.st_mode)
    state_nonreg = state_st is not None and not state_is_symlink and not stat.S_ISREG(state_st.st_mode)
    state = "" if (state_is_symlink or state_nonreg) else thread.text(STATE)
    lines = len(state.splitlines())
    next_problem = None
    if state_is_symlink:
        blocking.append(f"{STATE} must be a regular file, not a symlink.")
    elif state_nonreg:
        blocking.append(f"{STATE} must be a regular file.")
    elif not state.strip():
        blocking.append(f"{STATE} is missing. Write it: Big picture, Next, Waiting on the researcher.")
    else:
        state_sections = sections(state)
        if blank(state_sections.get("big picture")):
            blocking.append(
                f'{STATE} has nothing under "## Big picture". Summarize where the thread stands.'
            )
        if blank(state_sections.get("next")):
            next_problem = f'{STATE} has nothing under "## Next". Write the one next step.'
            if not is_finished:
                blocking.append(next_problem)
    if lines > budget["state_lines"]:
        budget_problems.append(f"{STATE} is {lines} lines; the limit is {budget['state_lines']}. "
                               "Rewrite it shorter: keep what the next cycle needs, drop the history.")
    used, free = disk(thread.root)
    cleaned_at = max((_safe_int(c.get("disk"), 0) for c in cycles if c.get("kind") == "cleanup"),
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
        "sealed": sealed, "finished": is_finished, "has_state": bool(state.strip()),
        "blocking": blocking, "next_problem": next_problem,
        "budget_problems": budget_problems, "disk_problems": disk_problems,
        "thread_quota_problem": thread_quota_problem, "untidy": untidy, "facts": facts,
        "files": len(files), "max_files": budget["files"], "depth": depth, "max_depth": budget["depth"],
        "state_lines": lines, "max_state_lines": budget["state_lines"],
        "disk": used, "disk_free": free, "clean_at": config["resources"]["disk_clean_at"],
        "stop_at": config["resources"]["disk_stop_at"], "thread_bytes": thread_bytes, "thread_gb": thread_gb,
    }


def next_step(thread: Thread) -> str:
    """A fingerprint of the "Next" section, to tell whether a cycle moved it."""
    body = flat(sections(thread.text(STATE)).get("next", ""))
    return hashlib.sha256(body.encode()).hexdigest()[:12]


def step_back_due(thread: Thread) -> str | None:
    rule = thread.config()["cycle"]
    since = streak = 0
    work_nexts: list[str] = []
    for cycle in thread.cycles():
        kind = cycle.get("kind")
        if kind in ("stepback", "rollback"):
            since = streak = 0
            work_nexts = []
        elif kind in WORK:
            since += 1
            streak = streak + 1 if kind == "detail" else 0
            nxt = cycle.get("next")
            if nxt:
                work_nexts.append(nxt)
    if streak >= rule["detail_streak"]:
        return f"{streak} detail cycles in a row"
    if since >= rule["step_back_every"] - 1:
        return f"{since} cycles of work since the last step back"
    if len(work_nexts) >= 2 and work_nexts[-1] in work_nexts[:-1]:
        return "oscillating 'Next' plan (repeated step since last step back)"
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


def is_thread_finished(thread: Thread, report: dict, cycles: list[dict]) -> bool:
    """Return True iff the thread closed as finished with no new `## Next` step."""
    return bool(
        report["finished"]
        and cycles
        and (report["next_problem"] or next_step(thread) == cycles[-1].get("next"))
    )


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
    is_work = False
    if problems:
        heading = (
            "## This cycle: clean up (disk stop)"
            if report["disk"] >= report["stop_at"] else "## This cycle: clean up"
        )
        out += [heading, "",
                CLEANUP_TEXT.format(
                    loom=me(), problems="\n".join(f"- {p}" for p in problems), scratch=scratch,
                )]
    elif is_thread_finished(thread, report, cycles):
        out += ["## This cycle: finished", "", FINISHED_TEXT]
    elif is_thread_waiting(thread, cycles):
        out += ["## This cycle: waiting on the researcher", "", WAITING_TEXT]
    elif due:
        out += ["## This cycle: step back", "", f"A step back is due: {due}.", "",
                STEPBACK_TEXT.format(loom=me())]
    else:
        is_work = True
        out += ["## This cycle: one step of work", "", WORK_TEXT.format(loom=me(), scratch=scratch)]
    out += ["", "## Charter (fixed; you do not edit it)", ""]
    charter_secs = sections(thread.text(CHARTER))
    for name in CHARTER_SECTIONS:
        out += [f"**{name.capitalize()}.** {flat(charter_secs.get(name, ''))}", ""]
    out += ["## State", "", _render_state_for_brief(thread.text(STATE)),
            "", "## Where things stand", "",
            f"- {report['facts']}"]
    if gpu_spec:
        out.append(f"- Assigned GPU: {gpu_spec}")
    verify_cmd = config["cycle"].get("verify_cmd")
    if verify_cmd:
        vc = verify_cmd if isinstance(verify_cmd, str) else " ".join(verify_cmd)
        out.append(f"- Finish gate: `{vc}`")
    out += [f"- {line}" for line in gpu_lines(filter_gpus(gpus(), gpu_spec), encourage_start=is_work)]
    for cycle in cycles[-5:]:
        via = f" [{cycle['agent']}]" if cycle.get("agent") else ""
        diff_str = format_diff(cycle.get("diff"))
        delta = f" ({diff_str})" if diff_str else ""
        cyc_n = "?" if cycle.get("n") is None else cycle.get("n")
        out.append(
            f"- cycle {cyc_n}, {cycle.get('kind') or '?'}{via}{delta}: {cycle.get('note') or ''}"
        )
    return "\n".join(out) + "\n"


def build_run_prompt(thread: Thread, *, nudge: bool = False, gpu_override: str | None = None) -> str:
    loom_cmd = me()
    prefix = NUDGE_PREFIX if nudge else ""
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
    verify_info: dict | None = None
    exit_code = 1 if problems else 0

    if getattr(args, "verify", False):
        config = thread.config() if report["sealed"] == "sealed" else None
        raw_verify = config["cycle"].get("verify_cmd") if config is not None else None
        if report["sealed"] != "sealed":
            verify_info = {"ran": False, "ok": False, "detail": f"{CHARTER} and {CONFIG} must be sealed before running cycle.verify_cmd."}
        elif not raw_verify or (isinstance(raw_verify, str) and not raw_verify.strip()):
            verify_info = {"ran": False, "ok": None, "detail": f"No verify_cmd configured in {CONFIG}."}
        elif os.environ.get("LOOM_IN_VERIFY") == "1":
            verify_info = {"ran": False, "ok": False, "detail": "already running inside cycle.verify_cmd."}
        else:
            ok_v, err_v = run_verify_cmd(thread, config)
            verify_info = {"ran": True, "ok": ok_v, "detail": "Verify passed." if ok_v else err_v}
        if verify_info["ok"] is False:
            exit_code = 1

    if getattr(args, "json", False):
        mode = "stop" if report["sealed"] != "sealed" else "cleanup" if problems else "stepback" if due else "work"
        payload = {
            "thread": thread.root.name, "ok": exit_code == 0, "mode": mode,
            "disk_pct": report["disk"], "step_back_due": due,
            **{k: report[k] for k in (
                "sealed", "facts", "files", "max_files", "depth", "max_depth",
                "state_lines", "max_state_lines", "clean_at", "stop_at",
                "thread_bytes", "thread_gb", "blocking", "untidy", "finished",
            )},
        }
        if verify_info is not None:
            payload["verify"] = verify_info
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return exit_code

    print(report["facts"])
    for problem in problems:
        print(f"- {problem}")
    if due and not problems and not report["finished"]:
        print(f"The next cycle is a step back: {due}.")
    if not problems:
        print("Within budget.")
    if verify_info is not None:
        if not verify_info["ran"]:
            print(verify_info["detail"] if verify_info["ok"] is None else f"Verify refused: {verify_info['detail']}")
        else:
            print("Verify passed." if verify_info["ok"] else f"Verify failed: {verify_info['detail']}")
    return exit_code


def cmd_seal(args) -> int:
    thread = Thread(args.home)
    for name in (CHARTER, CONFIG, STATE):
        p = thread.root / name
        if _safe_is_symlink(p):
            raise LoomError(f"{name} must be a regular file, not a symlink")
        if p.exists() and not _safe_is_file(p):
            raise LoomError(f"{name} must be a regular file")
    charter = sections(thread.text(CHARTER))
    empty = [name for name in CHARTER_SECTIONS if blank(charter.get(name))]
    if empty:
        print(f"Not sealed. {CHARTER} still needs: " + ", ".join(n.capitalize() for n in empty) + ".")
        return 1
    thread.config()  # a broken loom.toml should fail here, not in the middle of a run
    atomic_write(thread.store / "seal.json",
                 json.dumps({"ts": now(), "sha": thread.fingerprint(), "snapshot": True}) + "\n")
    clear_cleanup_baseline(thread)
    clear_last_run(thread)
    save_snapshot(thread, take_snapshot(thread, cache_text=True))
    print(f"Sealed. Agents can read {CHARTER} and {CONFIG}; a change to either now shows up "
          "in `loom check`.")
    return 0


def _non_flatten_additions(base_snap: dict, cur_snap: dict, cdiff: dict) -> list[str]:
    """Return added paths that are NOT 1-to-1 folder-flattening moves from deeper removed paths."""
    added = list(cdiff.get("added_paths", []))
    if not added:
        return []
    if cur_snap.get("depth", 0) >= base_snap.get("depth", 0) \
            or cur_snap.get("file_count", 0) > base_snap.get("file_count", 0):
        return added
    pf = base_snap.get("files", {})
    cf = cur_snap.get("files", {})
    removed = list(cdiff.get("removed_paths", []))
    # Match each added path greedily to a strictly deeper removed path (preferring exact sha256 match).
    available = [(p, len(Path(p).parts) - 1, pf.get(p, {}).get("sha256")) for p in removed]
    unmatched: list[str] = []
    for ap in added:
        adepth = len(Path(ap).parts) - 1
        asha = cf.get(ap, {}).get("sha256")
        match_idx = None
        for idx, (_rp, rdepth, rsha) in enumerate(available):
            if rdepth > adepth and asha and rsha == asha:
                match_idx = idx
                break
        if match_idx is None:
            for idx, (_rp, rdepth, _rsha) in enumerate(available):
                if rdepth > adepth:
                    match_idx = idx
                    break
        if match_idx is not None:
            available.pop(match_idx)
        else:
            unmatched.append(ap)
    return unmatched


def cmd_done(args) -> int:
    if os.environ.get("LOOM_IN_VERIFY") == "1":
        raise LoomError("cannot run `loom done` inside cycle.verify_cmd")
    thread = Thread(args.home)
    config = thread.config()
    kind, note = args.kind, clip(flat(args.note), MAX_NOTE_CHARS)

    commit_sha, commit_warn = None, None
    with _pool._exclusive_lock(thread.store / "done.lock"):
        report, due = inspect(thread), step_back_due(thread)
        cycles = thread.cycles()
        prev_snap = load_snapshot(thread)
        cleanup_base = load_cleanup_baseline(thread)
        cur_snap = take_snapshot(thread, report=report, cache_text=False)
        diff = diff_snapshots(prev_snap, cur_snap, thread=thread) if prev_snap is not None else None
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
            base_for_cleanup = cleanup_base if cleanup_base is not None else prev_snap
            if base_for_cleanup is not None:
                cdiff = diff_snapshots(base_for_cleanup, cur_snap, thread=thread)
                empty_host_disk = (
                    base_for_cleanup.get("file_count", 0) == 0
                    and base_for_cleanup.get("scratch_bytes", 0) == 0
                    and base_for_cleanup.get("ignored_bytes", 0) == 0
                    and not base_for_cleanup.get("ignored_capped", False)
                    and base_for_cleanup.get("state_lines", 0) <= config["budget"]["state_lines"]
                    and float(config["resources"]["thread_gb"]) == 0
                    and report["disk"] >= config["resources"]["disk_clean_at"]
                )
                extra_added = _non_flatten_additions(base_for_cleanup, cur_snap, cdiff)
                if extra_added or cdiff.get("added_child_threads"):
                    refusal.append("Cleanup cannot add new files; delete or merge existing ones instead.")
                elif cur_snap["code_bytes"] > base_for_cleanup.get("code_bytes", 0):
                    refusal.append("Cleanup cannot increase code size; delete or merge code instead.")
                if cur_snap.get("scratch_bytes", 0) > base_for_cleanup.get("scratch_bytes", 0):
                    refusal.append(
                        f"Cleanup cannot move or add files into {config['resources']['scratch']}/; "
                        "delete or merge files instead."
                    )
                elif _ignored_grew(base_for_cleanup, cur_snap):
                    refusal.append(
                        "Cleanup cannot move or add files into ignored folders; "
                        "delete or merge files instead."
                    )
                disk_only_cleanup = bool(
                    report["disk_problems"] and not report["budget_problems"] and not empty_host_disk
                )
                if disk_only_cleanup:
                    if not any(r in SPACE_REDUCTIONS for r in cdiff["reduced"]):
                        refusal.append(
                            "Disk cleanup must actually free space (smaller code, smaller scratch/, "
                            "less ignored data, less thread disk usage, or less disk used); "
                            "shortening STATE.md alone is not enough."
                        )
                elif not empty_host_disk and not cdiff["reduced"]:
                    refusal.append(
                        "Cleanup must measurably reduce something (fewer files, shallower folders, "
                        "shorter STATE.md, smaller code/scratch, or less disk used)."
                    )
        elif kind in ("stepback", "finished"):
            refusal += report["untidy"]
        if kind == "stepback":
            if diff is None:
                seal_path = thread.store / "seal.json"
                seal_has_snap = bool(seal_path.is_file() and _read_lock_json(seal_path).get("snapshot"))
                if seal_path.is_file() and (cycles or seal_has_snap):
                    refusal.append(
                        f"Cannot verify step-back no-code rule: {STORE}/snapshot.json is missing. "
                        "Restore it or have the researcher run `loom seal`."
                    )
            elif diff["code_changed_paths"]:
                changed_code = diff["code_changed_paths"]
                sample = ", ".join(changed_code[:5]) + ("..." if len(changed_code) > 5 else "")
                refusal.append(
                    f"Step-back cycles allow no code changes (only {STATE} and notes may change); "
                    f"revert code edits first (changed: {sample})."
                )
        previous = cycles[-1].get("next") if cycles else \
            hashlib.sha256(flat(sections(STATE_TEMPLATE)["next"]).encode()).hexdigest()[:12]
        if kind in (*WORK, "stepback") and report["has_state"] and not report["next_problem"] \
                and next_step(thread) == previous:
            refusal.append(f'"## Next" in {STATE} is the same as before this cycle. Write the step '
                           "that comes after this one, so the next cycle can start without you.")
        if kind == "waiting" and blank(sections(thread.text(STATE)).get("waiting on the researcher")):
            refusal.append(f'Write the question under "## Waiting on the researcher" in {STATE} first.')
        verified = False
        if not refusal and kind == "finished" and config["cycle"].get("verify_cmd"):
            ok_verify, verify_err = run_verify_cmd(thread, config)
            if not ok_verify:
                refusal.append(verify_err)
            else:
                verified = True
        if refusal:
            allow_baseline = not (
                kind == "cleanup" and prev_snap is not None and (
                    not (report["budget_problems"] or report["thread_quota_problem"])
                    or cur_snap.get("scratch_bytes", 0) > prev_snap.get("scratch_bytes", 0)
                    or _ignored_grew(prev_snap, cur_snap)
                    or bool(diff and diff.get("added_child_threads"))
                )
            )
            if report["untidy"] and allow_baseline:
                ensure_cleanup_baseline(thread, cur_snap)
            print("Not recorded.")
            for line in refusal:
                print(f"- {line}")
            return 1

        number = len(cycles) + 1
        entry = {
            "n": number, "ts": now(), "kind": kind, "note": note,
            "disk": report["disk"], "next": next_step(thread),
            "diff": {k: diff[k] for k in _DIFF_SUMMARY_KEYS} if diff is not None else {"baseline_missing": True},
        }
        if kind == "finished":
            entry["charter"] = thread.charter_hash()
            if verified:
                entry["verified"] = True
        if agent_label := os.environ.get("LOOM_CYCLE_AGENT", "").strip():
            entry["agent"] = agent_label
        if raw_started := os.environ.get("LOOM_CYCLE_STARTED", "").strip():
            try:
                started_ts = float(raw_started)
            except ValueError:
                started_ts = math.nan
            if math.isfinite(started_ts) and started_ts > 0:
                delta_s = time.time() - started_ts
                if -5.0 <= delta_s <= 365 * 86400:
                    entry["duration_s"] = round(max(0.0, delta_s), 3)
        if raw_cycle_gpu := os.environ.get("LOOM_CYCLE_GPU", "").strip():
            try:
                parsed_gpu = parse_gpu_spec(raw_cycle_gpu)
            except _pool.PoolError:
                parsed_gpu = ""
            if parsed_gpu and parsed_gpu.lower() != "none" and _pool.pool_request_count(parsed_gpu) == 0:
                entry["gpu"] = parsed_gpu
        for tok_env, tok_field in (("LOOM_CYCLE_TOKENS_IN", "tokens_in"), ("LOOM_CYCLE_TOKENS_OUT", "tokens_out")):
            raw_tok = os.environ.get(tok_env, "").strip()
            if raw_tok and raw_tok.isascii() and raw_tok.isdigit():
                entry[tok_field] = int(raw_tok)
        if config["cycle"].get("auto_commit"):
            commit_sha, commit_warn = auto_commit_cycle(thread, config, number, kind, note)
            if commit_sha:
                entry["commit"] = commit_sha
        append_jsonl(thread.store / "cycles.jsonl", entry)
        save_snapshot(thread, cur_snap)
        clear_cleanup_baseline(thread)
        clear_last_run(thread)
    extra = f" [commit {commit_sha}]" if commit_sha else ""
    print(f"Cycle {number} recorded ({kind}){extra}.")
    if commit_warn:
        print(f"Note: {commit_warn}")
    upcoming = step_back_due(thread)
    if upcoming and kind not in ("finished", "waiting"):
        print(f"The next cycle is a step back: {upcoming}.")
    return 0


def _pool_leases_for(root: Path, configured_pool="") -> dict[str, dict | None]:
    pool_dir = _pool.default_pool_dir(root)
    env_pool = os.environ.get("LOOM_GPU_POOL", "").strip()
    raw = env_pool if env_pool else configured_pool
    try:
        pool_ids = _pool.parse_gpu_pool_list(raw) or None
    except _pool.PoolError:
        pool_ids = None
    return _pool.pool_status(pool_dir, pool_ids)


def _record_live_gpu_owners(live: dict | None, thread_name: str, gpu_owners: dict[str, list[str]]) -> None:
    if not live:
        return
    raw_val = live.get("gpu")
    if raw_val is None or raw_val == "" or isinstance(raw_val, bool):
        return
    raw_gpu = str(raw_val).strip()
    low_gpu = raw_gpu.lower()
    if not raw_gpu or low_gpu in ("none", "pending", "auto", "pool") or low_gpu.startswith(("auto:", "pool:")):
        return
    for gid in raw_gpu.split(","):
        gid = gid.strip()
        if gid:
            gpu_owners.setdefault(gid, []).append(thread_name)


def _thread_idle_status(
    thread: Thread,
    report: dict,
    cycles: list[dict],
    last_run: dict | None,
    state: dict | None = None,
) -> str:
    if report["finished"]:
        return "finished"
    if is_last_run_failed(last_run, cycles, finished=False):
        return "failed"
    if is_thread_waiting(thread, cycles, state):
        return "waiting"
    return "idle"


def cmd_status(args) -> int:
    thread_obj: Thread | None = None
    try:
        thread_obj = Thread(args.home)
        root = thread_obj.root
    except LoomError as exc:
        if not str(exc).startswith(f"no {CHARTER} here"):
            raise
        root = Path(args.home or ".").expanduser().resolve()
    if not root.exists():
        raise LoomError(f"folder not found: {root}")
    if not root.is_dir():
        raise LoomError(f"not a directory: {root}")
    has_thread = thread_obj is not None
    config = thread_obj.config() if has_thread else DEFAULTS
    limits = config["resources"]
    used, free = disk(root)
    note = ("stop writing" if used >= limits["disk_stop_at"]
            else "clean up first" if used >= limits["disk_clean_at"] else "fine")
    thread_info: dict | None = None
    if has_thread and limits["thread_gb"] > 0:
        sz = folder_size(root)
        thread_info = {
            "bytes": sz, "limit_gb": float(limits["thread_gb"]),
            "status": "over limit" if sz > limits["thread_gb"] * 2 ** 30 else "fine",
        }
    found, leases = gpus(), _pool_leases_for(root, limits.get("gpu_pool", ""))
    try:
        load1_raw: float | None = os.getloadavg()[0]
    except (AttributeError, OSError):
        load1_raw = None
    cpu_cores, agents_list, cooldowns = os.cpu_count(), _agents.available_summary(), _agents.active_cooldowns()
    sizes: list[tuple[int, str]] = []
    try:
        for child in root.iterdir():
            try:
                if not child.is_symlink() and child.is_dir():
                    sizes.append((folder_size(child), child.name))
            except OSError:
                continue
    except OSError:
        pass
    sizes = sorted(sizes, reverse=True)[:6]

    if getattr(args, "json", False):
        payload = {
            "root": str(root), "has_thread": has_thread,
            "disk": {
                "used_pct": used, "free_bytes": free,
                "clean_at": limits["disk_clean_at"], "stop_at": limits["disk_stop_at"], "status": note,
            },
            "thread": thread_info, "gpus": found, "pool": leases,
            "cpu": {"load_1m": round(load1_raw, 2) if load1_raw is not None else None, "cores": cpu_cores},
            "agents": agents_list, "cooldowns": cooldowns,
            "largest_folders": [
                {"name": name, "bytes": size, "scratch": name == limits["scratch"]} for size, name in sizes
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print(f"Disk   {used}% full, {human(free)} free: {note} "
          f"(clean at {limits['disk_clean_at']}%, stop at {limits['disk_stop_at']}%)")
    if thread_info is not None:
        print(f"Thread {human(thread_info['bytes'])} of {limits['thread_gb']:g} GB: {thread_info['status']}")
    for line in gpu_lines(found) or ["GPU    none found"]:
        print(line)
    if leases:
        parts = []
        for gid, h in leases.items():
            if h:
                who = h.get("thread") or f"pid {h.get('pid', '?')}"
                parts.append(f"{gid}:{who}{' [static]' if h.get('mode') == 'static' else ''}")
            else:
                parts.append(f"{gid}:free")
        print("Pool   " + ", ".join(parts))
    if load1_raw is not None:
        print(f"CPU    load {load1_raw:.1f} on {cpu_cores or '?'} cores")
    print("Agents " + ", ".join(agents_list))
    if cooldowns:
        print("Cool   " + ", ".join(
            f"{prov} ({int(math.ceil(info['remaining']))}s left)" for prov, info in sorted(cooldowns.items())
        ))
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
    seen_resolved: set[Path] = set()
    for folder in targets:
        candidates: list[Path] = []
        try:
            if folder.is_dir():
                candidates.append(folder)
                try:
                    entries = sorted(folder.iterdir())
                except OSError:
                    entries = []
                for p in entries:
                    try:
                        if not p.is_symlink() and p.is_dir():
                            candidates.append(p)
                    except OSError:
                        continue
        except OSError:
            pass
        for c in candidates:
            if not _has_lstat_entry(c / CHARTER):
                continue
            try:
                resolved = c.resolve()
            except OSError:
                continue
            if resolved not in seen_resolved:
                seen_resolved.add(resolved)
                roots.append(c)
    if not roots and not folders:
        try:
            roots.append(Thread(home).root)
        except LoomError:
            pass
    return roots


def _live_status_tag(live: dict) -> str:
    if live.get("state") == "cooldown":
        return "COOLDOWN"
    if live.get("state") == "wait_gpu" or live.get("gpu_mode") == "pool:waiting":
        return "WAIT-GPU"
    return "RUNNING"


def _failed_run_alert(last_run: dict) -> tuple[int, str]:
    fail_rc = _safe_int(last_run.get("exit_code"), 1)
    fail_reason = flat(last_run.get("reason")) or "run exited with error"
    return fail_rc, f"last run failed (exit {fail_rc}): {fail_reason}"


def describe(thread: Thread, live: dict | None = None) -> list[str]:
    cycles, report = thread.cycles(), inspect(thread)
    state, charter = sections(thread.text(STATE)), sections(thread.text(CHARTER))
    last = cycles[-1] if cycles else None
    last_run = load_last_run(thread)
    run_failed = live is None and is_last_run_failed(last_run, cycles, finished=report["finished"])
    progress = (
        f"cycle {last.get('n', '?')}, {ago(last.get('ts', ''))}, {last.get('kind', '?')}"
        if last else "not started"
    )
    if live:
        head = f"{thread.root.name}: {_live_status_tag(live)} ({_format_runner_info(live)}) · {progress}"
    elif run_failed:
        head = f"{thread.root.name}: FAILED (exit {_safe_int(last_run.get('exit_code'), 1)}) · {progress}"
    else:
        head = f"{thread.root.name}: {progress}"
    out = [head, f"  goal  {first_line(charter.get('goal'))}"]
    if last:
        via = f" [{last['agent']}]" if last.get("agent") else ""
        out.append(f"  last  {clip(flat(last.get('note') or ''), 110)}{via}")
    next_line = first_line(state.get("next"))
    if next_line or not report["finished"]:
        out.append(f"  next  {next_line}")
    asks = state.get("waiting on the researcher")
    if not blank(asks):
        out += [f"  asks  {line.strip(' -*')}" for line in asks.splitlines() if line.strip(" -*")]
    out += [f"  !     {problem}" for problem in report["blocking"] + report["untidy"]]
    if run_failed:
        out.append(f"  !     {_failed_run_alert(last_run)[1]}")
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
            _record_live_gpu_owners(live, thread.root.name, gpu_owners)
            print("\n".join(describe(thread, live)) + "\n")
        except (LoomError, _pool.PoolError, _agents.AgentError, OSError) as exc:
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


def _stat_stop_file(stop_file: Path) -> os.stat_result | None:
    try:
        st = os.lstat(stop_file)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise LoomError(f"{stop_file} must not be a symlink" if stat.S_ISLNK(st.st_mode) else f"{stop_file} must be a regular file")
    return st


def _has_stop_file(stop_file: Path) -> bool:
    return _stat_stop_file(stop_file) is not None


def cmd_stop(args) -> int:
    roots = discover_threads(args.folders, args.home)
    if not roots:
        print("No threads here to stop.")
        return 1
    had_error = False
    for root in roots:
        try:
            thread = Thread(str(root))
            stop_file = thread.store / "STOP"
            _stat_stop_file(stop_file)
            atomic_write(stop_file, f"stopped at {now()}\n")
            live, prefix = running_info(thread), f"{thread.root.name}: wrote .loom/STOP"
            if live and args.force:
                pid = live.get("pid")
                valid_pid = isinstance(pid, int) and not isinstance(pid, bool)
                if valid_pid and pid > 1 and pid != os.getpid():
                    try:
                        os.kill(pid, signal.SIGTERM)
                        print(f"{prefix} and sent SIGTERM to pid {pid}.")
                    except OSError as exc:
                        print(f"{prefix} (could not signal pid {pid}: {exc}).")
                elif valid_pid and pid == os.getpid():
                    print(f"{prefix} (pid {pid} is current process; not signaling self).")
                else:
                    print(f"{prefix} (ignored invalid runner pid {pid!r}).")
            elif live:
                print(f"{prefix} (pid {live.get('pid', '?')} will stop after the current cycle).")
            else:
                print(f"{prefix} (not currently running).")
        except (LoomError, OSError) as exc:
            had_error = True
            print(f"{root.name}: ERROR ({exc})")
    return 1 if had_error else 0


def _strip_leading_dash(raw: list[str] | None) -> list[str]:
    items = list(raw or [])
    return items[1:] if items and items[0] == "--" else items


def _resolve_cycle_agents(args, config: dict, mode: str) -> list:
    """Resolve the ordered fallback list of AgentSpec objects for this cycle mode."""
    raw_cmd = _strip_leading_dash(args.cmd)
    role_flag = {"stepback": args.stepback_agent, "cleanup": args.cleanup_agent}.get(mode)
    if role_flag is not None:
        return _agents.resolve_specs(role_flag, config.get("agents"))
    if raw_cmd:
        return [_agents.raw_command_spec(raw_cmd)]
    if args.agent is not None:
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


def _log_max_bytes(config: dict) -> int:
    mb = float(config["resources"].get("log_max_mb", 5))
    return 0 if mb <= 0 else max(1, int(mb * 1024 * 1024))


def _safe_fileno(stream) -> int | None:
    try:
        return stream.fileno()
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        return None


def _rotate_run_log(thread: Thread, max_bytes: int, *, in_process: bool = False) -> bool:
    """Rotate `.loom/run.log` to `.loom/run.log.1` when size >= `max_bytes`.

    When `in_process=True`, rotates ONLY if `sys.stdout.fileno()` points to the exact
    `(st_dev, st_ino)` of `.loom/run.log`, flushing streams and atomically `dup2`ing
    a fresh `O_APPEND` descriptor onto stdout (and stderr when matching) so child
    processes and subsequent writes target the new inode with zero leaked FDs.
    """
    if max_bytes <= 0 or thread.store.is_symlink():
        return False
    log_path, backup_path = thread.store / "run.log", thread.store / "run.log.1"
    if log_path.is_symlink() or backup_path.is_symlink() or backup_path.is_dir():
        return False
    try:
        log_st = os.lstat(log_path)
    except OSError:
        return False
    if not stat.S_ISREG(log_st.st_mode):
        return False
    if not in_process:
        if log_st.st_size < max_bytes:
            return False
        try:
            os.replace(log_path, backup_path)
            return True
        except OSError:
            return False

    stdout_fd = _safe_fileno(sys.stdout)
    if stdout_fd is None:
        return False
    log_key = (log_st.st_dev, log_st.st_ino)
    try:
        out_st = os.fstat(stdout_fd)
    except OSError:
        return False
    if (out_st.st_dev, out_st.st_ino) != log_key:
        return False

    stderr_fd = _safe_fileno(sys.stderr)
    stderr_matches = False
    if stderr_fd is not None:
        try:
            err_st = os.fstat(stderr_fd)
            stderr_matches = (err_st.st_dev, err_st.st_ino) == log_key
        except OSError:
            pass
    for stream in (sys.stdout, *( [sys.stderr] if stderr_matches else [] )):
        try:
            stream.flush()
        except OSError:
            pass
    try:
        log_st = os.stat(log_path)
    except OSError:
        return False
    if (log_st.st_dev, log_st.st_ino) != log_key or log_st.st_size < max_bytes:
        return False

    new_fd = None
    try:
        os.replace(log_path, backup_path)
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_CLOEXEC", 0)
        new_fd = os.open(str(log_path), flags, 0o666)
        os.dup2(new_fd, stdout_fd)
        if stderr_matches and stderr_fd is not None and stderr_fd != stdout_fd:
            os.dup2(new_fd, stderr_fd)
    except OSError:
        return False
    finally:
        if new_fd is not None:
            try:
                os.close(new_fd)
            except OSError:
                pass
    print(f"[loom] rotated {STORE}/run.log (previous log saved to {STORE}/run.log.1)", flush=True)
    return True


def _read_log_tail(path: Path, max_bytes: int = 8192, max_lines: int = 10) -> list[str]:
    """Read at most the last `max_bytes` of a log file without loading the entire file."""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            start = max(0, size - max_bytes)
            handle.seek(start)
            data = handle.read(max_bytes)
    except OSError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    if start > 0 and len(lines) > max_lines:
        lines = lines[1:]
    return lines[-max_lines:]


def _spawn_background(thread: Thread, args, *, note: str = "") -> int:
    log_path = thread.store / "run.log"
    thread.store.mkdir(parents=True, exist_ok=True)
    config = thread.config()
    cmd = [sys.executable, str(Path(__file__).resolve()), "--home", str(thread.root), "run",
           "--max-cycles", str(args.max_cycles), "--pause", str(args.pause)]
    for attr, flag, truthy in (
        ("hours", "--hours", False), ("timeout", "--timeout", False),
        ("gpu", "--gpu", False), ("gpu_pool", "--gpu-pool", False), ("gpu_wait", "--gpu-wait", False),
        ("agent", "--agent", True), ("stepback_agent", "--stepback-agent", True),
        ("cleanup_agent", "--cleanup-agent", True),
    ):
        val = getattr(args, attr, None)
        if (val if truthy else val is not None):
            cmd.extend([flag, str(val)])
    raw_cmd = _strip_leading_dash(args.cmd)
    if raw_cmd:
        cmd.extend(["--", *raw_cmd])

    child_env = dict(os.environ)
    for key in (
        "LOOM_THREAD", "LOOM_ROOT", "LOOM_SCRATCH", "LOOM_CYCLE_AGENT",
        "LOOM_GPU", "LOOM_IN_VERIFY", *_CYCLE_ENV_KEYS,
    ):
        child_env.pop(key, None)
    eff_gpu_raw = args.gpu if args.gpu is not None else config["resources"].get("gpu", "")
    if parse_gpu_spec(eff_gpu_raw):
        child_env.pop("CUDA_VISIBLE_DEVICES", None)

    _rotate_run_log(thread, _log_max_bytes(config), in_process=False)
    try:
        log_fd = os.open(
            str(log_path),
            os.O_WRONLY | os.O_CREAT | os.O_APPEND
            | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0),
            0o666,
        )
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise LoomError(f"{log_path} must not be a symlink")
        if exc.errno in (errno.EISDIR, errno.ENXIO):
            raise LoomError(f"{log_path} must be a regular file")
        raise
    if not stat.S_ISREG(os.fstat(log_fd).st_mode):
        os.close(log_fd)
        raise LoomError(f"{log_path} must be a regular file")
    os.set_blocking(log_fd, True)
    os.set_inheritable(log_fd, False)
    with os.fdopen(log_fd, "a", encoding="utf-8") as log_handle:
        log_handle.write(f"\n--- loom run started {now()} ---\n")
        log_handle.flush()
        proc = subprocess.Popen(
            cmd, cwd=str(thread.root), env=child_env, stdin=subprocess.DEVNULL,
            stdout=log_handle, stderr=subprocess.STDOUT, start_new_session=True,
        )

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            if rc == 0 and note:
                print(f"Started {thread.root.name}{note}.")
            for line in _read_log_tail(log_path):
                print(line)
            return rc
        live_bg = running_info(thread)
        if live_bg is not None and live_bg.get("state") != "starting":
            break
        time.sleep(0.05)

    print(f"Started {thread.root.name} in background (pid {proc.pid}, log: {log_path}){note}.")
    print("Watch with `loom watch` or `loom threads`, and stop cleanly with `loom stop`.")
    return 0


def _resolve_gpu_settings(thread: Thread, config: dict, args) -> tuple[str, int, _pool.GpuPool | None, float]:
    raw_gpu = args.gpu if args.gpu is not None else config["resources"].get("gpu", "")
    gpu_spec = parse_gpu_spec(raw_gpu)
    pool_count = _pool.pool_request_count(gpu_spec)
    gpu_wait = (
        float(config["resources"].get("gpu_wait_seconds", 0))
        if getattr(args, "gpu_wait", None) is None
        else float(args.gpu_wait)
    )
    gpu_pool_obj = None
    if pool_count > 0:
        is_auto = gpu_spec.lower() == "auto" or gpu_spec.lower().startswith("auto:")
        auto_allowed = _pool.auto_allowed_ids(gpu_spec)
        env_pool = os.environ.get("LOOM_GPU_POOL", "").strip()
        raw_pool = (
            args.gpu_pool if getattr(args, "gpu_pool", None) is not None
            else (env_pool if env_pool else config["resources"].get("gpu_pool", ""))
        )
        detected = [str(g["index"]) for g in gpus()]
        parsed_pool = _pool.parse_gpu_pool_list(raw_pool)
        if parsed_pool:
            pool_ids = parsed_pool
            if auto_allowed is not None:
                pool_ids = [gid for gid in pool_ids if gid in set(auto_allowed)]
                if not pool_ids:
                    raise _pool.PoolError(f"{gpu_spec} matched no GPUs in pool [{raw_pool}]")
        elif is_auto and not detected:
            # 0-GPU host under auto / auto:<csv>: fall back cleanly to CPU instead of hanging.
            return "none", 0, None, gpu_wait
        elif auto_allowed is not None:
            pool_ids = [gid for gid in detected if gid in set(auto_allowed)]
            if not pool_ids:
                raise _pool.PoolError(
                    f"{gpu_spec} matched no detected GPUs (found: {','.join(detected)})"
                )
        else:
            pool_ids = detected

        gpu_pool_obj = _pool.GpuPool(pool_ids, _pool.default_pool_dir(thread.root))
        if pool_count > len(pool_ids):
            raise _pool.PoolError(
                f"requested {pool_count} GPU(s) from pool, but pool only has "
                f"{len(pool_ids)} ({','.join(pool_ids)})"
            )
    return gpu_spec, pool_count, gpu_pool_obj, gpu_wait


def _sleep_interruptible(seconds: float, stop_file: Path, deadline: float | None) -> str | None:
    """Sleep up to `seconds`, returning 'stop' or 'hours' if interrupted early, else None."""
    end = time.monotonic() + max(0.0, seconds)
    while True:
        if _has_stop_file(stop_file):
            return "stop"
        now_mono = time.monotonic()
        if deadline is not None and now_mono >= deadline:
            return "hours"
        rem = end - now_mono
        if deadline is not None:
            rem = min(rem, max(0.0, deadline - now_mono))
        if rem <= 0:
            return None
        time.sleep(min(0.25, rem))


def _agent_readiness_tag(spec, *, bg: bool = False) -> str:
    if spec.kind == "app":
        return "unavailable (--bg unsupported)" if bg else "ready"
    if spec.kind in ("cli", "raw"):
        binary = spec.cmd[0] if spec.cmd else ""
        if not binary or not shutil.which(binary):
            return f"unavailable (missing {binary or 'binary'})"
    elif spec.kind == "api":
        has_key = bool(spec.api_key or (spec.api_key_env and os.environ.get(spec.api_key_env, "").strip()))
        if not has_key and not _agents._is_local_url(spec.api_base):
            return f"unavailable (missing {spec.api_key_env or 'API key'})"
    rem, _ = _agents.cooldown_remaining(spec.provider)
    if rem > 0:
        return f"cooldown {int(math.ceil(rem))}s"
    return "ready"


def _cmd_run_dry_run(
    thread: Thread,
    config: dict,
    args,
    role_specs: dict[str, list],
    gpu_spec: str,
    pool_count: int,
    gpu_pool_obj,
) -> int:
    report = inspect(thread)
    cycles = thread.cycles()
    mode = cycle_mode(thread, report)
    next_n = len(cycles) + 1
    is_static_gpu = bool(gpu_spec and gpu_spec.lower() != "none" and pool_count == 0)

    print(f"Dry run  {thread.root.name} (cycle {next_n}, mode: {mode})")
    print(f"Seal     {report['sealed']}")
    budget_status = "ok" if not report["untidy"] else "; ".join(report["untidy"])
    print(f"Budget   {budget_status} ({report['facts']})")

    live = running_info(thread)
    if live is not None:
        print(f"Runner   active ({_format_runner_info(live)})")

    for role in ("work", "stepback", "cleanup"):
        chain = ", ".join(
            f"{spec.label} [{_agent_readiness_tag(spec, bg=bool(args.bg))}]"
            for spec in role_specs[role]
        )
        print(f"Agent    {role:<8} {chain}")

    pool_dir = _pool.default_pool_dir(thread.root)
    if gpu_pool_obj is not None or is_static_gpu:
        ids = gpu_pool_obj.gpu_ids if gpu_pool_obj is not None else _pool.parse_gpu_pool_list(gpu_spec)
        leases = _pool.pool_status(pool_dir, ids)
        lease_parts = [f"{gid}:{(h.get('thread') or 'busy') if h else 'free'}" for gid, h in leases.items()]
        if gpu_pool_obj is not None:
            free_cnt = sum(1 for h in leases.values() if h is None)
            print(f"GPU      {gpu_spec} from [{','.join(ids)}] ({free_cnt}/{len(ids)} free; {', '.join(lease_parts)})")
        else:
            print(f"GPU      static {gpu_spec} ({', '.join(lease_parts)})")
    elif gpu_spec.lower() == "none":
        print("GPU      none (CPU only)")
    else:
        print("GPU      default (unpinned)")

    vc = config["cycle"].get("verify_cmd")
    vc_str = (vc if isinstance(vc, str) else " ".join(vc)).strip() if vc else ""
    ac = "on" if config["cycle"].get("auto_commit") else "off"
    print(f"Gates    verify_cmd={vc_str or 'none'}, auto_commit={ac}")

    blockers: list[str] = []
    if report["sealed"] != "sealed":
        blockers.append(report["blocking"][0])
    if is_thread_finished(thread, report, cycles):
        blockers.append("thread is already finished (unchanged ## Next)")
    if report["disk"] >= report["stop_at"] and not config["resources"].get("auto_clean_scratch"):
        blockers.append(f"disk is {report['disk']}% full (stop mark {report['stop_at']}%)")

    if blockers:
        for item in blockers:
            print(f"Blocked  {item}")
        return 1
    print("Result   runnable (dry run; no locks acquired, no files written).")
    return 0


def _validate_run_args(args) -> None:
    if args.max_cycles < 1:
        raise LoomError("--max-cycles must be >= 1")
    if not math.isfinite(args.pause) or args.pause < 0:
        raise LoomError("--pause must be >= 0")
    if args.hours is not None and (not math.isfinite(args.hours) or args.hours <= 0):
        raise LoomError("--hours must be > 0")
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout < 0):
        raise LoomError("--timeout must be >= 0")
    if getattr(args, "gpu_wait", None) is not None and (not math.isfinite(args.gpu_wait) or args.gpu_wait < 0):
        raise LoomError("--gpu-wait must be >= 0")
    if getattr(args, "gpu_pool", None) is not None and not _pool.parse_gpu_pool_list(args.gpu_pool):
        raise LoomError("--gpu-pool must list at least one GPU ID")


def _add_nonneg_int(acc: int | None, val) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return (acc or 0) + val
    return acc


def _effective_attempt_timeout(
    timeout: float,
    stop_file: Path,
    hours_deadline: float | None,
) -> tuple[float | None, str | None]:
    """Return `(effective_timeout, stop_reason)` clamped strictly to `hours_deadline`."""
    if _has_stop_file(stop_file):
        return None, "stop"
    eff: float | None = timeout if timeout > 0 else None
    if hours_deadline is not None:
        remaining = hours_deadline - time.monotonic()
        if remaining <= 0:
            return None, "hours"
        eff = remaining if eff is None else min(eff, remaining)
    return eff, None


def _launch_bg_run(thread: Thread, args, gpu_spec: str, is_static_gpu: bool) -> int:
    info = running_info(thread)
    if info is not None:
        raise LoomError(f"thread {thread.root.name} is already running ({_format_runner_info(info)})")
    if is_static_gpu:
        static_ids = _pool.parse_gpu_pool_list(gpu_spec)
        cur_leases = _pool.pool_status(_pool.default_pool_dir(thread.root), static_ids)
        for gid in static_ids:
            holder = cur_leases.get(gid)
            if holder:
                who = holder.get("thread") or f"pid {holder.get('pid', '?')}"
                raise _pool.PoolError(f"GPU {gid} is already leased by {who}")
    return _spawn_background(thread, args)


def _check_cycle_preflight(
    thread: Thread,
    config: dict,
    args,
    stop_file: Path,
    hours_deadline: float | None,
    log_max_bytes: int,
    say,
) -> tuple[dict | None, list[dict] | None, tuple[int, str] | None]:
    """Run between-cycle stop, seal, completion, disk/quota, and wall-clock gates."""
    _rotate_run_log(thread, log_max_bytes, in_process=True)
    report = inspect(thread)
    if _has_stop_file(stop_file):
        return None, None, (0, "stopped: .loom/STOP is present.")
    if report["sealed"] != "sealed":
        return None, None, (1, "stopped: " + report["blocking"][0])
    cycles = thread.cycles()
    if is_thread_finished(thread, report, cycles):
        return None, cycles, (
            0,
            'stopped: the thread is already finished. Edit CHARTER.md and run `loom seal`, '
            'or set a new "## Next" in STATE.md, to continue.',
        )
    if report["disk"] >= report["stop_at"] or report["thread_quota_problem"]:
        scratch_dir = _safe_scratch_dir(thread, config)
        if config["resources"].get("auto_clean_scratch") and scratch_dir is not None:
            freed = clean_scratch(thread)
            if freed:
                say(f"auto-cleaned {config['resources']['scratch']}/ ({human(freed)} freed).")
                report = inspect(thread)
        if report["disk"] >= report["stop_at"]:
            sz = folder_size(scratch_dir) if scratch_dir is not None else 0
            extra = f" ({config['resources']['scratch']}/ holds {human(sz)}.)" if sz else ""
            return None, cycles, (
                1,
                f"stopped: the disk is {report['disk']}% full. Free space, then run again.{extra}",
            )
    if hours_deadline is not None and time.monotonic() >= hours_deadline:
        return None, cycles, (0, f"stopped: {args.hours:g} hours are up.")
    return report, cycles, None


def _build_cycle_env(
    thread: Thread,
    config: dict,
    spec,
    mode: str,
    cycle_gpu: str,
    cycle_tokens_in: int | None,
    cycle_tokens_out: int | None,
) -> dict[str, str]:
    env = dict(os.environ)
    env["LOOM_THREAD"] = thread.root.name
    env["LOOM_ROOT"] = str(thread.root)
    env["LOOM_SCRATCH"] = str(thread.root / config["resources"]["scratch"])
    env["LOOM_CYCLE_AGENT"] = spec.label
    env["LOOM_CYCLE_MODE"] = mode
    env["LOOM_CYCLE_STARTED"] = f"{time.time():.3f}"
    env.pop("LOOM_CYCLE_TOKENS_IN", None)
    env.pop("LOOM_CYCLE_TOKENS_OUT", None)
    if cycle_tokens_in is not None:
        env["LOOM_CYCLE_TOKENS_IN"] = str(cycle_tokens_in)
    if cycle_tokens_out is not None:
        env["LOOM_CYCLE_TOKENS_OUT"] = str(cycle_tokens_out)
    if cycle_gpu:
        if cycle_gpu.lower() == "none":
            env.pop("LOOM_GPU", None)
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            env["LOOM_GPU"] = cycle_gpu
            env["CUDA_VISIBLE_DEVICES"] = cycle_gpu
    if mode == "work" and cycle_gpu and cycle_gpu.lower() != "none" \
            and _pool.pool_request_count(cycle_gpu) == 0:
        env["LOOM_CYCLE_GPU"] = cycle_gpu
    else:
        env.pop("LOOM_CYCLE_GPU", None)
    return env


def _acquire_cycle_gpu(
    thread: Thread,
    mode: str,
    specs: list,
    before: int,
    gpu_spec: str,
    pool_count: int,
    gpu_pool_obj,
    gpu_wait: float,
    is_static_gpu: bool,
    stop_file: Path,
    hours_deadline: float | None,
    lock: ThreadLock,
    lock_meta_fn,
    say,
) -> tuple[object | None, str, str, str | None]:
    if gpu_pool_obj is None:
        return None, gpu_spec, ("static" if is_static_gpu else ""), None
    if mode != "work":
        return None, "none", "pool:idle", None

    def _on_gpu_wait():
        lock.update(lock_meta_fn("wait_gpu", specs[0].label, before + 1, gpu="", gpu_mode="pool:waiting"))
        say(f"cycle {before + 1}: waiting for {pool_count} free GPU(s) from pool "
            f"[{','.join(gpu_pool_obj.gpu_ids)}]...")

    lease = gpu_pool_obj.acquire(
        pool_count,
        meta={"thread": thread.root.name, "root": str(thread.root), "pid": os.getpid(), "cycle": before + 1},
        gpus_info_fn=gpus,
        stop_check=lambda: _has_stop_file(stop_file),
        deadline=hours_deadline,
        wait_timeout=gpu_wait,
        on_wait=_on_gpu_wait,
    )
    if lease is None:
        return None, "", "pool", ("stop" if _has_stop_file(stop_file) else "hours")
    return lease, lease.spec, "pool", None


def _run_exhaustion_summary(closed_in_run: int, unclosed: int, max_cycles: int) -> tuple[int, str]:
    if closed_in_run == 0:
        return 1, f"stopped: {max_cycles} attempt(s) ended without closing a cycle."
    if unclosed > 0:
        return (
            1,
            f"stopped: {closed_in_run} cycle(s) closed across {max_cycles} attempts (last attempt unclosed).",
        )
    if closed_in_run < max_cycles:
        return (
            0,
            f"stopped: {closed_in_run} cycle(s) closed across {max_cycles} attempts. Run again to continue.",
        )
    return 0, f"stopped: {closed_in_run} cycles run. Run again to continue."


def _clear_stale_stop(stop_file: Path, stale_stop_sig: tuple[int, int, int] | None) -> None:
    """Clear only a pre-existing regular STOP marker (same inode/mtime) so concurrent `loom stop` survives."""
    if stale_stop_sig is None:
        return
    st_after = _stat_stop_file(stop_file)
    if st_after is not None and (st_after.st_dev, st_after.st_ino, st_after.st_mtime_ns) == stale_stop_sig:
        try:
            stop_file.unlink(missing_ok=True)
        except OSError:
            pass


def _record_last_run(
    thread: Thread,
    exit_code: int,
    stop_reason: str,
    closed_in_run: int,
    attempts: int,
    last_known_cycles_n: int,
    last_agent_label: str,
    started: float,
    run_tokens_in: int | None,
    run_tokens_out: int | None,
) -> None:
    try:
        final_cycles_n = len(thread.cycles())
    except LoomError:
        final_cycles_n = last_known_cycles_n
    record: dict = {
        "ts": now(),
        "exit_code": exit_code,
        "reason": clip(flat(stop_reason), 240),
        "cycles_closed": closed_in_run,
        "attempts": attempts,
        "last_cycle_n": final_cycles_n,
        "agent": last_agent_label,
        "elapsed_seconds": round(max(0.0, time.monotonic() - started), 3),
    }
    if run_tokens_in is not None:
        record["tokens_in"] = run_tokens_in
    if run_tokens_out is not None:
        record["tokens_out"] = run_tokens_out
    _save_last_run(thread, record)


def _attempt_cycle_specs(
    thread: Thread,
    config: dict,
    specs: list,
    mode: str,
    before: int,
    cycle_gpu: str,
    gpu_mode: str,
    unclosed: int,
    timeout: float,
    stop_file: Path,
    hours_deadline: float | None,
    lock: ThreadLock,
    lock_meta_fn,
    stop_msg_fn,
    say,
    state: dict,
) -> dict:
    """Try ordered fallback specs for one cycle, respecting deadlines, stops, and cooldowns."""
    outcome = {
        "closed": False,
        "all_unavailable": True,
        "skipped_cooldown": False,
        "non_rl_unclosed": False,
        "last_unavailable": "",
        "cooled_specs": [],
        "stop": None,
    }
    attempted_in_cycle = False

    for attempt_idx, spec in enumerate(specs):
        _, stop_why = _effective_attempt_timeout(timeout, stop_file, hours_deadline)
        if stop_why is not None:
            outcome["stop"] = (0, stop_msg_fn(stop_why))
            return outcome

        cd_rem, cd_reason = _agents.cooldown_remaining(spec.provider)
        if cd_rem > 0:
            outcome["skipped_cooldown"] = True
            outcome["all_unavailable"] = False
            outcome["cooled_specs"].append(spec)
            detail = f": {cd_reason}" if cd_reason else ""
            say(f"cycle {before + 1}: skipping {spec.label} "
                f"(in cooldown for {int(math.ceil(cd_rem))}s{detail})")
            continue

        state["last_agent_label"] = spec.label
        prompt = build_run_prompt(thread, nudge=(unclosed > 0 or attempted_in_cycle), gpu_override=cycle_gpu)
        env = _build_cycle_env(
            thread, config, spec, mode, cycle_gpu,
            state["cycle_tokens_in"], state["cycle_tokens_out"],
        )
        eff_timeout, stop_why = _effective_attempt_timeout(timeout, stop_file, hours_deadline)
        if stop_why is not None:
            outcome["stop"] = (0, stop_msg_fn(stop_why))
            return outcome

        lock.update(lock_meta_fn(
            "running", spec.label, before + 1,
            gpu=cycle_gpu, gpu_mode=gpu_mode, cycle_started=now(),
        ))
        gpu_tag = f", gpu {cycle_gpu} [pool]" if gpu_mode == "pool" else ""
        say(f"cycle {before + 1}: starting {spec.label}"
            + (f" ({mode})" if mode != "work" else "") + gpu_tag)
        t0 = time.monotonic()
        result = _agents.invoke(
            spec, prompt, thread.root, env,
            timeout=eff_timeout,
            cycle_closed=lambda: len(thread.cycles()) > before,
        )
        elapsed = int(round(time.monotonic() - t0))
        state["run_tokens_in"] = _add_nonneg_int(state["run_tokens_in"], result.tokens_in)
        state["run_tokens_out"] = _add_nonneg_int(state["run_tokens_out"], result.tokens_out)
        state["cycle_tokens_in"] = _add_nonneg_int(state["cycle_tokens_in"], result.tokens_in)
        state["cycle_tokens_out"] = _add_nonneg_int(state["cycle_tokens_out"], result.tokens_out)

        if result.stopped:
            outcome["stop"] = (0, f"stopped: {result.reason or 'stopped by you'}.")
            return outcome

        if not result.unavailable:
            outcome["all_unavailable"] = False
            attempted_in_cycle = True
        else:
            outcome["last_unavailable"] = result.reason

        cycles = thread.cycles()
        state["last_known_cycles_n"] = len(cycles)
        if len(cycles) > before:
            _agents.clear_cooldown(spec.provider)
            outcome["closed"] = True
            state["cycle_tokens_in"] = None
            state["cycle_tokens_out"] = None
            last = cycles[-1]
            diff_str = format_diff(last.get("diff"))
            diff_part = f", {diff_str}" if diff_str else ""
            last_kind = last.get("kind", "")
            say(f"cycle {last.get('n', '?')} closed ({last_kind}) [{spec.label}, {elapsed}s{diff_part}]: "
                f"{last.get('note', '')}")
            if last_kind == "finished":
                outcome["stop"] = (0, 'stopped: the thread reports the charter\'s "Done when" is met.')
            elif last_kind == "waiting":
                outcome["stop"] = (0, f"stopped: the thread is waiting on you. See {STATE}.")
            return outcome

        if result.rate_limited:
            dur = _agents.record_cooldown(
                spec.provider,
                seconds=result.retry_after,
                reason=result.reason,
                by=thread.root.name,
            )
            if dur > 0:
                outcome["cooled_specs"].append(spec)
                say(f"cycle {before + 1}: {spec.label} rate-limited; cooling down "
                    f"provider '{spec.provider}' for {int(round(dur))}s")
            else:
                outcome["non_rl_unclosed"] = True
        elif not result.unavailable:
            outcome["non_rl_unclosed"] = True

        if _has_stop_file(stop_file):
            outcome["stop"] = (0, stop_msg_fn("stop"))
            return outcome
        if hours_deadline is not None and time.monotonic() >= hours_deadline:
            outcome["stop"] = (0, stop_msg_fn("hours"))
            return outcome

        why = f" ({result.reason})" if result.reason else ""
        if attempt_idx + 1 < len(specs):
            nxt = specs[attempt_idx + 1].label
            say(f"cycle {before + 1}: {spec.label} did not close the cycle{why}; trying {nxt}")
        elif why:
            say(f"cycle {before + 1}: {spec.label} did not close the cycle{why}.")
    return outcome


@contextlib.contextmanager
def _sigterm_guard(*, once: bool = False):
    """Translate SIGTERM into `_StopSignal` on the main thread and restore the previous handler."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    fired = False

    def _handler(_signum, _frame):
        nonlocal fired
        if not once or not fired:
            fired = True
            raise _StopSignal()

    prev = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev)


def cmd_run(args) -> int:
    _validate_run_args(args)

    thread = Thread(args.home)
    config = thread.config()
    dry_run = bool(getattr(args, "dry_run", False))
    if not dry_run and thread.seal() != "sealed":
        raise LoomError(inspect(thread)["blocking"][0])

    # Validate every reachable cycle role and GPU pool config up front before locks or --bg.
    role_specs = {role: _resolve_cycle_agents(args, config, role)
                  for role in ("work", "stepback", "cleanup")}
    initial_specs = role_specs.get(cycle_mode(thread), role_specs["work"])
    gpu_spec, pool_count, gpu_pool_obj, gpu_wait = _resolve_gpu_settings(thread, config, args)

    if args.bg and any(all(spec.kind == "app" for spec in specs) for specs in role_specs.values()):
        raise LoomError("`--agent app` is interactive and cannot be run with `--bg`")

    stop_file = thread.store / "STOP"
    st_before = _stat_stop_file(stop_file)
    if dry_run:
        return _cmd_run_dry_run(thread, config, args, role_specs, gpu_spec, pool_count, gpu_pool_obj)

    is_static_gpu = bool(gpu_spec and gpu_spec.lower() != "none" and pool_count == 0)
    if args.bg:
        return _launch_bg_run(thread, args, gpu_spec, is_static_gpu)

    timeout = float(config["cycle"]["timeout_seconds"]) if args.timeout is None else float(args.timeout)
    log_max_bytes, started, unclosed, closed_in_run = _log_max_bytes(config), time.monotonic(), 0, 0
    hours_deadline = (started + args.hours * 3600) if args.hours else None

    def say(text: str) -> None:
        print(f"[loom] {text}", flush=True)

    run_started = now()
    state: dict = {
        "last_known_cycles_n": len(thread.cycles()),
        "last_agent_label": initial_specs[0].label,
        "run_tokens_in": None,
        "run_tokens_out": None,
        "cycle_tokens_in": None,
        "cycle_tokens_out": None,
    }
    stale_stop_sig = (st_before.st_dev, st_before.st_ino, st_before.st_mtime_ns) if st_before else None

    def _stop_msg(why: str) -> str:
        return "stopped: .loom/STOP is present." if why == "stop" else f"stopped: {args.hours:g} hours are up."

    def _lock_meta(state_tag: str, agent: str, cycle_n: int, *, gpu: str, gpu_mode: str, **extra) -> dict:
        return {
            "pid": os.getpid(), "agent": agent, "started": run_started,
            "state": state_tag, "cycle": cycle_n, "gpu": gpu, "gpu_mode": gpu_mode, **extra,
        }

    default_gpu = "" if pool_count > 0 else gpu_spec
    default_gpu_mode = "pool" if pool_count > 0 else ("static" if is_static_gpu else "")
    initial_lock_meta = _lock_meta(
        "starting", initial_specs[0].label, state["last_known_cycles_n"] + 1,
        gpu=default_gpu, gpu_mode=default_gpu_mode,
    )
    lock = ThreadLock(thread)
    lock.acquire(initial_lock_meta)

    static_lease = None
    static_meta: dict = {}
    attempts = 0
    run_exit_code = 1
    run_stop_reason = ""
    write_last_run = False
    snap_taken_for_cycle: int | None = None

    def finish(code: int, message: str) -> int:
        nonlocal run_exit_code, run_stop_reason
        run_exit_code = code
        run_stop_reason = message[len("stopped: "):] if message.startswith("stopped: ") else message
        say(message)
        return code

    def _wait_cooldown(soonest_spec, min_rem: float, label_prefix: str, cycle_n: int) -> str | None:
        state["last_agent_label"] = soonest_spec.label
        lock.update(_lock_meta(
            "cooldown", soonest_spec.label, cycle_n,
            gpu=default_gpu, gpu_mode=default_gpu_mode,
            cooldown_provider=soonest_spec.label,
            cooldown_until=round(time.time() + min_rem, 3),
        ))
        say(f"cycle {cycle_n}: {label_prefix}; waiting {int(math.ceil(min_rem))}s for {soonest_spec.label}...")
        jitter = random.uniform(0.05, min(2.0, max(0.1, min_rem * 0.1)))
        return _sleep_interruptible(min_rem + jitter, stop_file, hours_deadline)

    try:
        with _sigterm_guard(once=True):
            if is_static_gpu:
                static_ids = _pool.parse_gpu_pool_list(gpu_spec)
                static_meta = {
                    "thread": thread.root.name, "root": str(thread.root), "pid": os.getpid(),
                    "cycle": state["last_known_cycles_n"] + 1, "mode": "static", "acquired": now(),
                }
                static_lease = _pool.acquire_static(
                    static_ids, _pool.default_pool_dir(thread.root), meta=static_meta,
                )

            _clear_stale_stop(stop_file, stale_stop_sig)
            clear_last_run(thread)
            write_last_run = True
            lock.update({**initial_lock_meta, "state": "running"})

            while attempts < args.max_cycles:
                report, cycles, preflight_stop = _check_cycle_preflight(
                    thread, config, args, stop_file, hours_deadline, log_max_bytes, say,
                )
                if cycles is not None:
                    state["last_known_cycles_n"] = len(cycles)
                if preflight_stop is not None:
                    return finish(*preflight_stop)
                assert report is not None

                before = len(thread.cycles())
                state["last_known_cycles_n"] = before
                if static_lease is not None and static_meta.get("cycle") != before + 1:
                    static_meta["cycle"] = before + 1
                    static_lease.update(static_meta)
                mode = cycle_mode(thread, report)
                specs = _resolve_cycle_agents(args, config, mode)
                state["last_agent_label"] = specs[0].label

                # Wait for provider cooldowns BEFORE acquiring a pooled GPU lease so GPUs stay busy.
                while True:
                    cooldown_checks = [
                        (spec, *_agents.cooldown_remaining(spec.provider)) for spec in specs
                    ]
                    if not (cooldown_checks and all(rem > 0 for _, rem, _ in cooldown_checks)):
                        break
                    soonest_spec, min_rem, _ = min(cooldown_checks, key=lambda item: item[1])
                    if why_stop := _wait_cooldown(soonest_spec, min_rem, "all providers are in cooldown", before + 1):
                        return finish(0, _stop_msg(why_stop))

                lease = None
                try:
                    lease, cycle_gpu, gpu_mode, gpu_stop = _acquire_cycle_gpu(
                        thread, mode, specs, before, gpu_spec, pool_count, gpu_pool_obj, gpu_wait,
                        is_static_gpu, stop_file, hours_deadline, lock, _lock_meta, say,
                    )
                    if gpu_stop is not None:
                        return finish(0, _stop_msg(gpu_stop))

                    if unclosed == 0 and snap_taken_for_cycle != before:
                        snap = take_snapshot(thread, report=report, cache_text=True)
                        save_snapshot(thread, snap)
                        snap_taken_for_cycle = before
                        if mode == "cleanup":
                            ensure_cleanup_baseline(thread, snap)

                    outcome = _attempt_cycle_specs(
                        thread, config, specs, mode, before, cycle_gpu, gpu_mode, unclosed,
                        timeout, stop_file, hours_deadline, lock, _lock_meta, _stop_msg, say, state,
                    )
                finally:
                    if lease is not None:
                        lease.release()

                if outcome["closed"]:
                    unclosed = 0
                    closed_in_run += 1
                if outcome["stop"] is not None:
                    return finish(*outcome["stop"])

                if not outcome["closed"] and not outcome["non_rl_unclosed"] and outcome["cooled_specs"]:
                    # Every available provider was in cooldown or rate-limited (remaining fallbacks were
                    # unavailable). Wait without holding a GPU or burning attempts/unclosed strikes.
                    active_rem = [
                        (s, r) for s in outcome["cooled_specs"]
                        if (r := _agents.cooldown_remaining(s.provider)[0]) > 0
                    ]
                    if active_rem:
                        soonest_spec, min_rem = min(active_rem, key=lambda item: item[1])
                        if why_stop := _wait_cooldown(
                            soonest_spec, min_rem, "all available providers are in cooldown", before + 1,
                        ):
                            return finish(0, _stop_msg(why_stop))
                    elif why_stop := _sleep_interruptible(0.05, stop_file, hours_deadline):
                        return finish(0, _stop_msg(why_stop))
                    continue

                attempts += 1
                if not outcome["closed"]:
                    if outcome["all_unavailable"] and not outcome["skipped_cooldown"]:
                        raise LoomError(outcome["last_unavailable"] or "no configured agent is available")
                    unclosed += 1
                    if unclosed >= 3:
                        return finish(
                            1,
                            "stopped: the agent ended three times without closing a cycle. "
                            "Run `loom brief` yourself to see what it was asked to do.",
                        )
                if args.pause > 0:
                    if why_stop := _sleep_interruptible(args.pause, stop_file, hours_deadline):
                        return finish(0, _stop_msg(why_stop))
            return finish(*_run_exhaustion_summary(closed_in_run, unclosed, args.max_cycles))
    except KeyboardInterrupt:
        return finish(0, "stopped by you.")
    except _StopSignal:
        return finish(0, "stopped: received SIGTERM.")
    except (LoomError, _agents.AgentError, _pool.PoolError) as exc:
        run_exit_code = 2
        run_stop_reason = str(exc)
        raise
    except BaseException as exc:
        run_exit_code = 1
        run_stop_reason = str(exc) or type(exc).__name__
        raise
    finally:
        if write_last_run:
            _record_last_run(
                thread, run_exit_code, run_stop_reason, closed_in_run, attempts,
                state["last_known_cycles_n"], state["last_agent_label"], started,
                state["run_tokens_in"], state["run_tokens_out"],
            )
        if static_lease is not None:
            static_lease.release()
        lock.release()


# ---------------------------------------------------------------------------
# portfolio lifecycle: loom up & loom watch
# ---------------------------------------------------------------------------

def cmd_up(args) -> int:
    _validate_run_args(args)
    if args.max_parallel < 0:
        raise LoomError("--max-parallel must be >= 0")
    if args.gpu is not None:
        parse_gpu_spec(args.gpu)
    if args.gpu_pool is not None:
        _pool.parse_gpu_pool_list(args.gpu_pool)

    roots = discover_threads(args.folders, args.home)
    if not roots:
        print("No threads here to start. Run `loom init NAME` first.")
        return 1

    already_running = 0
    for root in roots:
        try:
            if running_info(Thread(str(root))) is not None:
                already_running += 1
        except LoomError:
            pass

    started = skipped = failed = 0
    for root in roots:
        try:
            thread = Thread(str(root))
            config = thread.config()
            live = running_info(thread)
            sealed = "" if live is not None else thread.seal()
            report = inspect(thread) if (live is None and sealed == "sealed") else None
            cycles = thread.cycles() if report is not None else []
            skip_reason = (
                f"already running: {_format_runner_info(live)}" if live is not None
                else ("CHARTER.md is not sealed" if sealed == "unsealed" else "seal changed") if sealed != "sealed"
                else "already finished" if is_thread_finished(thread, report, cycles)
                else "waiting on researcher" if is_thread_waiting(thread, cycles)
                else f"disk {report['disk']}% full" if (
                    report["disk"] >= report["stop_at"] and not config["resources"].get("auto_clean_scratch")
                )
                else f"max-parallel {args.max_parallel} reached" if (
                    args.max_parallel > 0 and (already_running + started) >= args.max_parallel
                )
                else None
            )
            if skip_reason is not None:
                print(f"{thread.root.name}: skipped ({skip_reason})")
                skipped += 1
                continue

            _stat_stop_file(thread.store / "STOP")
            eff_gpu = args.gpu
            if eff_gpu is None and not parse_gpu_spec(config["resources"].get("gpu", "")):
                if args.gpu_pool is not None:
                    eff_gpu = "pool"
                elif gpus():
                    eff_gpu = "auto"
            thread_args = argparse.Namespace(**{
                **vars(args), "home": str(thread.root), "gpu": eff_gpu, "bg": True, "cmd": list(args.cmd or []),
            })
            role_specs = {role: _resolve_cycle_agents(thread_args, config, role)
                          for role in ("work", "stepback", "cleanup")}
            if any(all(spec.kind == "app" for spec in specs) for specs in role_specs.values()):
                raise LoomError("`--agent app` is interactive and cannot be run via `loom up`")
            gpu_spec, _, _, _ = _resolve_gpu_settings(thread, config, thread_args)

            last_run = load_last_run(thread)
            restart_note = ""
            if is_last_run_failed(last_run, cycles, finished=report["finished"]):
                fail_rc = _safe_int(last_run.get("exit_code"), 1)
                restart_note = f" (restarting after exit {fail_rc})"

            if args.dry_run:
                next_mode = cycle_mode(thread, report)
                print(f"{thread.root.name}: would start (agent {role_specs[next_mode][0].label}, "
                      f"gpu {gpu_spec or 'default'}){restart_note}")
                started += 1
                continue

            rc = _spawn_background(thread, thread_args, note=restart_note)
            if rc == 0:
                started += 1
            else:
                failed += 1
        except (LoomError, _agents.AgentError, _pool.PoolError, OSError) as exc:
            print(f"{root.name}: failed ({exc})")
            failed += 1

    verb = "would start" if args.dry_run else "started"
    print(f"Portfolio: {verb} {started}, skipped {skipped}, failed {failed}.")
    return 1 if failed else 0


_WATCH_STATES = (
    ("running", "running"), ("waiting_gpu", "waiting gpu"), ("cooldown", "cooldown"),
    ("failed", "failed"), ("waiting", "waiting"), ("finished", "finished"),
    ("idle", "idle"), ("error", "error"),
)


def _watch_row(name: str, root: str, state: str, **overrides) -> dict:
    return {
        "name": name, "root": root, "state": state, "running": False,
        "cycle": "-", "cycle_elapsed_seconds": None, "agent": "-", "gpu": "-",
        "cooldown_provider": None, "cooldown_remaining_seconds": None,
        "last_run": None, "summary": "", "asks": [], "alerts": [],
        **overrides,
    }


def watch_snapshot(roots: list[Path]) -> dict:
    """Build structured portfolio snapshot used by both `loom watch` and `loom watch --json`."""
    threads_data: list[dict] = []
    counts = {key: 0 for key, _ in _WATCH_STATES}
    for root in roots:
        try:
            thread = Thread(str(root))
            live = running_info(thread)
            cycles, report = thread.cycles(), inspect(thread)
            state = sections(thread.text(STATE))
            last = cycles[-1] if cycles else None
            last_run = load_last_run(thread)
            alerts = list(report["blocking"] + report["untidy"])
            extra: dict = {"running": live is not None, "last_run": last_run}
            if live:
                status_tag = _live_status_tag(live)
                base_cyc = f"c{live.get('cycle', len(cycles) + 1)}"
                if status_tag == "COOLDOWN":
                    counts["cooldown"] += 1
                    cp = str(live.get("cooldown_provider") or live.get("agent") or "-")
                    cr = _cooldown_remaining_seconds(live)
                    extra.update(
                        cooldown_provider=cp, cooldown_remaining_seconds=cr,
                        agent=f"{cp}({cr}s)" if cr is not None else cp,
                        gpu=str(live.get("gpu") or "-"), cycle=base_cyc,
                    )
                elif status_tag == "WAIT-GPU":
                    counts["waiting_gpu"] += 1
                    extra.update(agent=str(live.get("agent") or "-"), gpu="pool:wait", cycle=base_cyc)
                else:
                    counts["running"] += 1
                    ce = _cycle_elapsed_seconds(live)
                    extra.update(
                        agent=str(live.get("agent") or "-"),
                        gpu=(f"{live['gpu']}[p]" if live.get("gpu") and live.get("gpu_mode") == "pool" else str(live.get("gpu") or "-")),
                        cycle_elapsed_seconds=ce,
                        cycle=f"{base_cyc} ({_format_duration(ce)})" if ce is not None else base_cyc,
                    )
            else:
                ckey = _thread_idle_status(thread, report, cycles, last_run, state)
                status_tag = ckey.upper()
                if ckey == "failed":
                    alerts.append(_failed_run_alert(last_run)[1])
                counts[ckey] += 1
                extra.update(
                    agent=str((last or {}).get("agent") or (last_run or {}).get("agent") or "-"),
                    cycle=f"c{last.get('n', '?')}({last.get('kind', '?')})" if last else "c0",
                )
            note = str(last.get("note") or "") if last else first_line(sections(thread.text(CHARTER)).get("goal"))
            asks = state.get("waiting on the researcher")
            ask_items = [] if blank(asks) else [line.strip(" -*") for line in asks.splitlines() if line.strip(" -*")]
            threads_data.append(_watch_row(
                thread.root.name, str(thread.root), status_tag,
                summary=note, asks=ask_items, alerts=alerts, **extra,
            ))
        except (LoomError, _pool.PoolError, _agents.AgentError, OSError) as exc:
            counts["error"] += 1
            threads_data.append(_watch_row(root.name, str(root), "ERROR", summary=str(exc), alerts=[str(exc)]))

    leases = _pool_leases_for(roots[0] if roots else Path.cwd())
    cooldowns = _agents.active_cooldowns()
    used, free = disk(roots[0]) if roots else (0, 0)
    return {
        "ts": now(),
        "counts": counts,
        "threads": threads_data,
        "gpu_pool": leases,
        "cooldowns": cooldowns,
        "disk": {"used_pct": used, "free_bytes": free},
        "gpus": gpus(),
    }


def render_watch(roots: list[Path], snap: dict | None = None) -> str:
    snap = watch_snapshot(roots) if snap is None else snap
    counts = snap["counts"]
    summary_parts = [f"{len(roots)} threads", *(f"{counts[k]} {lbl}" for k, lbl in _WATCH_STATES if counts.get(k))]
    out = [f"Loom watch · {snap['ts']} · " + ", ".join(summary_parts), ""]
    out.append(f"  {'THREAD':<18} {'STATE':<9} {'CYCLE':<13} {'AGENT':<16} {'GPU':<9} SUMMARY")
    asks_lines: list[str] = []
    alerts: list[str] = []
    for item in snap["threads"]:
        name_col = flat(item["name"])
        out.append(
            f"  {name_col:<18} {item['state']:<9} {item['cycle']:<13} "
            f"{clip(flat(item['agent']), 16):<16} {item['gpu']:<9} {clip(flat(item['summary']), 58)}"
        )
        asks_lines.extend(f"  {name_col}: {clip(flat(ask), 90)}" for ask in item["asks"])
        alerts.extend(f"  {name_col}: {clip(flat(prob), 95)}" for prob in item["alerts"])

    leases = snap["gpu_pool"]
    if leases:
        parts = [
            f"GPU {gid}: {holder.get('thread', '?')} (c{holder.get('cycle', '?')}"
            + (", static" if holder.get("mode") == "static" else "") + ")"
            if holder else f"GPU {gid}: free"
            for gid, holder in leases.items()
        ]
        out += ["", "GPU pool: " + " | ".join(parts)]

    cooldowns = snap["cooldowns"]
    if cooldowns:
        parts = [
            f"{prov} ({int(math.ceil(info['remaining']))}s left"
            + (f": {clip(info['reason'], 40)}" if info.get("reason") else "") + ")"
            for prov, info in sorted(cooldowns.items())
        ]
        out += ["", "Cooldowns: " + " | ".join(parts)]

    if asks_lines:
        out += ["", "Waiting on the researcher:", *asks_lines]
    if alerts:
        out += ["", "Alerts:", *alerts]

    if roots:
        out += ["", f"Disk {snap['disk']['used_pct']}% full, {human(snap['disk']['free_bytes'])} free.",
                *gpu_lines(snap["gpus"])]
    return "\n".join(out) + "\n"


def _stdout_is_ansi_tty() -> bool:
    try:
        return bool(sys.stdout.isatty()) and os.environ.get("TERM", "").strip().lower() != "dumb"
    except (AttributeError, OSError, ValueError):
        return False


def cmd_watch(args) -> int:
    if not math.isfinite(args.interval) or args.interval <= 0:
        raise LoomError("--interval must be > 0")
    try:
        with _sigterm_guard():
            while True:
                roots = discover_threads(args.folders, args.home)
                if not roots:
                    print("No threads here. A thread is a folder with a CHARTER.md; `loom init NAME` makes one.")
                    return 1
                snap = watch_snapshot(roots)
                still_running = any(t["running"] for t in snap["threads"])
                if args.json:
                    print(json.dumps(snap, indent=2, ensure_ascii=False), flush=True)
                else:
                    frame = render_watch(roots, snap=snap)
                    if not args.once and still_running and _stdout_is_ansi_tty():
                        sys.stdout.write("\x1b[2J\x1b[H")
                    sys.stdout.write(frame)
                    sys.stdout.flush()
                if args.once or not still_running:
                    return 0
                time.sleep(args.interval)
    except (KeyboardInterrupt, _StopSignal):
        return 0


def start_thread(root: Path) -> list[str]:
    if root.is_symlink():
        raise LoomError(f"{root} must not be a symlink")
    if root.exists() and not root.is_dir():
        raise LoomError(f"not a directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    files_spec = ((CHARTER, CHARTER_TEMPLATE), (STATE, STATE_TEMPLATE), (CONFIG, CONFIG_TEMPLATE))
    dirs_spec = (DEFAULTS["resources"]["scratch"], STORE)
    for guarded in (CHARTER, STATE, CONFIG, *dirs_spec):
        if (root / guarded).is_symlink():
            raise LoomError(f"{root / guarded} must not be a symlink")
    for name, _body in files_spec:
        path = root / name
        if path.exists() and not path.is_file():
            raise LoomError(f"{path} must be a regular file")
    for dirname in dirs_spec:
        sub = root / dirname
        if sub.exists() and not sub.is_dir():
            raise LoomError(f"{sub} must be a directory")
    made = []
    create_flags = (
        os.O_WRONLY | os.O_CREAT | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    )
    for name, body in files_spec:
        path = root / name
        if not path.exists():
            fd = os.open(str(path), create_flags, 0o666)
            try:
                os.set_inheritable(fd, False)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fd = -1
                    fh.write(body)
            except BaseException:
                if fd >= 0:
                    os.close(fd)
                raise
            made.append(name)
    for dirname in dirs_spec:
        (root / dirname).mkdir(exist_ok=True)
    return made


def cmd_init(args) -> int:
    raw = Path(args.folder or args.home or ".").expanduser()
    if raw.is_symlink():
        raise LoomError(f"{raw} must not be a symlink")
    root = raw.resolve()
    made = start_thread(root)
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
                                       "folder above with a CHARTER.md)")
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

    command = sub.add_parser("check", parents=[home_parent],
                             help="the seal, the budget and the disk; exit 1 if any is broken")
    command.add_argument("--verify", action="store_true",
                         help="also run sealed cycle.verify_cmd without modifying .loom/ state")
    command.add_argument("--json", action="store_true",
                         help="emit machine-readable JSON")
    command.set_defaults(func=cmd_check)
    command = sub.add_parser("status", parents=[home_parent],
                             help="disk, GPU, CPU, ready agents, and largest folders")
    command.add_argument("--json", action="store_true",
                         help="emit machine-readable JSON")
    command.set_defaults(func=cmd_status)

    command = sub.add_parser("threads", parents=[home_parent], help="one short block per thread")
    command.add_argument("folders", nargs="*", help="threads, or folders that contain threads")
    command.set_defaults(func=cmd_threads)

    command = sub.add_parser("stop", parents=[home_parent], help="stop one or more running threads cleanly")
    command.add_argument("--force", action="store_true",
                         help="also send SIGTERM to a currently running runner process")
    command.add_argument("folders", nargs="*", help="threads, or folders that contain threads")
    command.set_defaults(func=cmd_stop)

    def _add_run_args(cmd, *, is_up: bool = False) -> None:
        cmd.add_argument("--agent", metavar="SPEC",
                         help="agent spec override for started threads" if is_up else
                              "preset, model@provider, alias, or comma-separated fallback list "
                              "(claude, codex, agy, grok, dsh, deepseek, xai, openai, gemini, "
                              "anthropic, api, app)")
        cmd.add_argument("--stepback-agent", metavar="SPEC",
                         help="agent override for step-back cycles")
        cmd.add_argument("--cleanup-agent", metavar="SPEC",
                         help="agent override for clean-up cycles")
        cmd.add_argument("--gpu", metavar="IDS",
                         help="pin GPU(s) (0, 0,1, none) or lease dynamically (auto, pool, pool:2)")
        cmd.add_argument("--gpu-pool", metavar="IDS",
                         help="candidate GPU IDs for dynamic pool leasing (e.g. 0,1,2,3)")
        cmd.add_argument("--gpu-wait", type=float, metavar="S",
                         help="max seconds to wait for a free pooled GPU (0 = wait)")
        cmd.add_argument("--max-cycles", type=int, default=20, metavar="N",
                         help="stop after N cycles (default 20)")
        cmd.add_argument("--hours", type=float, metavar="H", help="stop after H hours")
        cmd.add_argument("--pause", type=float, default=5, metavar="S",
                         help="seconds between cycles (default 5)")
        cmd.add_argument("--timeout", type=float, metavar="S",
                         help="max seconds per cycle attempt (default from loom.toml; 0 = unlimited)")

    command = sub.add_parser("run", parents=[home_parent],
                             help="run cycle after cycle with any agent, API, or app")
    _add_run_args(command)
    command.add_argument("--bg", action="store_true",
                         help="run in the background and log output to .loom/run.log")
    command.add_argument("--dry-run", action="store_true",
                         help="print resolved pre-flight plan (mode, agents, GPUs, blockers) without running")
    command.add_argument("cmd", nargs=argparse.REMAINDER,
                         help="optional raw command after -- (prompt is added as the last "
                              "argument, or replaces {prompt})")
    command.set_defaults(func=cmd_run)

    command = sub.add_parser("up", parents=[home_parent],
                             help="start all runnable threads in the background")
    _add_run_args(command, is_up=True)
    command.add_argument("--max-parallel", type=int, default=0, metavar="K",
                         help="max concurrently running threads across portfolio (0 = unlimited)")
    command.add_argument("--dry-run", action="store_true",
                         help="show which threads would start or be skipped without launching")
    command.add_argument("folders", nargs="*", help="threads, or folders that contain threads")
    command.set_defaults(func=cmd_up, cmd=[])

    command = sub.add_parser("watch", parents=[home_parent],
                             help="live portfolio dashboard: threads, GPU pool leases, cooldowns")
    command.add_argument("--interval", type=float, default=2.0, metavar="S",
                         help="refresh interval in seconds (default 2)")
    command.add_argument("--once", action="store_true", help="render one snapshot and exit")
    command.add_argument("--json", action="store_true", help="emit machine-readable JSON snapshot")
    command.add_argument("folders", nargs="*", help="threads, or folders that contain threads")
    command.set_defaults(func=cmd_watch)

    _hooks.register(sub, parents=[home_parent])
    if _ops is not None:
        _ops.register(sub, parents=[home_parent], core=_self_module())

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    up_cmd: list[str] | None = None
    # Allow `loom up [FOLDERS ...] [OPTIONS] -- <cmd>` cleanly alongside positional folders.
    idx = 0
    while idx < len(raw_argv):
        tok = raw_argv[idx]
        if tok == "--home":
            idx += 2
            continue
        if tok.startswith("--home=") or tok in ("-h", "--help", "--version"):
            idx += 1
            continue
        if tok == "up" and "--" in raw_argv[idx + 1:]:
            dash_pos = raw_argv.index("--", idx + 1)
            up_cmd = ["--", *raw_argv[dash_pos + 1:]]
            raw_argv = raw_argv[:dash_pos]
        break

    args = parser.parse_args(raw_argv)
    if up_cmd is not None:
        args.cmd = up_cmd
    caught_errors = (LoomError, _agents.AgentError, _pool.PoolError, _hooks.HookError)
    if _ops is not None:
        caught_errors = (*caught_errors, _ops.OpsError)
    try:
        return args.func(args)
    except caught_errors as exc:
        print(f"loom: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
