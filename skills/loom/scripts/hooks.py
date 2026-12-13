#!/usr/bin/env python3
"""Native interactive lifecycle hooks for Loom (Claude Code PreToolUse, Stop, SessionStart).

Standard library only, Python 3.11+. Enforces the same core invariants in
interactive Claude Code App/CLI sessions as headless `loom run`:
  - PreToolUse: blocks direct edits/writes/deletes to sealed CHARTER.md,
    sealed loom.toml, and .loom/ state; enforces stepback no-code and
    over-budget cleanup guards.
  - Stop: reminds the agent to update STATE.md and close the cycle with
    `loom done` when code changed or budget checks fail (with a strict
    `stop_hook_active` guard so it can never loop).
  - SessionStart: records per-session baseline in `.loom/hook_session.json`
    and prints the current cycle brief.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shlex
import sys
import threading
from pathlib import Path

MAX_HOOK_SESSIONS = 16

HOOK_MARKER = "scripts/hooks.py"
FILE_WRITE_TOOLS = {
    "edit",
    "write",
    "multiedit",
    "notebookedit",
    "write_file",
    "edit_file",
    "replace_file_content",
    "multi_replace_file_content",
}
SHELL_TOOLS = {"bash", "run_shell", "run_command"}
PROTECTED_SEALED = {"charter.md", "loom.toml"}

MUTATING_CMDS = {"rm", "mv", "cp", "tee", "truncate", "chmod", "chown", "touch", "unlink", "ln", "install"}
DESTRUCTIVE_DIR_CMDS = {"rm", "mv", "unlink"}
INLINE_WRITE_RE = re.compile(
    r"(?:write_text|write_bytes|unlink|rmtree|os\.remove|os\.replace|shutil\.move|"
    r"open\s*\([^)]*,\s*['\"][wax+])",
    re.IGNORECASE,
)


class HookError(Exception):
    pass


def _find_thread_root(start: Path) -> Path | None:
    here = start.expanduser().resolve()
    for folder in (here, *here.parents):
        if (folder / "CHARTER.md").is_file():
            return folder
    return None


def _same_inode_as_sealed(target: Path, root: Path) -> str | None:
    try:
        target_st = target.stat()
    except OSError:
        return None
    target_key = (target_st.st_dev, target_st.st_ino)
    for sealed_name in ("CHARTER.md", "loom.toml"):
        try:
            sealed_st = (root / sealed_name).stat()
        except OSError:
            continue
        if target_key == (sealed_st.st_dev, sealed_st.st_ino):
            return sealed_name
    return None


def _protected_reason(
    target_raw: str, cwd: Path, root: Path, is_sealed: bool, *, protect_root: bool = False,
) -> str | None:
    raw = target_raw.strip().strip("'\"")
    if not raw or raw.startswith("-"):
        return None
    try:
        candidate = Path(raw).expanduser()
        target = (candidate if candidate.is_absolute() else cwd / candidate).resolve()
    except OSError:
        return None
    if protect_root and (target == root or root.is_relative_to(target)):
        return "Loom guard: cannot remove or move the thread root directory."
    if is_sealed and target.exists():
        matched = _same_inode_as_sealed(target, root)
        if matched is not None:
            return (
                f"Loom guard: {raw} points to sealed {matched}. Only the researcher edits "
                "CHARTER.md or loom.toml (and then runs `loom seal`)."
            )
    if not target.is_relative_to(root):
        return None
    rel = target.relative_to(root).as_posix()
    parts_lower = [part.lower() for part in Path(rel).parts]
    if parts_lower and parts_lower[0] == ".loom":
        return f"Loom guard: {rel} is managed by Loom and cannot be edited directly."
    if is_sealed and (rel.lower() in PROTECTED_SEALED or Path(rel).name.lower() == "charter.md"):
        return (
            f"Loom guard: {rel} is sealed. Only the researcher edits CHARTER.md or "
            "loom.toml (and then runs `loom seal`)."
        )
    return None


def _is_loom_cli_segment(tokens: list[str]) -> bool:
    if not tokens:
        return False
    first = Path(tokens[0]).name.lower()
    if first == "loom":
        return True
    if first.startswith("python") and len(tokens) >= 2:
        script = Path(tokens[1]).name.lower()
        if script in ("loom.py", "hooks.py"):
            return True
    return False


def _split_shell_segments(command: str) -> list[str]:
    """Split a shell command on unquoted &&, ||, ;, or newline."""
    segments: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if quote == "'":
            buf.append(ch)
            if ch == "'":
                quote = None
            i += 1
        elif quote == '"':
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(command[i + 1])
                i += 2
            else:
                if ch == '"':
                    quote = None
                i += 1
        else:
            if ch == "\\" and i + 1 < n:
                buf.append(ch)
                buf.append(command[i + 1])
                i += 2
            elif ch in ("'", '"'):
                quote = ch
                buf.append(ch)
                i += 1
            elif command[i:i + 2] in ("&&", "||"):
                segments.append("".join(buf))
                buf = []
                i += 2
            elif ch in (";", "\n"):
                segments.append("".join(buf))
                buf = []
                i += 1
            else:
                buf.append(ch)
                i += 1
    if buf:
        segments.append("".join(buf))
    return segments


def _split_pipeline(segment: str) -> list[str]:
    """Split a shell segment on unquoted single `|` (preserving `>|` clobber redirects)."""
    stages: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if quote == "'":
            buf.append(ch)
            if ch == "'":
                quote = None
            i += 1
        elif quote == '"':
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(segment[i + 1])
                i += 2
            else:
                if ch == '"':
                    quote = None
                i += 1
        else:
            if ch == "\\" and i + 1 < n:
                buf.append(ch)
                buf.append(segment[i + 1])
                i += 2
            elif ch in ("'", '"'):
                quote = ch
                buf.append(ch)
                i += 1
            elif ch == "|" and (i == 0 or segment[i - 1] != ">"):
                stages.append("".join(buf))
                buf = []
                i += 1
            else:
                buf.append(ch)
                i += 1
    if buf:
        stages.append("".join(buf))
    return stages


def _extract_redirect_targets(segment: str) -> list[str]:
    """Extract unquoted shell output-redirection targets while honoring quoted paths and strings."""
    targets: list[str] = []
    quote: str | None = None
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if quote == "'":
            if ch == "'":
                quote = None
            i += 1
            continue
        if quote == '"':
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                quote = None
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        op = ""
        if segment[i:i + 3] == "&>>":
            op = "&>>"
            i += 3
        elif segment[i:i + 2] in (">>", ">|", "<>", "&>", ">&"):
            op = segment[i:i + 2]
            i += 2
        elif ch == ">":
            op = ">"
            i += 1
        else:
            i += 1
            continue
        while i < n and segment[i] in (" ", "\t"):
            i += 1
        word_chars: list[str] = []
        wquote: str | None = None
        while i < n:
            wch = segment[i]
            if wquote == "'":
                if wch == "'":
                    wquote = None
                else:
                    word_chars.append(wch)
                i += 1
            elif wquote == '"':
                if wch == "\\" and i + 1 < n:
                    word_chars.append(segment[i + 1])
                    i += 2
                elif wch == '"':
                    wquote = None
                    i += 1
                else:
                    word_chars.append(wch)
                    i += 1
            else:
                if wch in (" ", "\t", "\r", "\n", ";", "|", "&", "<", ">", "(", ")"):
                    break
                if wch == "\\" and i + 1 < n:
                    word_chars.append(segment[i + 1])
                    i += 2
                elif wch in ("'", '"'):
                    wquote = wch
                    i += 1
                else:
                    word_chars.append(wch)
                    i += 1
        word = "".join(word_chars)
        if not word:
            continue
        if op == ">&" and (word == "-" or word.isdigit()):
            continue
        targets.append(word)
    return targets


def _bash_protected_reason(command: str, cwd: Path, root: Path, is_sealed: bool) -> str | None:
    if not command.strip():
        return None
    cur_cwd = cwd
    segments = _split_shell_segments(command)
    for seg_idx, segment in enumerate(segments):
        seg = segment.strip()
        if not seg:
            continue
        # 1. Check unquoted shell redirections (including quoted targets and spaceless redirects).
        for target in _extract_redirect_targets(seg):
            reason = _protected_reason(target, cur_cwd, root, is_sealed)
            if reason:
                return reason
        # 2. Split pipeline stages and check mutating commands.
        stages = _split_pipeline(seg)
        for stage in stages:
            stage = stage.strip()
            if not stage:
                continue
            try:
                tokens = shlex.split(stage)
            except ValueError:
                tokens = stage.split()
            while tokens and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tokens[0]):
                tokens = tokens[1:]
            if not tokens or _is_loom_cli_segment(tokens):
                continue
            cmd_name = Path(tokens[0]).name.lower()
            args = tokens[1:]
            if cmd_name == "cd" and len(stages) == 1:
                dest_arg = next((a for a in args if not a.startswith("-")), "")
                if not dest_arg:
                    cur_cwd = Path.home().resolve()
                elif dest_arg != "-":
                    try:
                        cand = Path(dest_arg).expanduser()
                        cur_cwd = (cand if cand.is_absolute() else cur_cwd / cand).resolve()
                    except OSError:
                        pass
                continue
            if cmd_name in MUTATING_CMDS:
                check_args = args
                if cmd_name == "cp":
                    if any(a == "-t" or a.startswith("--target-directory") for a in args):
                        check_args = [
                            a.split("=", 1)[1] if a.startswith("--target-directory=") else a
                            for a in args
                        ]
                    else:
                        non_flags = [a for a in args if not a.startswith("-")]
                        check_args = non_flags[-1:] if non_flags else []
                protect_root = cmd_name in DESTRUCTIVE_DIR_CMDS
                for arg in check_args:
                    reason = _protected_reason(arg, cur_cwd, root, is_sealed, protect_root=protect_root)
                    if reason:
                        return reason
            elif cmd_name in ("sed", "perl") and any(
                a == "-i" or a.startswith("-i") for a in args
            ):
                for arg in args:
                    reason = _protected_reason(arg, cur_cwd, root, is_sealed)
                    if reason:
                        return reason
            elif cmd_name == "dd":
                for arg in args:
                    if arg.startswith("of="):
                        reason = _protected_reason(arg[3:], cur_cwd, root, is_sealed)
                        if reason:
                            return reason
            elif cmd_name.startswith("python"):
                code_str = ""
                if "-c" in args:
                    idx = args.index("-c")
                    code_str = args[idx + 1] if idx + 1 < len(args) else ""
                elif "<<" in stage:
                    code_str = "\n".join(segments[seg_idx + 1:])
                if code_str and INLINE_WRITE_RE.search(code_str):
                    for literal in re.findall(r"['\"]([^'\"]+)['\"]", code_str):
                        reason = _protected_reason(literal, cur_cwd, root, is_sealed)
                        if reason:
                            return reason
    return None


def _extract_file_targets(tool_input: dict) -> list[str]:
    targets: list[str] = []
    for key in ("file_path", "notebook_path", "path", "target_file", "TargetFile"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            targets.append(val.strip())
    edits = tool_input.get("edits")
    if isinstance(edits, list):
        for item in edits:
            if isinstance(item, dict):
                for key in ("file_path", "path", "target_file", "TargetFile"):
                    val = item.get(key)
                    if isinstance(val, str) and val.strip() and val.strip() not in targets:
                        targets.append(val.strip())
    return targets


def _load_loom_module():
    path = Path(__file__).resolve().parent / "loom.py"
    existing = sys.modules.get("_loom_core_for_hooks")
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location("_loom_core_for_hooks", path)
    if spec is None or spec.loader is None:
        raise HookError(f"missing loom.py beside hooks.py: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _open_hook_lock(store: Path):
    lock_path = store / "hook_session.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(lock_path), flags, 0o666)
    try:
        os.set_inheritable(fd, False)
        return os.fdopen(fd, "r+", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise


def _load_hook_sessions(store: Path) -> dict:
    path = store / "hook_session.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _trim_hook_sessions(sessions: dict, max_entries: int = MAX_HOOK_SESSIONS) -> dict:
    if len(sessions) <= max_entries:
        return sessions
    keys = list(sessions.keys())[-max_entries:]
    return {k: sessions[k] for k in keys}


def _save_hook_sessions(store: Path, sessions: dict) -> None:
    _atomic_write_json(store / "hook_session.json", _trim_hook_sessions(sessions))


def _code_hashes(loom, thread) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in thread.files():
        if loom.is_code_file(thread.root, rel):
            full = thread.root / rel
            try:
                hashes[rel.as_posix()] = hashlib.sha256(full.read_bytes()).hexdigest()
            except OSError:
                hashes[rel.as_posix()] = "unreadable"
    return hashes


def _ensure_session_baseline(loom, thread, session_id: str, overwrite: bool = False) -> dict:
    with _open_hook_lock(thread.store) as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            sessions = _load_hook_sessions(thread.store)
            changed = False
            if overwrite or session_id not in sessions:
                sessions.pop(session_id, None)
                sessions[session_id] = {
                    "cycles": len(thread.cycles()),
                    "code_hashes": _code_hashes(loom, thread),
                }
                changed = True
            else:
                last_key = next(reversed(sessions))
                if last_key != session_id:
                    entry = sessions.pop(session_id)
                    sessions[session_id] = entry
                    changed = True
            if len(sessions) > MAX_HOOK_SESSIONS:
                sessions = _trim_hook_sessions(sessions)
                changed = True
            if changed:
                _save_hook_sessions(thread.store, sessions)
            return sessions[session_id]
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _deny_json(reason: str) -> str:
    return json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }, ensure_ascii=False)


def _block_json(reason: str) -> str:
    return json.dumps({"decision": "block", "reason": reason}, ensure_ascii=False)


def handle_pre_tool_use(payload: dict) -> tuple[int, str]:
    """Return (exit_code, stdout_json_or_empty) for a Claude Code PreToolUse event."""
    raw_cwd = payload.get("cwd") or os.getcwd()
    cwd = Path(str(raw_cwd)).expanduser().resolve()
    root = _find_thread_root(cwd)
    if root is None:
        return 0, ""
    is_sealed = (root / ".loom" / "seal.json").is_file()
    tool_name = str(payload.get("tool_name") or "").strip().lower()
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return 0, ""

    if tool_name in FILE_WRITE_TOOLS:
        targets = _extract_file_targets(tool_input)
        for raw_target in targets:
            reason = _protected_reason(raw_target, cwd, root, is_sealed)
            if reason:
                return 0, _deny_json(reason)
        if not is_sealed:
            return 0, ""
        # Enforce Layer 1-2 cycle-mode guards (seal integrity, disk stop, stepback, cleanup).
        try:
            loom = _load_loom_module()
            thread = loom.Thread(str(root))
            session_id = str(payload.get("session_id") or "").strip() or "default"
            _ensure_session_baseline(loom, thread, session_id, overwrite=False)
            report = loom.inspect(thread)
            mode = loom.cycle_mode(thread, report)
            config = thread.config()
            scratch_name = config["resources"]["scratch"]
        except Exception:
            return 0, ""

        if report["sealed"] == "changed":
            return 0, _deny_json(report["blocking"][0])
        if report["disk"] >= report["stop_at"]:
            return 0, _deny_json(
                f"Loom guard: disk is {report['disk']}% full (stop mark {report['stop_at']}%). "
                "Free disk space before writing files."
            )

        ignored_dirs = loom._normalized_ignores(config)
        for raw_target in targets:
            try:
                cand = Path(raw_target).expanduser()
                target = (cand if cand.is_absolute() else cwd / cand).resolve()
            except OSError:
                continue
            if not target.is_relative_to(root):
                continue
            rel = target.relative_to(root)
            rel_posix = rel.as_posix()
            if rel_posix.lower() == "state.md":
                continue
            if rel.parts and (
                rel.parts[0] == scratch_name
                or any(Path(*rel.parts[:i]).as_posix() in ignored_dirs for i in range(1, len(rel.parts) + 1))
            ):
                continue
            if mode == "stepback" and loom.is_code_file(root, rel):
                return 0, _deny_json(
                    f"Loom guard: this cycle is a step back ({loom.step_back_due(thread)}). "
                    f"No code edits allowed ({rel_posix}); update STATE.md and run `loom done stepback`."
                )
            if mode == "cleanup" and report["budget_problems"] and not target.exists():
                return 0, _deny_json(
                    f"Loom guard: project is over budget ({report['budget_problems'][0]}). "
                    f"Delete or merge files instead of creating {rel_posix}."
                )
        return 0, ""

    if tool_name in SHELL_TOOLS:
        command = str(tool_input.get("command") or "")
        reason = _bash_protected_reason(command, cwd, root, is_sealed)
        if reason:
            return 0, _deny_json(reason)
        if is_sealed:
            try:
                loom = _load_loom_module()
                thread = loom.Thread(str(root))
                session_id = str(payload.get("session_id") or "").strip() or "default"
                _ensure_session_baseline(loom, thread, session_id, overwrite=False)
            except Exception:
                pass
        return 0, ""

    return 0, ""


def handle_stop(payload: dict) -> tuple[int, str]:
    """Return (exit_code, stdout_json_or_empty) for a Claude Code Stop event."""
    if payload.get("stop_hook_active"):
        return 0, ""
    raw_cwd = payload.get("cwd") or os.getcwd()
    cwd = Path(str(raw_cwd)).expanduser().resolve()
    root = _find_thread_root(cwd)
    if root is None:
        return 0, ""

    try:
        loom = _load_loom_module()
        thread = loom.Thread(str(root))
        sealed_state = thread.seal()
    except Exception:
        return 0, ""

    if sealed_state == "unsealed":
        return 0, ""

    try:
        report = loom.inspect(thread)
    except Exception as exc:
        if sealed_state == "changed":
            return 0, _block_json(
                "Loom reminder: CHARTER.md or loom.toml changed after it was sealed "
                f"({exc}). Put the change back, or the researcher runs `loom seal`."
            )
        return 0, ""

    reasons: list[str] = []
    if report["sealed"] == "changed":
        reasons.append(report["blocking"][0])
    if report["untidy"]:
        reasons.append("; ".join(report["untidy"][:2]))
    if report["next_problem"] and not report["finished"]:
        reasons.append(report["next_problem"])

    raw_session_id = str(payload.get("session_id") or "").strip()
    has_session_id = bool(raw_session_id)
    session_id = raw_session_id or "default"
    sessions = _load_hook_sessions(thread.store)
    cur_cycles = len(thread.cycles())
    if has_session_id and session_id not in sessions:
        # Pure read-only Q&A session (neither SessionStart nor any mutating PreToolUse fired):
        # avoid false-blocking on pre-existing unclosed edits.
        pass
    elif session_id in sessions and cur_cycles == sessions[session_id].get("cycles"):
        entry = sessions[session_id]
        prev_hashes = entry.get("code_hashes") or {}
        cur_hashes = _code_hashes(loom, thread)
        changed = sorted(
            p for p in set(prev_hashes) | set(cur_hashes)
            if prev_hashes.get(p) != cur_hashes.get(p)
        )
        if changed:
            sample = ", ".join(changed[:4]) + ("..." if len(changed) > 4 else "")
            reasons.append(f"unclosed code changes in this session ({sample})")
    else:
        prev = loom.load_snapshot(thread)
        if prev is not None:
            cur = loom.take_snapshot(thread, report=report)
            diff = loom.diff_snapshots(prev, cur, thread=thread)
            if diff["code_changed_paths"]:
                sample = ", ".join(diff["code_changed_paths"][:4]) + (
                    "..." if len(diff["code_changed_paths"]) > 4 else ""
                )
                reasons.append(f"unclosed code changes since last cycle ({sample})")

    if not reasons:
        return 0, ""

    msg = (
        "Loom reminder: " + " | ".join(reasons) + ". "
        "Update STATE.md and close the cycle with `loom done KIND \"one sentence\"` "
        "(or resolve check issues) before stopping."
    )
    return 0, _block_json(msg)


def handle_session_start(payload: dict) -> tuple[int, str]:
    """Record per-session baseline and return concise cycle brief context."""
    raw_cwd = payload.get("cwd") or os.getcwd()
    cwd = Path(str(raw_cwd)).expanduser().resolve()
    root = _find_thread_root(cwd)
    if root is None:
        return 0, ""
    try:
        loom = _load_loom_module()
        thread = loom.Thread(str(root))
        session_id = str(payload.get("session_id") or "").strip() or "default"
        _ensure_session_baseline(loom, thread, session_id, overwrite=True)
        return 0, loom.render_brief(thread)
    except Exception:
        return 0, ""


# ---------------------------------------------------------------------------
# Claude Code settings.json generation & non-destructive installer
# ---------------------------------------------------------------------------

def hooks_script_path() -> Path:
    return Path(__file__).resolve()


def build_claude_hooks(script_path: Path | None = None) -> dict:
    script = (script_path or hooks_script_path()).resolve()
    py = shlex.quote(sys.executable)
    target = shlex.quote(str(script))
    return {
        "PreToolUse": [
            {
                "matcher": "Edit|Write|MultiEdit|NotebookEdit|Bash",
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{py} {target} pre-tool-use",
                    }
                ],
            }
        ],
        "Stop": [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{py} {target} stop",
                    }
                ],
            }
        ],
    }


def _is_loom_hook_entry(entry: dict) -> bool:
    if not isinstance(entry, dict):
        return False
    hooks = entry.get("hooks")
    if not isinstance(hooks, list):
        return False
    for item in hooks:
        if isinstance(item, dict):
            cmd = str(item.get("command", ""))
            if HOOK_MARKER in cmd or "hooks.py pre-tool" in cmd or "hooks.py stop" in cmd \
                    or "hooks.py session-start" in cmd:
                return True
    return False


def resolve_settings_path(scope: str, explicit: str | None, home: str | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    if scope == "user":
        return Path.home() / ".claude" / "settings.json"
    base = Path(home).expanduser().resolve() if home else Path.cwd().resolve()
    root = _find_thread_root(base) or base
    return root / ".claude" / "settings.json"


def _read_settings(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HookError(f"{path} is not valid JSON: {exc}")
    if not isinstance(data, dict):
        raise HookError(f"{path} must contain a JSON object")
    return data


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def install_claude_hooks(settings_path: Path, script_path: Path | None = None) -> Path:
    data = _read_settings(settings_path)
    existing_hooks = data.get("hooks")
    if existing_hooks is None:
        existing_hooks = {}
    if not isinstance(existing_hooks, dict):
        raise HookError(f"{settings_path}: `hooks` must be a JSON object")

    new_hooks = build_claude_hooks(script_path)
    merged_hooks = dict(existing_hooks)
    for event, entries in new_hooks.items():
        current = merged_hooks.get(event)
        if current is None:
            current = []
        if not isinstance(current, list):
            raise HookError(f"{settings_path}: `hooks.{event}` must be a JSON array")
        preserved = [e for e in current if not _is_loom_hook_entry(e)]
        merged_hooks[event] = preserved + entries

    data["hooks"] = merged_hooks
    _atomic_write_json(settings_path, data)
    return settings_path


def uninstall_claude_hooks(settings_path: Path) -> bool:
    if not settings_path.is_file():
        return False
    data = _read_settings(settings_path)
    existing_hooks = data.get("hooks")
    if not isinstance(existing_hooks, dict):
        return False
    removed = False
    updated_hooks = {}
    for event, current in existing_hooks.items():
        if not isinstance(current, list):
            updated_hooks[event] = current
            continue
        kept = [e for e in current if not _is_loom_hook_entry(e)]
        if len(kept) != len(current):
            removed = True
        if kept:
            updated_hooks[event] = kept
    if not removed:
        return False
    if updated_hooks:
        data["hooks"] = updated_hooks
    else:
        data.pop("hooks", None)
    _atomic_write_json(settings_path, data)
    return True


def hooks_installed(settings_path: Path) -> list[str]:
    if not settings_path.is_file():
        return []
    try:
        data = _read_settings(settings_path)
    except HookError:
        return []
    existing_hooks = data.get("hooks")
    if not isinstance(existing_hooks, dict):
        return []
    found = []
    for event in ("PreToolUse", "Stop"):
        entries = existing_hooks.get(event)
        if isinstance(entries, list) and any(_is_loom_hook_entry(e) for e in entries):
            found.append(event)
    return found


def cmd_hooks(args) -> int:
    action = args.action
    if action == "show":
        snippet = {"hooks": build_claude_hooks()}
        print(json.dumps(snippet, indent=2, ensure_ascii=False))
        return 0
    if action == "install":
        path = resolve_settings_path(args.scope, args.settings, getattr(args, "home", None))
        install_claude_hooks(path)
        print(f"Installed Loom Claude Code hooks (PreToolUse, Stop) in {path}")
        return 0
    if action == "uninstall":
        path = resolve_settings_path(args.scope, args.settings, getattr(args, "home", None))
        removed = uninstall_claude_hooks(path)
        if removed:
            print(f"Removed Loom hooks from {path}")
        else:
            print(f"No Loom hooks found in {path}")
        return 0
    if action == "status":
        if args.settings:
            paths = [("custom", Path(args.settings).expanduser().resolve())]
        else:
            paths = [
                ("project", resolve_settings_path("project", None, getattr(args, "home", None))),
                ("user", resolve_settings_path("user", None, getattr(args, "home", None))),
            ]
        for label, path in paths:
            found = hooks_installed(path)
            state = ", ".join(found) if found else "not installed"
            print(f"{label:<8} {path}: {state}")
        return 0
    if action in ("pre-tool", "pre-tool-use", "stop", "session-start"):
        return _run_hook_from_stdin(action, getattr(args, "home", None))
    raise HookError(f"unknown hooks action: {action}")


def _run_hook_from_stdin(event: str, home: str | None = None) -> int:
    try:
        raw = sys.stdin.read().strip()
        if raw:
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                print("loom hook: malformed JSON on stdin (failing open)", file=sys.stderr)
                return 0
        else:
            payload = {}
        if not isinstance(payload, dict):
            return 0
        if home and "cwd" not in payload:
            payload["cwd"] = home
        if event in ("pre-tool", "pre-tool-use"):
            code, out = handle_pre_tool_use(payload)
        elif event == "stop":
            code, out = handle_stop(payload)
        else:
            code, out = handle_session_start(payload)
        if out:
            print(out)
        return code
    except Exception as exc:
        print(f"loom hook: unexpected error in {event} ({exc}); failing open", file=sys.stderr)
        return 0


def register(sub, parents=None) -> None:
    shared = list(parents or [])
    command = sub.add_parser(
        "hooks",
        aliases=["hook"],
        parents=shared,
        help="show, install, or run interactive lifecycle hooks (Claude Code PreToolUse & Stop)",
    )
    command.add_argument(
        "action",
        nargs="?",
        default="show",
        choices=["show", "install", "uninstall", "status", "pre-tool", "pre-tool-use", "stop", "session-start"],
        help="show JSON template (default), install/uninstall/status in settings.json, or run hook event",
    )
    command.add_argument(
        "--scope",
        choices=["project", "user"],
        default="project",
        help="where to install/uninstall Claude Code hooks (default: project .claude/settings.json)",
    )
    command.add_argument(
        "--settings",
        metavar="FILE",
        help="explicit settings.json path (overrides --scope)",
    )
    command.set_defaults(func=cmd_hooks)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="loom-hooks")
    parser.add_argument("event", choices=["pre-tool", "pre-tool-use", "stop", "session-start"])
    args = parser.parse_args(argv)
    return _run_hook_from_stdin(args.event)


if __name__ == "__main__":
    sys.exit(main())
