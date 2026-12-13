#!/usr/bin/env python3
"""Native interactive lifecycle hooks for Loom (Claude Code, Codex & Antigravity).

Standard library only, Python 3.11+. Enforces the same core invariants in
interactive Claude Code, OpenAI Codex, and Antigravity sessions as headless
`loom run`:
  - PreToolUse: blocks direct edits/writes/deletes/patches to sealed CHARTER.md,
    sealed loom.toml, and .loom/ state; enforces stepback no-code and
    over-budget cleanup guards.
  - Stop: reminds the agent to update STATE.md and close the cycle with
    `loom done` when code changed or budget checks fail (with strict loop
    and non-normal termination guards).
  - SessionStart: records per-session baseline in `.loom/hook_session.json`
    and returns the current cycle brief.
"""
from __future__ import annotations

import argparse
import fcntl
import fnmatch
import hashlib
import importlib.util
import json
import os
import posixpath
import re
import shlex
import sys
import threading
from pathlib import Path

MAX_HOOK_SESSIONS = 16

HOOK_MARKER = "scripts/hooks.py"
ANTIGRAVITY_HOOK_KEY = "loom"
ANTIGRAVITY_PRE_TOOL_MATCHER = (
    "write_to_file|replace_file_content|multi_replace_file_content|"
    "write_file|edit_file|run_command"
)
CODEX_PRE_TOOL_MATCHER = "Bash|apply_patch|Write|Edit|MultiEdit"
VALID_CONFIG_CLIENTS = ("claude", "codex", "antigravity")
VALID_EXEC_CLIENTS = ("auto", "claude", "codex", "antigravity")
ANTIGRAVITY_PAYLOAD_KEYS = frozenset({
    "toolCall",
    "conversationId",
    "continuationActive",
    "terminationReason",
    "workspacePaths",
    "hookEventName",
    "transcriptPath",
    "artifactDirectoryPath",
    "stepIdx",
    "executionNum",
})
FILE_TARGET_KEYS_LOWER = frozenset({
    "path",
    "targetfile",
    "targetfilepath",
    "filepath",
    "file_path",
    "notebook_path",
    "target_file",
})
_LOOM_HOOK_CMD_RE = re.compile(
    r"(?:^|[/\\])hooks\.py['\"]?\s+"
    r"(?:--client(?:=|\s+)(?:auto|claude|codex|antigravity)\s+)?"
    r"(?:pre-tool(?:-use)?|stop|session-start)\b"
)
_APPLY_PATCH_HEADER_RE = re.compile(
    r"^\s*\*\*\*\s+(Update File|Add File|Delete File|Move to)\s*:\s*(.+?)\s*$",
    re.IGNORECASE,
)
APPLY_PATCH_TOOLS = {"apply_patch"}
APPLY_PATCH_TEXT_KEYS_LOWER = frozenset({"patch", "input", "raw", "diff", "content"})
_LOOM_CLI_HOOK_CMD_RE = re.compile(
    r"(?:^|[/\\])loom\.py['\"]?\s+"
    r"(?:--home(?:=|\s+)\S+\s+)?"
    r"hooks?\s+"
)
FILE_WRITE_TOOLS = {
    "edit",
    "write",
    "multiedit",
    "notebookedit",
    "write_file",
    "write_to_file",
    "edit_file",
    "replace_file_content",
    "multi_replace_file_content",
}
SHELL_TOOLS = {"bash", "run_shell", "run_command"}
PROTECTED_SEALED = {"charter.md", "loom.toml"}

MUTATING_CMDS = {"rm", "mv", "cp", "tee", "truncate", "chmod", "chown", "touch", "unlink", "ln", "install"}
DESTRUCTIVE_DIR_CMDS = {"rm", "mv", "unlink"}
_ENV_ASSIGN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*")
_SUDO_VALUE_FLAGS = frozenset({
    "-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-T", "-U",
    "--user", "--group", "--chdir", "--close-from", "--host", "--prompt", "--role", "--type",
})
_GIT_GLOBAL_VALUE_FLAGS = frozenset({
    "-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env",
})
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


def _protected_reason_in_root(
    raw: str, target: Path, root: Path, is_sealed: bool, *, protect_root: bool = False,
) -> str | None:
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


def _find_thread_root_for_target(target: Path) -> Path | None:
    probe = target if target.is_dir() else target.parent
    return _find_thread_root(probe)


def _protected_reason(
    target_raw: str, cwd: Path, root: Path | None, is_sealed: bool, *, protect_root: bool = False,
) -> str | None:
    raw = target_raw.strip().strip("'\"")
    if not raw or raw.startswith("-"):
        return None
    try:
        candidate = Path(raw).expanduser()
        target = (candidate if candidate.is_absolute() else cwd / candidate).resolve()
    except OSError:
        return None
    if root is not None:
        reason = _protected_reason_in_root(raw, target, root, is_sealed, protect_root=protect_root)
        if reason:
            return reason
    other_root = _find_thread_root_for_target(target)
    if other_root is not None and other_root != root:
        other_sealed = (other_root / ".loom" / "seal.json").is_file()
        return _protected_reason_in_root(raw, target, other_root, other_sealed, protect_root=protect_root)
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


def _resolve_dir(raw_dir: str, base_cwd: Path) -> Path:
    try:
        cand = Path(raw_dir).expanduser()
        return (cand if cand.is_absolute() else base_cwd / cand).resolve()
    except OSError:
        return base_cwd


def _unwrap_shell_wrappers(tokens: list[str], cwd: Path) -> tuple[list[str], Path]:
    """Strip leading env assignments and wrapper commands (env/command/exec/nice/nohup/timeout/sudo)."""
    toks = list(tokens)
    stage_cwd = cwd
    for _ in range(16):
        while toks and _ENV_ASSIGN_RE.fullmatch(toks[0]):
            toks = toks[1:]
        if not toks:
            return [], stage_cwd
        head = Path(toks[0]).name.lower()
        if head == "env":
            idx = 1
            while idx < len(toks):
                a = toks[idx]
                if a == "--":
                    idx += 1
                    break
                if a in ("-u", "--unset"):
                    idx += 2
                    continue
                if a in ("-S", "--split-string"):
                    if idx + 1 < len(toks):
                        try:
                            split_toks = shlex.split(toks[idx + 1])
                        except ValueError:
                            split_toks = toks[idx + 1].split()
                        toks = split_toks + toks[idx + 2:]
                        idx = 0
                        continue
                    idx += 2
                    continue
                if a.startswith("--split-string="):
                    raw_split = a.split("=", 1)[1]
                    try:
                        split_toks = shlex.split(raw_split)
                    except ValueError:
                        split_toks = raw_split.split()
                    toks = split_toks + toks[idx + 1:]
                    idx = 0
                    continue
                if a in ("-C", "--chdir"):
                    if idx + 1 < len(toks):
                        stage_cwd = _resolve_dir(toks[idx + 1], stage_cwd)
                    idx += 2
                    continue
                if a.startswith("--chdir="):
                    stage_cwd = _resolve_dir(a.split("=", 1)[1], stage_cwd)
                    idx += 1
                    continue
                if a.startswith("-") and not a.startswith("--") and len(a) >= 2:
                    handled = False
                    for pos, ch in enumerate(a[1:]):
                        if ch == "C":
                            rest = a[1 + pos + 1:]
                            if rest:
                                stage_cwd = _resolve_dir(rest, stage_cwd)
                                idx += 1
                            else:
                                if idx + 1 < len(toks):
                                    stage_cwd = _resolve_dir(toks[idx + 1], stage_cwd)
                                idx += 2
                            handled = True
                            break
                        if ch == "S":
                            rest = a[1 + pos + 1:]
                            if rest:
                                raw_split = rest
                                tail = toks[idx + 1:]
                            else:
                                raw_split = toks[idx + 1] if idx + 1 < len(toks) else ""
                                tail = toks[idx + 2:]
                            try:
                                split_toks = shlex.split(raw_split)
                            except ValueError:
                                split_toks = raw_split.split()
                            toks = split_toks + tail
                            idx = 0
                            handled = True
                            break
                        if ch == "u":
                            rest = a[1 + pos + 1:]
                            idx += 1 if rest else 2
                            handled = True
                            break
                    if not handled:
                        idx += 1
                    continue
                if a == "-" or a.startswith("-") or _ENV_ASSIGN_RE.fullmatch(a):
                    idx += 1
                    continue
                break
            toks = toks[idx:]
            continue
        if head == "command":
            idx = 1
            while idx < len(toks):
                a = toks[idx]
                if a == "--":
                    idx += 1
                    break
                if a in ("-v", "-V"):
                    return [], stage_cwd
                if a.startswith("-") and a != "-":
                    if "v" in a[1:] or "V" in a[1:]:
                        return [], stage_cwd
                    idx += 1
                    continue
                break
            toks = toks[idx:]
            continue
        if head == "exec":
            idx = 1
            while idx < len(toks):
                a = toks[idx]
                if a == "--":
                    idx += 1
                    break
                if a == "-a":
                    idx += 2
                    continue
                if a.startswith("-") and a != "-":
                    idx += 1
                    continue
                break
            toks = toks[idx:]
            continue
        if head == "nice":
            idx = 1
            while idx < len(toks):
                a = toks[idx]
                if a == "--":
                    idx += 1
                    break
                if a in ("-n", "--adjustment"):
                    idx += 2
                    continue
                if a.startswith("-") and a != "-":
                    idx += 1
                    continue
                break
            toks = toks[idx:]
            continue
        if head == "nohup":
            idx = 1
            if idx < len(toks) and toks[idx] == "--":
                idx += 1
            toks = toks[idx:]
            continue
        if head == "timeout":
            idx = 1
            while idx < len(toks):
                a = toks[idx]
                if a == "--":
                    idx += 1
                    break
                if a in ("-k", "--kill-after", "-s", "--signal"):
                    idx += 2
                    continue
                if a.startswith("-") and a != "-":
                    idx += 1
                    continue
                break
            if idx < len(toks):
                idx += 1  # skip duration argument
            toks = toks[idx:]
            continue
        if head == "sudo":
            idx = 1
            while idx < len(toks):
                a = toks[idx]
                if a == "--":
                    idx += 1
                    break
                if a in _SUDO_VALUE_FLAGS:
                    if a in ("-D", "--chdir") and idx + 1 < len(toks):
                        stage_cwd = _resolve_dir(toks[idx + 1], stage_cwd)
                    idx += 2
                    continue
                if a.startswith("--chdir="):
                    stage_cwd = _resolve_dir(a.split("=", 1)[1], stage_cwd)
                    idx += 1
                    continue
                if a.startswith("-") and not a.startswith("--") and len(a) >= 2:
                    handled = False
                    for pos, ch in enumerate(a[1:]):
                        if ch in ("D", "u", "g", "C", "h", "p", "r", "t", "T", "U"):
                            rest = a[1 + pos + 1:]
                            if ch == "D":
                                if rest:
                                    stage_cwd = _resolve_dir(rest, stage_cwd)
                                    idx += 1
                                else:
                                    if idx + 1 < len(toks):
                                        stage_cwd = _resolve_dir(toks[idx + 1], stage_cwd)
                                    idx += 2
                            else:
                                idx += 1 if rest else 2
                            handled = True
                            break
                    if not handled:
                        idx += 1
                    continue
                if a.startswith("-") and a != "-":
                    idx += 1
                    continue
                break
            toks = toks[idx:]
            continue
        break
    return toks, stage_cwd


def _is_inplace_edit_cmd(cmd_name: str, args: list[str]) -> bool:
    """Return True if sed/perl/awk is invoked with an in-place file modification flag."""
    if cmd_name in ("sed", "gsed"):
        idx = 0
        while idx < len(args):
            a = args[idx]
            if a == "--":
                break
            if a in ("-e", "-f", "--expression", "--file"):
                idx += 2
                continue
            if a == "--in-place" or a.startswith("--in-place="):
                return True
            if a.startswith("-") and not a.startswith("--") and len(a) >= 2:
                for ch in a[1:]:
                    if ch in ("e", "f"):
                        break
                    if ch == "i":
                        return True
            idx += 1
        return False
    if cmd_name == "perl":
        idx = 0
        while idx < len(args):
            a = args[idx]
            if a == "--":
                break
            if a in ("-e", "-E", "-I", "-F"):
                idx += 2
                continue
            if a.startswith("-") and not a.startswith("--") and len(a) >= 2:
                for ch in a[1:]:
                    if ch in ("e", "E", "I", "M", "m", "F", "d", "D", "x", "0"):
                        break
                    if ch == "i":
                        return True
            idx += 1
        return False
    if cmd_name in ("awk", "gawk", "mawk"):
        def _is_awk_inplace(val: str) -> bool:
            low_v = val.strip().lower()
            return low_v in ("inplace", "inplace.awk") or low_v.endswith(("/inplace", "/inplace.awk"))

        idx = 0
        while idx < len(args):
            a = args[idx]
            if a == "--":
                break
            low = a.lower()
            if low.startswith("-i") and len(a) > 2:
                if _is_awk_inplace(a[2:]):
                    return True
                idx += 1
                continue
            if low.startswith("--include="):
                if _is_awk_inplace(a.split("=", 1)[1]):
                    return True
                idx += 1
                continue
            if low in ("-i", "--include") and idx + 1 < len(args):
                if _is_awk_inplace(args[idx + 1]):
                    return True
                idx += 2
                continue
            idx += 1
        return False
    return False


def _strip_git_pathspec_magic(raw_path: str) -> tuple[str, bool]:
    """Strip git pathspec magic prefixes (`:/`, `:(...)`) and return (clean_path, is_top)."""
    s = raw_path.strip().strip("'\"")
    is_top = False
    while s.startswith(":"):
        if s.startswith(":("):
            end = s.find(")")
            if end == -1:
                break
            magic_parts = [part.strip().lower() for part in s[2:end].split(",")]
            if "top" in magic_parts:
                is_top = True
            s = s[end + 1:]
        elif s.startswith(":/"):
            is_top = True
            s = s[2:]
        else:
            break
    return s, is_top


def _glob_protected_reason(
    pattern: str, bases: list[Path], root: Path | None, is_sealed: bool,
) -> str | None:
    """Block glob patterns (e.g. `CHARTER.*`, `loom.*`, `.loom*`, `*.toml`) matching protected targets."""
    if not any(ch in pattern for ch in "*?["):
        return None
    norm_pat = pattern.replace("\\", "/")
    while norm_pat.startswith("./"):
        norm_pat = norm_pat[2:]
    pat_lower = norm_pat.lower()
    is_abs = norm_pat.startswith("/")
    parent_str = Path(norm_pat).parent.as_posix()
    parent_has_glob = any(ch in parent_str for ch in "*?[")

    seen_pairs: set[tuple[Path, Path]] = set()
    candidates: list[tuple[Path, bool, Path]] = []

    def _add_candidate(c_root: Path, c_sealed: bool, c_base: Path) -> None:
        key = (c_root, c_base)
        if key not in seen_pairs:
            seen_pairs.add(key)
            candidates.append((c_root, c_sealed, c_base))

    for base in bases:
        b_root = _find_thread_root(base)
        if b_root is not None:
            _add_candidate(b_root, (b_root / ".loom" / "seal.json").is_file(), base)
        if parent_str and parent_str != "." and not parent_has_glob:
            p_dir = _resolve_dir(parent_str, base)
            p_root = _find_thread_root(p_dir)
            if p_root is not None:
                _add_candidate(p_root, (p_root / ".loom" / "seal.json").is_file(), base)
    if root is not None:
        for base in (bases or [root]):
            _add_candidate(root, is_sealed, base)

    for cand_root, cand_sealed, base in candidates:
        rel_targets = [".loom", ".loom/seal.json", ".loom/cycles.jsonl"]
        if cand_sealed:
            rel_targets.extend(["charter.md", "loom.toml"])
        abs_root_prefix = cand_root.as_posix().lower().rstrip("/") + "/"
        resolved_abs_pat = ""
        if parent_str and parent_str != "." and not parent_has_glob:
            resolved_abs_pat = (_resolve_dir(parent_str, base) / Path(norm_pat).name).as_posix().lower()
        for rel_name in rel_targets:
            matched = False
            if is_abs:
                abs_target = f"{abs_root_prefix}{rel_name}"
                matched = fnmatch.fnmatchcase(abs_target, pat_lower) or (
                    bool(resolved_abs_pat) and fnmatch.fnmatchcase(abs_target, resolved_abs_pat)
                )
            elif base == cand_root:
                matched = fnmatch.fnmatchcase(rel_name, pat_lower) or (
                    pat_lower.startswith("**/") and fnmatch.fnmatchcase(rel_name, pat_lower[3:])
                )
            elif base.is_relative_to(cand_root):
                sub_prefix = base.relative_to(cand_root).as_posix().lower()
                rel_pat = posixpath.normpath(f"{sub_prefix}/{pat_lower}")
                matched = fnmatch.fnmatchcase(rel_name, rel_pat) or (
                    rel_pat.startswith("**/") and fnmatch.fnmatchcase(rel_name, rel_pat[3:])
                )
            elif cand_root.is_relative_to(base):
                child_prefix = cand_root.relative_to(base).as_posix().lower() + "/"
                child_target = f"{child_prefix}{rel_name}"
                matched = fnmatch.fnmatchcase(child_target, pat_lower) or (
                    pat_lower.startswith("**/") and fnmatch.fnmatchcase(rel_name, pat_lower[3:])
                )
            if not matched and resolved_abs_pat:
                matched = fnmatch.fnmatchcase(f"{abs_root_prefix}{rel_name}", resolved_abs_pat)
            if matched:
                if rel_name.startswith(".loom"):
                    return f"Loom guard: pattern `{pattern}` matches Loom-managed {rel_name}."
                return (
                    f"Loom guard: pattern `{pattern}` matches sealed {rel_name}. "
                    "Only the researcher edits CHARTER.md or loom.toml (and then runs `loom seal`)."
                )
    return None


def _git_path_protected_reason(
    raw_path: str, bases: list[Path], root: Path | None, is_sealed: bool, *, protect_root: bool = True,
) -> str | None:
    clean_path, is_top = _strip_git_pathspec_magic(raw_path)
    if not clean_path:
        if is_top:
            clean_path = "."
        else:
            return None
    resolve_bases = list(bases)
    if is_top:
        for base in list(bases):
            b_root = _find_thread_root(base)
            if b_root is not None and b_root not in resolve_bases:
                resolve_bases.append(b_root)
        if root is not None and root not in resolve_bases:
            resolve_bases.append(root)
    for base in resolve_bases:
        b_root = _find_thread_root(base) or root
        b_sealed = (b_root / ".loom" / "seal.json").is_file() if b_root is not None else is_sealed
        reason = _protected_reason(clean_path, base, b_root, b_sealed, protect_root=protect_root)
        if reason:
            return reason
    return _glob_protected_reason(clean_path, resolve_bases, root, is_sealed)


def _bases_in_sealed_scope(bases: list[Path], root: Path | None, is_sealed: bool) -> bool:
    for base in bases:
        b_root = _find_thread_root(base)
        if b_root is not None and (b_root / ".loom" / "seal.json").is_file():
            return True
        if root is not None and is_sealed and root.is_relative_to(base):
            return True
    return False


def _git_protected_reason(args: list[str], cwd: Path, root: Path | None, is_sealed: bool) -> str | None:
    """Block destructive git commands that remove or overwrite sealed files or .loom/."""
    git_cwd = cwd
    raw_work_trees: list[tuple[str, Path]] = []
    idx = 0
    while idx < len(args):
        a = args[idx]
        if a == "--":
            idx += 1
            break
        if a == "-C":
            if idx + 1 < len(args):
                git_cwd = _resolve_dir(args[idx + 1], git_cwd)
            idx += 2
            continue
        if a.startswith("-C") and len(a) > 2:
            git_cwd = _resolve_dir(a[2:], git_cwd)
            idx += 1
            continue
        if a == "--work-tree":
            if idx + 1 < len(args):
                raw_work_trees.append((args[idx + 1], git_cwd))
            idx += 2
            continue
        if a.startswith("--work-tree="):
            raw_work_trees.append((a.split("=", 1)[1], git_cwd))
            idx += 1
            continue
        if a in _GIT_GLOBAL_VALUE_FLAGS:
            idx += 2
            continue
        if a.startswith("-"):
            idx += 1
            continue
        break
    if idx >= len(args):
        return None

    subcmd = args[idx].lower()
    sub_args = args[idx + 1:]
    check_bases = [git_cwd]
    for raw_wt, seen_cwd in raw_work_trees:
        for base in (seen_cwd, git_cwd):
            wt_path = _resolve_dir(raw_wt, base)
            if wt_path not in check_bases:
                check_bases.append(wt_path)

    if subcmd == "reset":
        flags = sub_args[:sub_args.index("--")] if "--" in sub_args else sub_args
        if ("--hard" in flags or "--merge" in flags) and _bases_in_sealed_scope(check_bases, root, is_sealed):
            return (
                "Loom guard: `git reset --hard/--merge` is blocked inside a sealed thread because "
                "it can overwrite sealed CHARTER.md or loom.toml."
            )
        return None

    if subcmd in ("rm", "mv"):
        paths: list[str] = []
        i = 0
        after_dash = False
        while i < len(sub_args):
            a = sub_args[i]
            if not after_dash and a == "--":
                after_dash = True
                i += 1
                continue
            if not after_dash and a.startswith("-"):
                if a == "--pathspec-from-file":
                    i += 2
                else:
                    i += 1
                continue
            paths.append(a)
            i += 1
        for p in paths:
            reason = _git_path_protected_reason(p, check_bases, root, is_sealed, protect_root=True)
            if reason:
                return reason
        return None

    if subcmd in ("checkout", "switch"):
        dash_idx = sub_args.index("--") if "--" in sub_args else len(sub_args)
        flag_args = sub_args[:dash_idx]
        is_forced = False
        i = 0
        while i < len(flag_args):
            a = flag_args[i]
            if a in ("-b", "-B", "-c", "-C", "--orphan", "--conflict", "--recurse-submodules", "--pathspec-from-file"):
                i += 2
                continue
            if a in ("--force", "--discard-changes"):
                is_forced = True
            elif a.startswith("-") and not a.startswith("--"):
                for ch in a[1:]:
                    if ch in ("b", "B", "c", "C"):
                        break
                    if ch == "f":
                        is_forced = True
            i += 1
        if is_forced and _bases_in_sealed_scope(check_bases, root, is_sealed):
            return (
                f"Loom guard: forced `git {subcmd} -f` is blocked inside a sealed thread because "
                "it can overwrite sealed CHARTER.md or loom.toml."
            )
        if subcmd == "switch":
            return None
        if dash_idx < len(sub_args):
            path_tokens = sub_args[dash_idx + 1:]
        else:
            path_tokens = []
            i = 0
            while i < len(sub_args):
                a = sub_args[i]
                if a in ("-b", "-B", "--orphan", "--conflict", "--recurse-submodules", "--pathspec-from-file"):
                    i += 2
                    continue
                if a.startswith("-"):
                    i += 1
                    continue
                path_tokens.append(a)
                i += 1
        for p in path_tokens:
            reason = _git_path_protected_reason(p, check_bases, root, is_sealed, protect_root=True)
            if reason:
                return reason
        return None

    if subcmd == "restore":
        paths = []
        i = 0
        after_dash = False
        while i < len(sub_args):
            a = sub_args[i]
            if not after_dash and a == "--":
                after_dash = True
                i += 1
                continue
            if not after_dash and a in ("-s", "--source", "--conflict", "--pathspec-from-file"):
                i += 2
                continue
            if not after_dash and a.startswith("-"):
                i += 1
                continue
            paths.append(a)
            i += 1
        for p in paths:
            reason = _git_path_protected_reason(p, check_bases, root, is_sealed, protect_root=True)
            if reason:
                return reason
        return None

    if subcmd == "clean":
        paths = []
        dry_run = False
        i = 0
        after_dash = False
        while i < len(sub_args):
            a = sub_args[i]
            if not after_dash and a == "--":
                after_dash = True
                i += 1
                continue
            if not after_dash and a in ("-e", "--exclude"):
                i += 2
                continue
            if not after_dash and a.startswith("-"):
                if a == "--dry-run":
                    dry_run = True
                elif not a.startswith("--"):
                    for ch in a[1:]:
                        if ch == "e":
                            break
                        if ch == "n":
                            dry_run = True
                i += 1
                continue
            paths.append(a)
            i += 1
        if dry_run:
            return None
        if not paths:
            return _git_path_protected_reason(".", check_bases, root, is_sealed, protect_root=True)
        for p in paths:
            reason = _git_path_protected_reason(p, check_bases, root, is_sealed, protect_root=True)
            if reason:
                return reason
        return None

    return None


def _bash_protected_reason(command: str, cwd: Path, root: Path | None, is_sealed: bool) -> str | None:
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
            tokens, stage_cwd = _unwrap_shell_wrappers(tokens, cur_cwd)
            if not tokens or _is_loom_cli_segment(tokens):
                continue
            cmd_name = Path(tokens[0]).name.lower()
            args = tokens[1:]
            if cmd_name == "cd" and len(stages) == 1:
                dest_arg = next((a for a in args if not a.startswith("-")), "")
                if not dest_arg:
                    cur_cwd = Path.home().resolve()
                elif dest_arg != "-":
                    cur_cwd = _resolve_dir(dest_arg, cur_cwd)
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
                    reason = _protected_reason(arg, stage_cwd, root, is_sealed, protect_root=protect_root)
                    if reason:
                        return reason
            elif _is_inplace_edit_cmd(cmd_name, args):
                for arg in args:
                    reason = _protected_reason(arg, stage_cwd, root, is_sealed)
                    if reason:
                        return reason
            elif cmd_name == "git":
                reason = _git_protected_reason(args, stage_cwd, root, is_sealed)
                if reason:
                    return reason
            elif cmd_name == "dd":
                for arg in args:
                    if arg.startswith("of="):
                        reason = _protected_reason(arg[3:], stage_cwd, root, is_sealed)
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
                        reason = _protected_reason(literal, stage_cwd, root, is_sealed)
                        if reason:
                            return reason
    return None


def _normalize_config_client(client: str) -> str:
    norm = str(client or "claude").strip().lower()
    if norm not in VALID_CONFIG_CLIENTS:
        raise HookError(f"unsupported hooks client: {client!r} (expected claude, codex, or antigravity)")
    return norm


def _resolve_client(payload: dict | None, client: str = "auto") -> str:
    norm = str(client or "auto").strip().lower()
    if norm in VALID_CONFIG_CLIENTS:
        return norm
    if norm != "auto":
        raise HookError(f"unsupported hooks client: {client!r} (expected auto, claude, codex, or antigravity)")
    if isinstance(payload, dict) and any(k in payload for k in ANTIGRAVITY_PAYLOAD_KEYS):
        return "antigravity"
    return "claude"


def _workspace_paths(payload: dict) -> list[Path]:
    raw = payload.get("workspacePaths")
    if not isinstance(raw, list):
        return []
    paths: list[Path] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            try:
                paths.append(Path(item.strip()).expanduser().resolve())
            except OSError:
                continue
    return paths


def _resolve_cwd_and_root(payload: dict) -> tuple[Path, Path | None]:
    raw_cwd = payload.get("cwd")
    has_cwd = isinstance(raw_cwd, str) and bool(raw_cwd.strip())
    ws_paths = _workspace_paths(payload)

    if has_cwd:
        cwd = Path(raw_cwd.strip()).expanduser().resolve()
        root = _find_thread_root(cwd)
        if root is not None:
            return cwd, root
        for ws in ws_paths:
            if ws.exists():
                ws_root = _find_thread_root(ws)
                if ws_root is not None:
                    return cwd, ws_root
        return cwd, None

    if ws_paths:
        for ws in ws_paths:
            if ws.exists():
                ws_root = _find_thread_root(ws)
                if ws_root is not None:
                    return ws, ws_root
        first_existing = next((ws for ws in ws_paths if ws.exists()), ws_paths[0])
        return first_existing, None

    cwd = Path(os.getcwd()).expanduser().resolve()
    return cwd, _find_thread_root(cwd)


def _extract_session_id(payload: dict) -> str:
    for key in ("conversationId", "session_id"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_tool_call(payload: dict) -> tuple[str, dict | str | None]:
    tool_call = payload.get("toolCall")
    if isinstance(tool_call, dict):
        name = str(tool_call.get("name") or "").strip().lower()
        args = tool_call.get("args")
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
                if isinstance(parsed, dict):
                    return name, parsed
            except json.JSONDecodeError:
                pass
            return name, args
        return name, args if isinstance(args, dict) else None
    name = str(payload.get("tool_name") or "").strip().lower()
    tool_input = payload.get("tool_input")
    if isinstance(tool_input, (dict, str)):
        return name, tool_input
    return name, None


def _extract_apply_patch_info(tool_input: dict | str) -> tuple[list[str], set[str], set[str]]:
    """Extract (targets, added_targets, shebang_targets) from a Codex `apply_patch` payload."""
    blobs: list[str] = []
    targets: list[str] = []
    seen: set[str] = set()
    added_targets: set[str] = set()
    shebang_targets: set[str] = set()

    def _add(raw_path: str) -> str:
        cleaned = raw_path.strip().strip("'\"")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            targets.append(cleaned)
        return cleaned

    if isinstance(tool_input, str):
        blobs.append(tool_input)
    elif isinstance(tool_input, dict):
        for key, val in tool_input.items():
            if not isinstance(key, str) or not isinstance(val, str):
                continue
            low = key.lower()
            if low in APPLY_PATCH_TEXT_KEYS_LOWER:
                blobs.append(val)
            elif low in FILE_TARGET_KEYS_LOWER:
                _add(val)

    for blob in blobs:
        current: str = ""
        for line in blob.splitlines():
            match = _APPLY_PATCH_HEADER_RE.match(line)
            if match:
                verb = match.group(1).strip().lower()
                cleaned = _add(match.group(2))
                current = cleaned
                if verb == "add file" and cleaned:
                    added_targets.add(cleaned)
            elif current and line.startswith("+#!"):
                shebang_targets.add(current)
    return targets, added_targets, shebang_targets


def _extract_apply_patch_targets(tool_input: dict | str) -> list[str]:
    """Extract all file paths targeted by an OpenAI Codex `apply_patch` payload."""
    return _extract_apply_patch_info(tool_input)[0]


def _extract_file_targets(tool_input: dict) -> list[str]:
    targets: list[str] = []
    seen: set[str] = set()

    def _collect(mapping: dict) -> None:
        for key, val in mapping.items():
            if not isinstance(key, str):
                continue
            if key.lower() in FILE_TARGET_KEYS_LOWER and isinstance(val, str):
                cleaned = val.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    targets.append(cleaned)

    _collect(tool_input)
    for key, val in tool_input.items():
        if isinstance(key, str) and key.lower() == "edits" and isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    _collect(item)
    return targets


def _extract_shell_command(tool_input: dict) -> str:
    for key in ("command", "CommandLine"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val
    for key, val in tool_input.items():
        if isinstance(key, str) and key.lower() in ("command", "commandline") and isinstance(val, str):
            if val.strip():
                return val
    return ""


def _extract_shell_cwd(tool_input: dict, default_cwd: Path) -> Path:
    for key, val in tool_input.items():
        if isinstance(key, str) and key.lower() == "cwd" and isinstance(val, str) and val.strip():
            try:
                cand = Path(val.strip()).expanduser()
                return (cand if cand.is_absolute() else default_cwd / cand).resolve()
            except OSError:
                return default_cwd
    return default_cwd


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


def _pre_tool_allow_json(client: str = "claude") -> str:
    if client == "antigravity":
        return json.dumps({"decision": "allow"}, ensure_ascii=False)
    return ""


def _deny_json(reason: str, client: str = "claude") -> str:
    if client == "antigravity":
        return json.dumps({"decision": "deny", "reason": reason}, ensure_ascii=False)
    return json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }, ensure_ascii=False)


def _stop_allow_json(client: str = "claude") -> str:
    if client == "antigravity":
        return "{}"
    return ""


def _block_json(reason: str, client: str = "claude") -> str:
    if client == "antigravity":
        return json.dumps({"decision": "continue", "reason": reason}, ensure_ascii=False)
    return json.dumps({"decision": "block", "reason": reason}, ensure_ascii=False)


def _session_start_json(brief: str, client: str = "claude") -> str:
    if client == "antigravity":
        if not brief:
            return "{}"
        return json.dumps(
            {"injectSteps": [{"systemMessage": {"systemMessage": brief}}]},
            ensure_ascii=False,
        )
    return brief


def _fail_open_output(event: str, client: str) -> str:
    if client != "antigravity":
        return ""
    if event in ("pre-tool", "pre-tool-use"):
        return _pre_tool_allow_json("antigravity")
    return "{}"


def _resolve_target(cwd: Path, raw_target: str) -> Path | None:
    try:
        cand = Path(raw_target).expanduser()
        return (cand if cand.is_absolute() else cwd / cand).resolve()
    except OSError:
        return None


def _check_file_write(
    targets: list[str],
    cwd: Path,
    root: Path | None,
    is_sealed: bool,
    payload: dict,
    resolved_client: str,
    allow_out: str,
    *,
    force_code_paths: set[Path] | None = None,
    added_paths: set[Path] | None = None,
) -> tuple[int, str]:
    for raw_target in targets:
        reason = _protected_reason(raw_target, cwd, root, is_sealed)
        if reason:
            return 0, _deny_json(reason, resolved_client)

    roots_to_targets: dict[Path, list[Path]] = {}
    if root is not None and is_sealed:
        roots_to_targets[root] = []
    for raw_target in targets:
        target = _resolve_target(cwd, raw_target)
        if target is None:
            continue
        t_root = _find_thread_root_for_target(target) or (
            root if root is not None and target.is_relative_to(root) else None
        )
        if t_root is None or not target.is_relative_to(t_root):
            continue
        if not (t_root / ".loom" / "seal.json").is_file():
            continue
        roots_to_targets.setdefault(t_root, []).append(target)

    if not roots_to_targets:
        return 0, allow_out

    # Enforce Layer 1-2 cycle-mode guards (seal integrity, disk stop, stepback, cleanup).
    session_id = _extract_session_id(payload) or "default"
    for t_root, t_targets in roots_to_targets.items():
        try:
            loom = _load_loom_module()
            thread = loom.Thread(str(t_root))
            _ensure_session_baseline(loom, thread, session_id, overwrite=False)
            report = loom.inspect(thread)
            mode = loom.cycle_mode(thread, report)
            config = thread.config()
            scratch_name = config["resources"]["scratch"]
        except Exception:
            continue

        if report["sealed"] == "changed":
            return 0, _deny_json(report["blocking"][0], resolved_client)
        if report["disk"] >= report["stop_at"]:
            return 0, _deny_json(
                f"Loom guard: disk is {report['disk']}% full (stop mark {report['stop_at']}%). "
                "Free disk space before writing files.",
                resolved_client,
            )

        ignored_dirs = loom._normalized_ignores(config)
        for target in t_targets:
            rel = target.relative_to(t_root)
            rel_posix = rel.as_posix()
            if rel_posix.lower() == "state.md":
                continue
            if rel.parts and (
                rel.parts[0] == scratch_name
                or any(Path(*rel.parts[:i]).as_posix() in ignored_dirs for i in range(1, len(rel.parts) + 1))
            ):
                continue
            is_forced_code = bool(force_code_paths and target in force_code_paths)
            is_new_extensionless = bool(
                added_paths and target in added_paths and Path(rel_posix).suffix == "" and not target.exists()
            )
            if mode == "stepback" and (
                loom.is_code_file(t_root, rel) or is_forced_code or is_new_extensionless
            ):
                return 0, _deny_json(
                    f"Loom guard: this cycle is a step back ({loom.step_back_due(thread)}). "
                    f"No code edits allowed ({rel_posix}); update STATE.md and run `loom done stepback`.",
                    resolved_client,
                )
            if mode == "cleanup" and report["budget_problems"] and not target.exists():
                return 0, _deny_json(
                    f"Loom guard: project is over budget ({report['budget_problems'][0]}). "
                    f"Delete or merge files instead of creating {rel_posix}.",
                    resolved_client,
                )
    return 0, allow_out


def handle_pre_tool_use(payload: dict, *, client: str = "auto") -> tuple[int, str]:
    """Return (exit_code, stdout_json_or_empty) for a PreToolUse event."""
    resolved_client = _resolve_client(payload, client)
    allow_out = _pre_tool_allow_json(resolved_client)
    cwd, root = _resolve_cwd_and_root(payload)
    is_sealed = (root / ".loom" / "seal.json").is_file() if root is not None else False
    tool_name, tool_input = _extract_tool_call(payload)
    if tool_input is None:
        return 0, allow_out

    if tool_name in APPLY_PATCH_TOOLS:
        targets, raw_added, raw_shebang = _extract_apply_patch_info(tool_input)
        resolved_added = {p for r in raw_added if (p := _resolve_target(cwd, r)) is not None}
        resolved_shebang = {p for r in raw_shebang if (p := _resolve_target(cwd, r)) is not None}
        return _check_file_write(
            targets, cwd, root, is_sealed, payload, resolved_client, allow_out,
            force_code_paths=resolved_shebang, added_paths=resolved_added,
        )

    if not isinstance(tool_input, dict):
        return 0, allow_out

    if tool_name in FILE_WRITE_TOOLS:
        targets = _extract_file_targets(tool_input)
        force_code: set[Path] = set()
        for key in ("content", "new_string", "CodeContent", "ReplacementContent"):
            val = tool_input.get(key)
            if isinstance(val, str) and val.startswith("#!"):
                force_code.update(p for r in targets if (p := _resolve_target(cwd, r)) is not None)
                break
        return _check_file_write(
            targets, cwd, root, is_sealed, payload, resolved_client, allow_out,
            force_code_paths=force_code,
        )

    if tool_name in SHELL_TOOLS:
        command = _extract_shell_command(tool_input)
        shell_cwd = _extract_shell_cwd(tool_input, cwd)
        shell_root = _find_thread_root(shell_cwd) or root
        shell_sealed = (shell_root / ".loom" / "seal.json").is_file() if shell_root is not None else False
        reason = _bash_protected_reason(command, shell_cwd, shell_root, shell_sealed)
        if reason:
            return 0, _deny_json(reason, resolved_client)
        if shell_root is not None and shell_sealed:
            try:
                loom = _load_loom_module()
                thread = loom.Thread(str(shell_root))
                session_id = _extract_session_id(payload) or "default"
                _ensure_session_baseline(loom, thread, session_id, overwrite=False)
            except Exception:
                pass
        return 0, allow_out

    return 0, allow_out


def handle_stop(payload: dict, *, client: str = "auto") -> tuple[int, str]:
    """Return (exit_code, stdout_json_or_empty) for a Stop event."""
    resolved_client = _resolve_client(payload, client)
    allow_out = _stop_allow_json(resolved_client)

    if payload.get("stop_hook_active") or payload.get("continuationActive"):
        return 0, allow_out

    term_reason = payload.get("terminationReason")
    if term_reason is not None:
        if not isinstance(term_reason, str):
            return 0, allow_out
        term_str = term_reason.strip()
        if term_str and term_str != "NO_TOOL_CALL":
            return 0, allow_out

    _cwd, root = _resolve_cwd_and_root(payload)
    if root is None:
        return 0, allow_out

    if (root / ".loom" / "STOP").exists():
        return 0, allow_out

    try:
        loom = _load_loom_module()
        thread = loom.Thread(str(root))
        sealed_state = thread.seal()
    except Exception:
        return 0, allow_out

    if sealed_state == "unsealed":
        return 0, allow_out

    try:
        report = loom.inspect(thread)
    except Exception as exc:
        if sealed_state == "changed":
            return 0, _block_json(
                "Loom reminder: CHARTER.md or loom.toml changed after it was sealed "
                f"({exc}). Put the change back, or the researcher runs `loom seal`.",
                resolved_client,
            )
        return 0, allow_out

    reasons: list[str] = []
    if report["sealed"] == "changed":
        reasons.append(report["blocking"][0])
    if report["untidy"]:
        reasons.append("; ".join(report["untidy"][:2]))
    if report["next_problem"] and not report["finished"]:
        reasons.append(report["next_problem"])

    raw_session_id = _extract_session_id(payload)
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
        return 0, allow_out

    msg = (
        "Loom reminder: " + " | ".join(reasons) + ". "
        "Update STATE.md and close the cycle with `loom done KIND \"one sentence\"` "
        "(or resolve check issues) before stopping."
    )
    return 0, _block_json(msg, resolved_client)


def handle_session_start(payload: dict, *, client: str = "auto") -> tuple[int, str]:
    """Record per-session baseline and return concise cycle brief context."""
    resolved_client = _resolve_client(payload, client)
    empty_out = "{}" if resolved_client == "antigravity" else ""
    _cwd, root = _resolve_cwd_and_root(payload)
    if root is None:
        return 0, empty_out
    try:
        loom = _load_loom_module()
        thread = loom.Thread(str(root))
        if resolved_client == "antigravity" and thread.seal() == "unsealed":
            return 0, empty_out
        session_id = _extract_session_id(payload) or "default"
        _ensure_session_baseline(loom, thread, session_id, overwrite=True)
        brief = loom.render_brief(thread)
        return 0, _session_start_json(brief, resolved_client)
    except Exception:
        return 0, empty_out


# ---------------------------------------------------------------------------
# Claude Code, Codex & Antigravity hook config generation and installers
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


def build_codex_hooks(script_path: Path | None = None) -> dict:
    script = (script_path or hooks_script_path()).resolve()
    py = shlex.quote(sys.executable)
    target = shlex.quote(str(script))
    return {
        "PreToolUse": [
            {
                "matcher": CODEX_PRE_TOOL_MATCHER,
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{py} {target} --client codex pre-tool-use",
                    }
                ],
            }
        ],
        "Stop": [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{py} {target} --client codex stop",
                    }
                ],
            }
        ],
        "SessionStart": [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{py} {target} --client codex session-start",
                    }
                ],
            }
        ],
    }


def build_antigravity_hooks(script_path: Path | None = None) -> dict:
    script = (script_path or hooks_script_path()).resolve()
    py = shlex.quote(sys.executable)
    target = shlex.quote(str(script))
    return {
        ANTIGRAVITY_HOOK_KEY: {
            "PreToolUse": [
                {
                    "matcher": ANTIGRAVITY_PRE_TOOL_MATCHER,
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"{py} {target} --client antigravity pre-tool-use",
                            "timeout": 15,
                        }
                    ],
                }
            ],
            "Stop": [
                {
                    "type": "command",
                    "command": f"{py} {target} --client antigravity stop",
                    "timeout": 15,
                }
            ],
        }
    }


def _is_loom_hook_command(cmd: str) -> bool:
    return (
        HOOK_MARKER in cmd
        or "hooks.py pre-tool" in cmd
        or "hooks.py stop" in cmd
        or "hooks.py session-start" in cmd
        or bool(_LOOM_HOOK_CMD_RE.search(cmd))
        or bool(_LOOM_CLI_HOOK_CMD_RE.search(cmd))
    )


def _is_loom_handler(item: dict) -> bool:
    if not isinstance(item, dict):
        return False
    cmd = str(item.get("command", ""))
    return _is_loom_hook_command(cmd)


def _is_loom_hook_entry(entry: dict) -> bool:
    if not isinstance(entry, dict):
        return False
    hooks = entry.get("hooks")
    if not isinstance(hooks, list):
        return False
    return any(_is_loom_handler(item) for item in hooks)


def resolve_settings_path(
    scope: str, explicit: str | None, home: str | None = None, *, client: str = "claude",
) -> Path:
    norm_client = _normalize_config_client(client)
    if explicit:
        return Path(explicit).expanduser().resolve()
    if norm_client == "antigravity":
        if scope == "user":
            return Path.home() / ".gemini" / "config" / "hooks.json"
        base = Path(home).expanduser().resolve() if home else Path.cwd().resolve()
        root = _find_thread_root(base) or base
        return root / ".agents" / "hooks.json"
    if norm_client == "codex":
        if scope == "user":
            codex_home = os.environ.get("CODEX_HOME", "").strip()
            if codex_home:
                return Path(codex_home).expanduser() / "hooks.json"
            return Path.home() / ".codex" / "hooks.json"
        base = Path(home).expanduser().resolve() if home else Path.cwd().resolve()
        root = _find_thread_root(base) or base
        return root / ".codex" / "hooks.json"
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


def _install_hooks_envelope(settings_path: Path, new_hooks: dict) -> Path:
    data = _read_settings(settings_path)
    existing_hooks = data.get("hooks")
    if existing_hooks is None:
        existing_hooks = {}
    if not isinstance(existing_hooks, dict):
        raise HookError(f"{settings_path}: `hooks` must be a JSON object")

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


def install_claude_hooks(settings_path: Path, script_path: Path | None = None) -> Path:
    return _install_hooks_envelope(settings_path, build_claude_hooks(script_path))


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


def install_codex_hooks(settings_path: Path, script_path: Path | None = None) -> Path:
    return _install_hooks_envelope(settings_path, build_codex_hooks(script_path))


def uninstall_codex_hooks(settings_path: Path) -> bool:
    return uninstall_claude_hooks(settings_path)


def install_antigravity_hooks(settings_path: Path, script_path: Path | None = None) -> Path:
    data = _read_settings(settings_path)
    existing_loom = data.get(ANTIGRAVITY_HOOK_KEY)
    if existing_loom is not None and not isinstance(existing_loom, dict):
        raise HookError(f"{settings_path}: `{ANTIGRAVITY_HOOK_KEY}` must be a JSON object")
    built = build_antigravity_hooks(script_path)
    merged = dict(data)
    merged[ANTIGRAVITY_HOOK_KEY] = built[ANTIGRAVITY_HOOK_KEY]
    _atomic_write_json(settings_path, merged)
    return settings_path


def uninstall_antigravity_hooks(settings_path: Path) -> bool:
    if not settings_path.is_file():
        return False
    data = _read_settings(settings_path)
    if ANTIGRAVITY_HOOK_KEY not in data:
        return False
    merged = dict(data)
    merged.pop(ANTIGRAVITY_HOOK_KEY, None)
    _atomic_write_json(settings_path, merged)
    return True


def _extract_hook_script_tokens(cmd: str) -> tuple[list[str], bool]:
    """Parse a hook command via shlex.split and return (script_tokens, malformed)."""
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        return [], True
    found: list[str] = []
    for tok in tokens:
        if not tok or tok.startswith("-"):
            continue
        if Path(tok).name in ("hooks.py", "loom.py"):
            found.append(tok)
    return found, False


def _script_token_exists(tok: str, settings_path: Path, client: str) -> bool:
    try:
        p = Path(tok).expanduser()
        if p.is_absolute():
            return p.is_file()
        candidates = [settings_path.parent / p]
        if (client == "claude" and settings_path.parent.name == ".claude") or (
            client == "codex" and settings_path.parent.name == ".codex"
        ):
            candidates.append(settings_path.parent.parent / p)
        candidates.append(p)
        return any(cand.is_file() for cand in candidates)
    except (OSError, ValueError):
        return False


def _collect_missing_scripts(commands: list[str], settings_path: Path, client: str) -> list[str]:
    missing: set[str] = set()
    for cmd in commands:
        tokens, malformed = _extract_hook_script_tokens(cmd)
        if malformed:
            missing.add(cmd.strip()[:120] or "<malformed-hook-command>")
            continue
        for tok in tokens:
            if not _script_token_exists(tok, settings_path, client):
                missing.add(tok)
    return sorted(missing)


def hooks_health(settings_path: Path, client: str = "claude") -> dict:
    """Inspect installed Loom hooks read-only and detect missing script targets.

    Returns {"events": list[str], "missing_scripts": list[str]}. Never executes commands.
    """
    norm_client = _normalize_config_client(client)
    path = Path(settings_path)
    if not path.is_file():
        return {"events": [], "missing_scripts": []}
    try:
        data = _read_settings(path)
    except HookError:
        return {"events": [], "missing_scripts": []}

    events: list[str] = []
    commands: list[str] = []

    if norm_client == "antigravity":
        entry = data.get(ANTIGRAVITY_HOOK_KEY)
        if not isinstance(entry, dict) or entry.get("enabled") is False:
            return {"events": [], "missing_scripts": []}
        pre_entries = entry.get("PreToolUse")
        if isinstance(pre_entries, list):
            pre_cmds = [
                str(item.get("command", ""))
                for group in pre_entries
                if isinstance(group, dict) and isinstance(group.get("hooks"), list)
                for item in group["hooks"]
                if _is_loom_handler(item)
            ]
            if pre_cmds:
                events.append("PreToolUse")
                commands.extend(pre_cmds)
        stop_entries = entry.get("Stop")
        if isinstance(stop_entries, list):
            stop_cmds = [
                str(item.get("command", ""))
                for item in stop_entries
                if _is_loom_handler(item)
            ]
            if stop_cmds:
                events.append("Stop")
                commands.extend(stop_cmds)
        sess_entries = entry.get("SessionStart")
        if isinstance(sess_entries, list):
            commands.extend(
                str(item.get("command", ""))
                for item in sess_entries
                if _is_loom_handler(item)
            )
        return {"events": events, "missing_scripts": _collect_missing_scripts(commands, path, "antigravity")}

    existing_hooks = data.get("hooks")
    if not isinstance(existing_hooks, dict):
        return {"events": [], "missing_scripts": []}
    tracked_events = ("PreToolUse", "Stop", "SessionStart") if norm_client == "codex" else ("PreToolUse", "Stop")
    for event in tracked_events:
        entries = existing_hooks.get(event)
        if isinstance(entries, list):
            ev_cmds = [
                str(item.get("command", ""))
                for group in entries
                if isinstance(group, dict) and isinstance(group.get("hooks"), list)
                for item in group["hooks"]
                if _is_loom_handler(item)
            ]
            if ev_cmds:
                events.append(event)
                commands.extend(ev_cmds)
    if "SessionStart" not in tracked_events:
        sess_entries = existing_hooks.get("SessionStart")
        if isinstance(sess_entries, list):
            commands.extend(
                str(item.get("command", ""))
                for group in sess_entries
                if isinstance(group, dict) and isinstance(group.get("hooks"), list)
                for item in group["hooks"]
                if _is_loom_handler(item)
            )
    return {"events": events, "missing_scripts": _collect_missing_scripts(commands, path, norm_client)}


def hooks_installed(settings_path: Path, *, client: str = "claude") -> list[str]:
    return hooks_health(settings_path, client)["events"]


def cmd_hooks(args) -> int:
    action = args.action
    raw_client = getattr(args, "client", None)
    if action in ("show", "install", "uninstall", "status"):
        if raw_client == "auto":
            raise HookError(
                f"--client auto is only supported for hook events; use claude, codex, or antigravity for `{action}`"
            )
        client = _normalize_config_client(raw_client or "claude")
    else:
        client = raw_client or "auto"

    if action == "show":
        if client == "antigravity":
            snippet = build_antigravity_hooks()
        elif client == "codex":
            snippet = {"hooks": build_codex_hooks()}
        else:
            snippet = {"hooks": build_claude_hooks()}
        print(json.dumps(snippet, indent=2, ensure_ascii=False))
        return 0
    if action == "install":
        path = resolve_settings_path(args.scope, args.settings, getattr(args, "home", None), client=client)
        if client == "antigravity":
            install_antigravity_hooks(path)
            print(f"Installed Loom Antigravity hooks (PreToolUse, Stop) in {path}")
        elif client == "codex":
            install_codex_hooks(path)
            print(f"Installed Loom Codex hooks (PreToolUse, Stop, SessionStart) in {path}")
        else:
            install_claude_hooks(path)
            print(f"Installed Loom Claude Code hooks (PreToolUse, Stop) in {path}")
        return 0
    if action == "uninstall":
        path = resolve_settings_path(args.scope, args.settings, getattr(args, "home", None), client=client)
        if client == "antigravity":
            removed = uninstall_antigravity_hooks(path)
        elif client == "codex":
            removed = uninstall_codex_hooks(path)
        else:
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
                ("project", resolve_settings_path("project", None, getattr(args, "home", None), client=client)),
                ("user", resolve_settings_path("user", None, getattr(args, "home", None), client=client)),
            ]
        for label, path in paths:
            found = hooks_installed(path, client=client)
            state = ", ".join(found) if found else "not installed"
            print(f"{label:<8} {path}: {state}")
        return 0
    if action in ("pre-tool", "pre-tool-use", "stop", "session-start"):
        return _run_hook_from_stdin(action, getattr(args, "home", None), client=client)
    raise HookError(f"unknown hooks action: {action}")


def _run_hook_from_stdin(event: str, home: str | None = None, *, client: str = "auto") -> int:
    resolved_client = client if client in VALID_CONFIG_CLIENTS else "claude"
    try:
        raw = sys.stdin.read().strip()
        if raw:
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                print("loom hook: malformed JSON on stdin (failing open)", file=sys.stderr)
                fallback = _fail_open_output(event, resolved_client)
                if fallback:
                    print(fallback)
                return 0
        else:
            payload = {}
        if not isinstance(payload, dict):
            fallback = _fail_open_output(event, resolved_client)
            if fallback:
                print(fallback)
            return 0
        resolved_client = _resolve_client(payload, client)
        if home and "cwd" not in payload:
            payload["cwd"] = home
        if event in ("pre-tool", "pre-tool-use"):
            code, out = handle_pre_tool_use(payload, client=resolved_client)
        elif event == "stop":
            code, out = handle_stop(payload, client=resolved_client)
        else:
            code, out = handle_session_start(payload, client=resolved_client)
        if out:
            print(out)
        return code
    except Exception as exc:
        print(f"loom hook: unexpected error in {event} ({exc}); failing open", file=sys.stderr)
        fallback = _fail_open_output(event, resolved_client)
        if fallback:
            print(fallback)
        return 0


def register(sub, parents=None) -> None:
    shared = list(parents or [])
    command = sub.add_parser(
        "hooks",
        aliases=["hook"],
        parents=shared,
        help="show, install, or run interactive lifecycle hooks (Claude Code, Codex & Antigravity)",
    )
    command.add_argument(
        "action",
        nargs="?",
        default="show",
        choices=["show", "install", "uninstall", "status", "pre-tool", "pre-tool-use", "stop", "session-start"],
        help="show JSON template (default), install/uninstall/status, or run hook event",
    )
    command.add_argument(
        "--client",
        choices=list(VALID_EXEC_CLIENTS),
        default=None,
        help="client format: claude (default for config), codex, antigravity, or auto (default for events)",
    )
    command.add_argument(
        "--scope",
        choices=["project", "user"],
        default="project",
        help="where to install/uninstall hooks (project: .claude/settings.json, .codex/hooks.json, or .agents/hooks.json; "
             "user: ~/.claude/settings.json, ~/.codex/hooks.json, or ~/.gemini/config/hooks.json)",
    )
    command.add_argument(
        "--settings",
        metavar="FILE",
        help="explicit settings.json / hooks.json path (overrides --scope)",
    )
    command.set_defaults(func=cmd_hooks)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="loom-hooks")
    parser.add_argument(
        "--client",
        choices=list(VALID_EXEC_CLIENTS),
        default="auto",
        help="hook wire protocol: auto (default), claude, codex, or antigravity",
    )
    parser.add_argument("event", choices=["pre-tool", "pre-tool-use", "stop", "session-start"])
    args = parser.parse_args(argv)
    return _run_hook_from_stdin(args.event, client=args.client)


if __name__ == "__main__":
    sys.exit(main())
