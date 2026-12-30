#!/usr/bin/env python3
"""Native interactive lifecycle hooks for Loom (Claude Code, Codex & Antigravity).

Standard library only, Python 3.11+. Enforces the same core invariants in
interactive Claude Code, OpenAI Codex, and Antigravity sessions as headless
`loom run`:
  - PreToolUse: enforces strict thread-root containment (never delete, move, or
    overwrite files outside the active thread root); blocks direct edits,
    writes, deletes, or patches to sealed CHARTER.md, sealed loom.toml, and
    .loom/ state; enforces stepback no-code and over-budget cleanup guards
    across file tools, Codex `apply_patch`, and shell commands.
  - Stop: reminds the agent to update STATE.md and close the cycle with
    `loom done` when code changed or budget checks fail (with strict loop
    and non-normal termination guards).
  - SessionStart: records per-session baseline in `.loom/hook_session.json`
    and returns the current cycle brief.
"""
from __future__ import annotations

import argparse
import errno
import fnmatch
import hashlib
import importlib.util
import json
import os
import posixpath
import re
import shlex
import stat
import sys
import tempfile
from pathlib import Path

MAX_HOOK_SESSIONS = 16
MAX_HOOK_STDIN_BYTES = 16 * 1024 * 1024
MAX_HOOK_PREVIEW_BYTES = 256 * 1024
MAX_SHELL_DEPTH = 6
MAX_BRACE_EXPANSIONS = 32

HOOK_MARKER = "scripts/hooks.py"
ANTIGRAVITY_HOOK_KEY = "loom"
ANTIGRAVITY_PRE_TOOL_MATCHER = (
    "write_to_file|replace_file_content|multi_replace_file_content|"
    "write_file|edit_file|run_command"
)
CODEX_PRE_TOOL_MATCHER = "Bash|apply_patch|Write|Edit|MultiEdit"
CLAUDE_PRE_TOOL_MATCHER = "Edit|Write|MultiEdit|NotebookEdit|Bash"
VALID_CONFIG_CLIENTS = ("claude", "codex", "antigravity")
VALID_EXEC_CLIENTS = ("auto", "claude", "codex", "antigravity")
ANTIGRAVITY_PAYLOAD_KEYS = frozenset({
    "toolCall", "conversationId", "continuationActive", "terminationReason",
    "workspacePaths", "hookEventName", "transcriptPath", "artifactDirectoryPath",
    "stepIdx", "executionNum",
})
FILE_TARGET_KEYS_LOWER = frozenset({
    "path", "targetfile", "targetfilepath", "filepath", "file_path",
    "notebook_path", "target_file", "old_path", "new_path",
    "source_path", "dest_path", "destination_path",
})
_LOOM_HOOK_CMD_RE = re.compile(
    r"(?:^|[\s/\\'\"])hooks\.py['\"]?\s+"
    r"(?:--client(?:=|\s+)(?:auto|claude|codex|antigravity)\s+)?"
    r"(?:pre-tool(?:-use)?|stop|session-start)\b"
)
_LOOM_CLI_HOOK_CMD_RE = re.compile(
    r"(?:^|[\s/\\'\"])loom(?:\.py)?['\"]?\s+(?:--home(?:=|\s+)\S+\s+)?hooks?\s+"
    r"(?:(?:--client(?:=|\s+)\S+|--home(?:=|\s+)\S+)\s+)*"
    r"(?:pre-tool(?:-use)?|stop|session-start)\b"
)
_APPLY_PATCH_HEADER_RE = re.compile(
    r"^\s*\*\*\*\s+(Update\s+File|Add\s+File|Delete\s+File|Move\s+to)\s*:\s*(.+?)\s*$",
    re.IGNORECASE,
)
APPLY_PATCH_TOOLS = {"apply_patch"}
APPLY_PATCH_TEXT_KEYS_LOWER = frozenset({"patch", "input", "raw", "diff", "content", "text"})
FILE_WRITE_TOOLS = {
    "edit", "write", "multiedit", "notebookedit", "write_file", "write_to_file",
    "edit_file", "replace_file_content", "multi_replace_file_content",
    "delete_file", "remove_file", "move_file", "rename_file",
}
FILE_CREATE_TOOLS = {"write", "write_file", "write_to_file"}
FILE_DELETE_TOOLS = {"delete_file", "remove_file"}
SHELL_TOOLS = {"bash", "run_shell", "run_command", "shell", "shell_command", "exec_command"}
SUBSHELL_INTERPRETERS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "ash", "mksh", "fish"})
PROTECTED_SEALED = {"charter.md", "loom.toml"}
SAFE_REDIRECT_DEVICES = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"})
_DEV_FD_RE = re.compile(r"^/dev/fd/\d+$")

MUTATING_CMDS = frozenset({
    "rm", "rmdir", "mv", "cp", "tee", "sponge", "truncate", "chmod", "chown",
    "chflags", "chattr", "touch", "unlink", "ln", "install", "shred", "srm",
})
DESTRUCTIVE_DIR_CMDS = frozenset({"rm", "rmdir", "mv", "unlink", "shred", "srm"})
_CONTROL_PREFIXES = frozenset({
    "!", "if", "then", "elif", "else", "do", "while", "until", "{", "}",
    "time", "builtin", "noglob", "nocorrect",
})
_ENV_ASSIGN_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)", re.DOTALL)
_VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*|\d+|[@*])\}|\$([A-Za-z_][A-Za-z0-9_]*|\d+|[@*])")
_GIT_GLOBAL_LONG = frozenset({
    "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env",
})
# wrapper: (short_val_chars, long_val_flags, trailing_positional_to_skip, chdir_short_char)
_WRAPPER_SPECS: dict[str, tuple[str, frozenset[str], int, str]] = {
    "sudo": ("ugCDhprtTU", frozenset({
        "--user", "--group", "--chdir", "--close-from", "--host", "--prompt", "--role", "--type",
    }), 0, "D"),
    "doas": ("Cu", frozenset(), 0, ""),
    "exec": ("a", frozenset(), 0, ""),
    "nice": ("n", frozenset({"--adjustment"}), 0, ""),
    "nohup": ("", frozenset(), 0, ""),
    "setsid": ("", frozenset(), 0, ""),
    "unbuffer": ("", frozenset(), 0, ""),
    "timeout": ("ks", frozenset({"--kill-after", "--signal"}), 1, ""),
    "stdbuf": ("ioe", frozenset({"--input", "--output", "--error"}), 0, ""),
    "ionice": ("cnpPu", frozenset({"--class", "--classdata"}), 0, ""),
    "chrt": ("p", frozenset({"--pid"}), 1, ""),
    "caffeinate": ("tw", frozenset(), 0, ""),
    "taskset": ("cp", frozenset({"--cpu-list", "--pid"}), 1, ""),
}
_CMD_VALUE_FLAGS: dict[str, tuple[str, frozenset[str]]] = {
    "cp": ("tS", frozenset({"--target-directory", "--suffix"})),
    "mv": ("tS", frozenset({"--target-directory", "--suffix"})),
    "install": ("tmogS", frozenset({"--target-directory", "--mode", "--owner", "--group", "--suffix"})),
    "ln": ("tS", frozenset({"--target-directory", "--suffix"})),
    "truncate": ("sr", frozenset({"--size", "--reference"})),
    "touch": ("tdr", frozenset({"--date", "--reference"})),
    "chmod": ("", frozenset({"--reference"})),
    "chown": ("", frozenset({"--reference"})),
    "shred": ("ns", frozenset({"--iterations", "--size", "--random-source"})),
}
INLINE_WRITE_RE = re.compile(
    r"(?:"
    r"write_text|write_bytes|os\.(?:remove|unlink|replace|rename|renames|rmdir|removedirs|"
    r"truncate|chmod|chown|link|symlink|open)|"
    r"shutil\.(?:move|copy|copy2|copyfile|copytree|rmtree)|fileinput\.input|"
    r"\.(?:rename|replace|rmdir|touch|chmod|truncate)\s*\(|"
    r"\b(?:remove|unlink|rmdir|removedirs|rename|renames|replace|rmtree|remove_tree|"
    r"truncate|copyfile|copytree|move)\s*(?:\(|['\"`]|qw\b)|"
    r"(?:io\.)?open\s*\([^)]*(?:(?:,\s*|\bmode\s*=\s*)['\"](?:[wax+]|r[bt]?\+)|['\"]\s*(?:>>?|\+<|\+>))|"
    r"File\.(?:delete|unlink|write|rename|truncate|chmod|chown|open)|"
    r"Dir\.(?:delete|rmdir|unlink)|FileUtils\.(?:rm|mv|cp|touch|chmod)|IO\.write|"
    r"(?:unlink|rm|rmdir|writeFile|appendFile|rename|copyFile|cp|truncate|chmod|chown|open)Sync\b|"
    r"(?:fs|fsp|promises)\.(?:unlink|rm|rmdir|writeFile|appendFile|rename|copyFile|cp|"
    r"truncate|chmod|chown|createWriteStream)\b"
    r")",
    re.IGNORECASE,
)
INLINE_DELETE_RE = re.compile(
    r"(?:unlink|rmtree|remove_tree|os\.(?:remove|unlink|rmdir|removedirs|rename|replace)|"
    r"shutil\.move|File\.delete|Dir\.(?:delete|rmdir)|FileUtils\.(?:rm|mv)|"
    r"(?:rm|rmdir|unlink|rename)Sync|(?:fs|fsp|promises)\.(?:rm|rmdir|unlink|rename)\b|"
    r"\b(?:remove|unlink|rmdir|rename)\s*(?:\(|['\"`]|qw\b))",
    re.IGNORECASE,
)
INLINE_SHELL_EXEC_RE = re.compile(
    r"(?:os\.(?:system|popen)|subprocess\.(?:run|Popen|call|check_call|check_output)|"
    r"child_process|execSync|spawnSync|execFileSync|\bsystem\s*\()",
    re.IGNORECASE,
)
_INLINE_HOME_RE = re.compile(
    r"(?:Path\.home\s*\(|expanduser\s*\(\s*['\"]~|environ\s*\[\s*['\"]HOME['\"]|"
    r"getenv\s*\(\s*['\"]HOME['\"]|os\.homedir\s*\(|Dir\.home\b|\$ENV\s*\{\s*['\"]?HOME)",
)
_INLINE_READONLY_OPEN_RE = re.compile(
    r"(?:(?:io\.)?open\s*\(\s*(['\"])[^'\"]+\1(?:\s*,\s*['\"]r[bt]?['\"])?\s*\)\s*\.\s*read(?:lines|line)?\s*\(|"
    r"readFileSync\s*\(\s*(['\"`])[^'\"`]+\2|File\.read\s*\(\s*(['\"])[^'\"]+\3|"
    r"Path\s*\(\s*(['\"])[^'\"]+\4\s*\)\s*\.\s*read_(?:text|bytes)\s*\()",
)
_QUOTED_LITERAL_RE = re.compile(
    r'"""(.*?)"""|\'\'\'(.*?)\'\'\'|"([^"\n]*)"|\'([^\'\n]*)\'|`([^`\n]*)`',
    re.DOTALL,
)
_SUBPROCESS_LIST_RE = re.compile(r"\[([^\[\]\n]{1,500})\]")
_SHEBANG_KEYS_LOWER = frozenset({
    "content", "new_string", "codecontent", "replacementcontent", "new_source", "replacement",
})
_ANSI_C_ESC_RE = re.compile(r"\\(?:x([0-9a-fA-F]{1,2})|u([0-9a-fA-F]{1,4})|([0-7]{1,3})|([abefnrtv\\'\"?]))")
_ANSI_C_SIMPLE = {
    "a": "\a", "b": "\b", "e": "\x1b", "f": "\f", "n": "\n",
    "r": "\r", "t": "\t", "v": "\v", "\\": "\\", "'": "'", '"': '"', "?": "?",
}


class HookError(Exception):
    pass


# ---------------------------------------------------------------------------
# Path resolution, protection, and strict thread-root containment
# ---------------------------------------------------------------------------

def _find_ancestor(start: Path, predicate) -> Path | None:
    try:
        here = start.expanduser().resolve()
    except (OSError, ValueError, RuntimeError):
        return None
    for folder in (here, *here.parents):
        try:
            if predicate(folder):
                return folder
        except OSError:
            continue
    return None


def _find_thread_root(start: Path) -> Path | None:
    return _find_ancestor(start, lambda f: (f / "CHARTER.md").is_file())


def _find_git_toplevel(start: Path) -> Path | None:
    return _find_ancestor(start, lambda f: (f / ".git").exists())


def _shlex_split_loose(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _find_thread_root_for_target(target: Path) -> Path | None:
    try:
        probe = target if target.is_dir() else target.parent
    except OSError:
        probe = target.parent
    return _find_thread_root(probe)


def _is_safe_device(raw: str) -> bool:
    return raw in SAFE_REDIRECT_DEVICES or bool(_DEV_FD_RE.fullmatch(raw))


def _resolve_path(raw: str, base: Path) -> tuple[Path | None, str | None]:
    """Resolve `raw` against `base`, failing closed on NUL bytes or symlink loops."""
    if "\x00" in raw:
        return None, "Loom guard: NUL byte is not allowed in path or command."
    try:
        cand = Path(raw).expanduser()
        joined = cand if cand.is_absolute() else base / cand
        resolved = joined.resolve()
        try:
            os.stat(joined)
        except OSError as st_exc:
            if st_exc.errno == errno.ELOOP:
                return None, f"Loom guard: symlink loop detected while resolving {raw!r}."
        return resolved, None
    except ValueError:
        return None, f"Loom guard: invalid path {raw!r}."
    except RuntimeError:
        return None, f"Loom guard: symlink loop detected while resolving {raw!r}."
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None, f"Loom guard: symlink loop detected while resolving {raw!r}."
        return None, None


def _resolve_target(cwd: Path, raw_target: str) -> Path | None:
    return _resolve_path(raw_target, cwd)[0]


def _resolve_dir(raw_dir: str, base_cwd: Path) -> Path:
    resolved = _resolve_path(raw_dir, base_cwd)[0]
    return resolved if resolved is not None else base_cwd


def _resolve_lexical(raw: str, base: Path) -> Path | None:
    if "\x00" in raw:
        return None
    try:
        cand = Path(raw).expanduser()
        return Path(os.path.normpath(str(cand if cand.is_absolute() else base / cand)))
    except (OSError, ValueError):
        return None


def _same_inode_as_sealed(target: Path, root: Path) -> str | None:
    try:
        target_st = target.stat()
    except OSError:
        return None
    key = (target_st.st_dev, target_st.st_ino)
    for sealed_name in ("CHARTER.md", "loom.toml"):
        try:
            st = (root / sealed_name).stat()
        except OSError:
            continue
        if key == (st.st_dev, st.st_ino):
            return sealed_name
    return None


def _protected_reason_in_root(
    raw: str, target: Path, root: Path, is_sealed: bool, *, protect_root: bool = False,
) -> str | None:
    if protect_root and (target == root or root.is_relative_to(target)):
        return "Loom guard: cannot remove or move the thread root directory."
    if is_sealed:
        try:
            exists = target.exists()
        except OSError:
            exists = False
        if exists:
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


def _protected_reason(
    target_raw: str,
    cwd: Path,
    root: Path | None,
    is_sealed: bool,
    *,
    protect_root: bool = False,
    contain_in_root: bool = True,
    allow_safe_device: bool = False,
    allow_dash_prefix: bool = False,
    unlink_only: bool = False,
) -> str | None:
    if "\x00" in target_raw:
        return "Loom guard: NUL byte is not allowed in path or command."
    raw = target_raw.strip().strip("'\"")
    if not raw or (not allow_dash_prefix and raw.startswith("-")):
        return None
    if allow_safe_device and _is_safe_device(raw):
        return None
    target, err = _resolve_path(raw, cwd)
    if err:
        return err
    if target is None:
        return None

    # Check lexical path before symlink dereference so symlinks inside .loom/ are blocked.
    lex = _resolve_lexical(raw, cwd)
    if lex is not None and root is not None and lex != target:
        lex_reason = _protected_reason_in_root(raw, lex, root, is_sealed, protect_root=protect_root)
        if lex_reason:
            return lex_reason

    if root is not None:
        reason = _protected_reason_in_root(raw, target, root, is_sealed, protect_root=protect_root)
        if reason:
            return reason
    other_root = _find_thread_root_for_target(target)
    if other_root is not None and other_root != root:
        other_sealed = (other_root / ".loom" / "seal.json").is_file()
        other_reason = _protected_reason_in_root(
            raw, target, other_root, other_sealed, protect_root=protect_root,
        )
        if other_reason:
            return other_reason

    if contain_in_root and root is not None and not target.is_relative_to(root):
        # POSIX `rm`/`unlink` on a bare file symlink inside `root` (no trailing `/`, not a dir)
        # unlinks only the symlink entry itself without touching the external target.
        if unlink_only and not raw.endswith("/") and lex is not None and lex.is_relative_to(root):
            try:
                if lex.is_symlink() and not lex.is_dir():
                    return None
            except OSError:
                pass
        return (
            f"Loom guard: {raw} escapes thread root ({root.name}). "
            "Operations may only modify files inside the thread root."
        )
    return None


def _expand_braces(word: str, limit: int = MAX_BRACE_EXPANSIONS) -> list[str]:
    """Expand simple shell brace expressions `{a,b}` with a strict cardinality cap."""
    out = [word]
    for _ in range(8):
        nxt: list[str] = []
        changed = False
        for item in out:
            start = end = -1
            depth, comma = 0, False
            for idx, ch in enumerate(item):
                if ch == "{" and (idx == 0 or item[idx - 1] not in ("\\", "$")):
                    if depth == 0:
                        start, comma = idx, False
                    depth += 1
                elif ch == "," and depth == 1:
                    comma = True
                elif ch == "}" and depth > 0:
                    depth -= 1
                    if depth == 0:
                        if comma:
                            end = idx
                            break
                        start = -1
            if start == -1 or end == -1:
                nxt.append(item)
                continue
            changed = True
            parts, buf, pd = [], [], 0
            for ch in item[start + 1:end]:
                pd += (ch == "{") - (ch == "}" and pd > 0)
                if ch == "," and pd == 0:
                    parts.append("".join(buf))
                    buf = []
                else:
                    buf.append(ch)
            parts.append("".join(buf))
            for part in parts:
                nxt.append(item[:start] + part + item[end + 1:])
                if len(nxt) >= limit:
                    break
            if len(nxt) >= limit:
                break
        out = nxt[:limit]
        if not changed:
            break
    return out


def _glob_protected_reason(
    pattern: str,
    bases: list[Path],
    root: Path | None,
    is_sealed: bool,
    *,
    protect_root: bool = False,
    contain_in_root: bool = True,
) -> str | None:
    """Block glob patterns matching protected targets, thread root, or escaping `root`."""
    if not any(ch in pattern for ch in "*?["):
        return None
    norm_pat = re.sub(r"/+", "/", pattern.replace("\\", "/"))
    while norm_pat.startswith("./"):
        norm_pat = norm_pat[2:]
    pat_lower = norm_pat.lower()
    is_abs = norm_pat.startswith("/")
    parent_str = Path(norm_pat).parent.as_posix()
    parent_has_glob = any(ch in parent_str for ch in "*?[")

    seen: set[tuple[Path, Path]] = set()
    candidates: list[tuple[Path, bool, Path]] = []

    def _add(c_root: Path, c_sealed: bool, c_base: Path) -> None:
        if (c_root, c_base) not in seen:
            seen.add((c_root, c_base))
            candidates.append((c_root, c_sealed, c_base))

    for base in bases:
        if (b_root := _find_thread_root(base)) is not None:
            _add(b_root, (b_root / ".loom" / "seal.json").is_file(), base)
        if parent_str and parent_str != "." and not parent_has_glob:
            if (p_root := _find_thread_root(_resolve_dir(parent_str, base))) is not None:
                _add(p_root, (p_root / ".loom" / "seal.json").is_file(), base)
    if root is not None:
        for base in (bases or [root]):
            _add(root, is_sealed, base)

    def _match_pat(target_s: str, pat_s: str, *, allow_globstar: bool = True) -> bool:
        return fnmatch.fnmatchcase(target_s, pat_s) or (
            allow_globstar and pat_s.startswith("**/") and fnmatch.fnmatchcase(target_s, pat_s[3:])
        )

    for cand_root, cand_sealed, base in candidates:
        rel_targets = [".loom", ".loom/seal.json", ".loom/cycles.jsonl"]
        if cand_sealed:
            rel_targets.extend(["charter.md", "loom.toml"])
        abs_root_str = cand_root.as_posix().lower().rstrip("/")
        resolved_abs_pat = (
            (_resolve_dir(parent_str, base) / Path(norm_pat).name).as_posix().lower()
            if parent_str and parent_str != "." and not parent_has_glob
            else ""
        )
        if protect_root and resolved_abs_pat and fnmatch.fnmatchcase(abs_root_str, resolved_abs_pat):
            return f"Loom guard: pattern `{pattern}` matches the thread root directory."
        for rel_name in rel_targets:
            abs_target = f"{abs_root_str}/{rel_name}"
            matched = bool(resolved_abs_pat) and fnmatch.fnmatchcase(abs_target, resolved_abs_pat)
            if not matched:
                if is_abs:
                    matched = fnmatch.fnmatchcase(abs_target, pat_lower)
                elif base == cand_root:
                    matched = _match_pat(rel_name, pat_lower)
                elif base.is_relative_to(cand_root):
                    rel_pat = posixpath.normpath(f"{base.relative_to(cand_root).as_posix().lower()}/{pat_lower}")
                    matched = _match_pat(rel_name, rel_pat)
                elif cand_root.is_relative_to(base):
                    child_target = f"{cand_root.relative_to(base).as_posix().lower()}/{rel_name}"
                    matched = fnmatch.fnmatchcase(child_target, pat_lower) or _match_pat(rel_name, pat_lower)
            if matched:
                if rel_name.startswith(".loom"):
                    return f"Loom guard: pattern `{pattern}` matches Loom-managed {rel_name}."
                return (
                    f"Loom guard: pattern `{pattern}` matches sealed {rel_name}. "
                    "Only the researcher edits CHARTER.md or loom.toml (and then runs `loom seal`)."
                )

    if contain_in_root and root is not None:
        parts = pattern.replace("\\", "/").split("/")
        prefix_parts = []
        seen_glob = False
        for part in parts:
            if any(ch in part for ch in "*?["):
                seen_glob = True
            elif seen_glob and part == "..":
                return (
                    f"Loom guard: pattern `{pattern}` uses `..` after a wildcard and may escape "
                    f"thread root ({root.name})."
                )
            if not seen_glob:
                prefix_parts.append(part)
        prefix = ("/" + "/".join(p for p in prefix_parts if p)) if is_abs else ("/".join(prefix_parts) or ".")
        concrete_parts = ["_g" if any(ch in p for ch in "*?[") else p for p in parts]
        concrete = ("/" + "/".join(p for p in concrete_parts if p)) if is_abs else "/".join(concrete_parts)
        for base in (bases or [root]):
            for probe in (prefix, concrete):
                if not probe:
                    continue
                resolved, err = _resolve_path(probe, base)
                if err:
                    return err
                if resolved is not None and not resolved.is_relative_to(root):
                    return (
                        f"Loom guard: pattern `{pattern}` escapes thread root ({root.name}). "
                        "Operations may only modify files inside the thread root."
                    )
    return None


def _check_shell_target(
    raw: str,
    cwd: Path,
    root: Path | None,
    is_sealed: bool,
    *,
    protect_root: bool = False,
    contain_in_root: bool = True,
    allow_safe_device: bool = False,
    allow_dash_prefix: bool = False,
    unlink_only: bool = False,
    mutating_out: list[tuple[Path, bool, bool]] | None = None,
    creating: bool = False,
    deleting: bool = False,
) -> str | None:
    if "\x00" in raw:
        return "Loom guard: NUL byte is not allowed in path or command."
    for cand in _expand_braces(raw):
        reason = _protected_reason(
            cand, cwd, root, is_sealed,
            protect_root=protect_root, contain_in_root=contain_in_root,
            allow_safe_device=allow_safe_device, allow_dash_prefix=allow_dash_prefix,
            unlink_only=unlink_only,
        )
        if reason:
            return reason
        if any(ch in cand for ch in "*?["):
            g_reason = _glob_protected_reason(
                cand, [cwd], root, is_sealed,
                protect_root=protect_root, contain_in_root=contain_in_root,
            )
            if g_reason:
                return g_reason
        elif mutating_out is not None:
            cleaned = cand.strip().strip("'\"")
            if cleaned and (allow_dash_prefix or not cleaned.startswith("-")):
                if not (allow_safe_device and _is_safe_device(cleaned)):
                    resolved = _resolve_target(cwd, cleaned)
                    if resolved is not None:
                        mutating_out.append((resolved, creating, deleting))
    return None


# ---------------------------------------------------------------------------
# Generic CLI flag parser & quote-aware shell lexers
# ---------------------------------------------------------------------------

def _parse_cli_flags(
    args: list[str],
    *,
    short_val: str = "",
    opt_short_val: str = "",
    long_val: frozenset[str] = frozenset(),
    stop_at_positional: bool = False,
    stop_on_flags: frozenset[str] = frozenset(),
) -> tuple[list[tuple[str, str]], list[tuple[str, bool]]]:
    """Unified POSIX/GNU flag scanner returning ([(flag, val), ...], [(pos_arg, after_dash), ...]).

    `opt_short_val` lists short flags (e.g. `sed`/`perl` `-i`) whose remaining same-token chars
    are an optional attached suffix rather than separate flags or a next-token value.
    """
    flags: list[tuple[str, str]] = []
    pos: list[tuple[str, bool]] = []
    i, after_dash, n = 0, False, len(args)
    while i < n:
        a = args[i]
        if not after_dash and a == "--":
            after_dash = True
            i += 1
            if stop_at_positional:
                return flags, [(x, True) for x in args[i:]]
            continue
        if not after_dash and a.startswith("-") and a != "-":
            if a.startswith("--"):
                if "=" in a:
                    k, v = a.split("=", 1)
                    flags.append((k, v))
                    i += 1
                elif a in long_val:
                    flags.append((a, args[i + 1] if i + 1 < n else ""))
                    i += 2
                else:
                    flags.append((a, ""))
                    i += 1
                if stop_on_flags and flags[-1][0] in stop_on_flags:
                    return flags, [(x, False) for x in args[i:]]
                continue
            consumed_next, stopped = False, False
            for idx_c, ch in enumerate(a[1:]):
                key = f"-{ch}"
                if ch in short_val:
                    rest = a[2 + idx_c:]
                    if rest:
                        flags.append((key, rest))
                    else:
                        flags.append((key, args[i + 1] if i + 1 < n else ""))
                        consumed_next = True
                    stopped = key in stop_on_flags
                    break
                if ch in opt_short_val:
                    flags.append((key, a[2 + idx_c:]))
                    stopped = key in stop_on_flags
                    break
                flags.append((key, ""))
                if key in stop_on_flags:
                    stopped = True
                    break
            i += 2 if consumed_next else 1
            if stopped:
                return flags, [(x, False) for x in args[i:]]
            continue
        if stop_at_positional:
            return flags, [(x, after_dash) for x in args[i:]]
        pos.append((a, after_dash))
        i += 1
    return flags, pos


def _decode_ansi_c_quotes(text: str) -> str:
    """Decode bash/zsh ANSI-C `$'...'` literals into standard quoted strings for accurate lexing."""
    if "$'" not in text:
        return text

    def _unescape(body: str) -> str:
        def _repl(m: re.Match) -> str:
            if m.group(1):
                return chr(int(m.group(1), 16))
            if m.group(2):
                return chr(int(m.group(2), 16))
            if m.group(3):
                return chr(int(m.group(3), 8) & 0xFF)
            return _ANSI_C_SIMPLE[m.group(4)]
        return _ANSI_C_ESC_RE.sub(_repl, body)

    out: list[str] = []
    quote: str | None = None
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if quote == "'":
            out.append(ch)
            if ch == "'":
                quote = None
            i += 1
            continue
        if quote == '"':
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
            else:
                if ch == '"':
                    quote = None
                i += 1
            continue
        if ch == "\\" and i + 1 < n:
            out.extend((ch, text[i + 1]))
            i += 2
            continue
        if text[i:i + 2] == "$'":
            j = i + 2
            body: list[str] = []
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    body.extend((text[j], text[j + 1]))
                    j += 2
                    continue
                if text[j] == "'":
                    j += 1
                    break
                body.append(text[j])
                j += 1
            decoded = _unescape("".join(body))
            out.append(shlex.quote(decoded))
            i = j
            continue
        if ch in ("'", '"'):
            quote = ch
        out.append(ch)
        i += 1
    return "".join(out)


def _is_loom_cli_segment(tokens: list[str], cwd: Path) -> bool:
    """Return True only for the genuine `loom` CLI or the canonical `loom.py`/`hooks.py` scripts."""
    if not tokens:
        return False
    tok0 = tokens[0]
    if tok0 == "loom":
        return True
    first = Path(tok0).name.lower()
    if first.startswith("python") and len(tokens) >= 2:
        script_dir = Path(__file__).resolve().parent
        resolved = _resolve_target(cwd, tokens[1])
        if resolved is not None and resolved in (script_dir / "loom.py", script_dir / "hooks.py"):
            return True
    return False


def _split_shell(text: str, *, mode: str = "segments") -> list[str]:
    """Quote-, escape-, and paren-depth-aware shell splitter (`segments` or `pipeline`)."""
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    paren_depth = 0
    brace_depth = 0
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if quote == "'":
            buf.append(ch)
            if ch == "'":
                quote = None
            i += 1
            continue
        if quote == '"':
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(text[i + 1])
                i += 2
            else:
                if ch == '"':
                    quote = None
                i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.extend((ch, text[i + 1]))
            i += 2
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
        elif ch == "{" and (i == 0 or text[i - 1] in (" ", "\t", "\n", ";", "&", "|", "(")) and i + 1 < n and text[i + 1] in (" ", "\t", "\n"):
            brace_depth += 1
        elif ch == "}" and brace_depth > 0:
            brace_depth -= 1
        elif paren_depth == 0 and brace_depth == 0:
            if mode == "segments":
                if text[i:i + 2] in ("&&", "||"):
                    parts.append("".join(buf))
                    buf = []
                    i += 2
                    continue
                if ch in (";", "\n"):
                    parts.append("".join(buf))
                    buf = []
                    i += 1
                    continue
                if ch == "&":
                    prev_ch = text[i - 1] if i > 0 else ""
                    next_ch = text[i + 1] if i + 1 < n else ""
                    if prev_ch not in (">", "<") and next_ch != ">":
                        parts.append("".join(buf))
                        buf = []
                        i += 1
                        continue
            elif mode == "pipeline" and ch == "|" and (i == 0 or text[i - 1] != ">") and text[i:i + 2] != "||":
                parts.append("".join(buf))
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    if buf:
        parts.append("".join(buf))
    return parts


def _extract_substitutions(text: str) -> list[str]:
    """Extract `$(...)`, `` `...` ``, `<(...)`, `>(...)` bodies, skipping single-quoted literals."""
    subs: list[str] = []
    quote: str | None = None
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if quote == "'":
            if ch == "'":
                quote = None
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if quote is None and ch == "#" and (i == 0 or text[i - 1] in (" ", "\t", ";", "\n")):
            break
        if ch in ("'", '"') and (quote is None or quote == ch):
            quote = None if quote == ch else ch
            i += 1
            continue
        if ch == "`":
            j, body = i + 1, []
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    body.append(text[j + 1])
                    j += 2
                elif text[j] == "`":
                    j += 1
                    break
                else:
                    body.append(text[j])
                    j += 1
            if content := "".join(body).strip():
                subs.append(content)
            i = j
            continue
        is_cmd_sub = ch == "$" and text[i:i + 2] == "$(" and text[i:i + 3] != "$(("
        is_proc_sub = quote is None and ch in ("<", ">") and i + 1 < n and text[i + 1] == "("
        if is_cmd_sub or is_proc_sub:
            j, depth, sq = i + 2, 1, None
            while j < n and depth > 0:
                sch = text[j]
                if sq == "'":
                    if sch == "'":
                        sq = None
                elif sch == "\\" and j + 1 < n:
                    j += 2
                    continue
                elif sch in ("'", '"') and (sq is None or sq == sch):
                    sq = None if sq == sch else sch
                elif sq is None:
                    if sch == "(":
                        depth += 1
                    elif sch == ")":
                        depth -= 1
                        if depth == 0:
                            break
                j += 1
            if content := text[i + 2:j].strip():
                subs.append(content)
            i = j + 1 if j < n else n
            continue
        i += 1
    return subs


def _extract_redirect_targets(segment: str) -> list[str]:
    """Extract unquoted shell output-redirection targets while honoring quotes and substitutions."""
    targets: list[str] = []
    quote: str | None = None
    i, n = 0, len(segment)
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
            else:
                if ch == '"':
                    quote = None
                i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "#" and (i == 0 or segment[i - 1] in (" ", "\t")):
            break
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if segment[i:i + 2] == ">(":
            i += 2
            continue
        if segment[i:i + 3] == "&>>":
            op, i = "&>>", i + 3
        elif segment[i:i + 2] in (">>", ">|", "<>", "&>", ">&"):
            op, i = segment[i:i + 2], i + 2
        elif ch == ">":
            op, i = ">", i + 1
        else:
            i += 1
            continue
        while i < n and segment[i] in (" ", "\t"):
            i += 1
        if segment[i:i + 2] == ">(":
            continue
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
            elif segment[i:i + 2] == "$(":
                depth, j = 1, i + 2
                while j < n and depth > 0:
                    depth += (segment[j] == "(") - (segment[j] == ")")
                    j += 1
                word_chars.append(segment[i:j])
                i = j
            elif wch == "`":
                j = i + 1
                while j < n and segment[j] != "`":
                    j += 1
                word_chars.append(segment[i:j + 1])
                i = min(n, j + 1)
            elif wch in (" ", "\t", "\r", "\n", ";", "|", "&", "<", ">", "(", ")"):
                break
            elif wch == "\\" and i + 1 < n:
                word_chars.append(segment[i + 1])
                i += 2
            elif wch in ("'", '"'):
                wquote = wch
                i += 1
            else:
                word_chars.append(wch)
                i += 1
        word = "".join(word_chars)
        if word and not (op == ">&" and (word == "-" or word.isdigit())):
            targets.append(word)
    return targets


def _extract_sub_emitted_paths(text: str) -> list[str]:
    """Extract literal path-like strings emitted by simple `$(echo ...)` / `$(printf ...)`."""
    emitted: list[str] = []
    for sub_body in _extract_substitutions(text):
        sub_toks = _shlex_split_loose(sub_body)
        if sub_toks and Path(sub_toks[0]).name.lower() in ("echo", "printf"):
            for st in sub_toks[1:]:
                if st.startswith("-") or st.startswith("%"):
                    continue
                for piece in st.replace("\\n", "\n").replace("\\0", "\n").splitlines():
                    if piece.strip():
                        emitted.append(piece.strip())
    return emitted


def _expand_token_candidates(
    token: str,
    shell_vars: dict[str, str],
    loop_vars: dict[str, list[str]],
    cur_cwd: Path,
) -> list[str]:
    """Expand tracked variables (`$HOME`, `$PWD`, assigned/loop vars) and `$(echo/printf ...)`."""
    results = [token]
    for var_name, values in loop_vars.items():
        if f"${var_name}" in token or f"${{{var_name}}}" in token:
            results = [
                b.replace(f"${{{var_name}}}", v).replace(f"${var_name}", v)
                for b in results for v in values[:MAX_BRACE_EXPANSIONS]
            ][:MAX_BRACE_EXPANSIONS]

    env_defaults = {
        "HOME": str(Path.home()),
        "PWD": str(cur_cwd),
        "TMPDIR": os.environ.get("TMPDIR") or tempfile.gettempdir(),
    }
    for env_k in ("LOOM_SCRATCH", "LOOM_ROOT"):
        if env_v := os.environ.get(env_k):
            env_defaults[env_k] = env_v
    merged = {**env_defaults, **shell_vars}
    final: list[str] = []
    for item in results:
        replaced = _VAR_REF_RE.sub(lambda m: merged.get(m.group(1) or m.group(2), m.group(0)), item)
        final.append(replaced)
        empty_sub = _VAR_REF_RE.sub(lambda m: merged.get(m.group(1) or m.group(2), ""), item)
        if empty_sub and empty_sub != replaced:
            final.append(empty_sub)
        final.extend(_extract_sub_emitted_paths(replaced))
    return final


def _unwrap_shell_wrappers(tokens: list[str], cwd: Path) -> tuple[list[str], Path, dict[str, str]]:
    """Strip shell keywords, env assignments, and wrapper commands, returning (tokens, cwd, env)."""
    toks = list(tokens)
    stage_cwd = cwd
    inline_env: dict[str, str] = {}
    for _ in range(16):
        while toks:
            if toks[0] in _CONTROL_PREFIXES:
                toks = toks[1:]
                continue
            m = _ENV_ASSIGN_RE.fullmatch(toks[0])
            if m:
                inline_env[m.group(1)] = m.group(2)
                toks = toks[1:]
                continue
            break
        if not toks:
            return [], stage_cwd, inline_env
        head = Path(toks[0]).name.lower()

        if head == "env":
            # `env` supports `-S`/`--split-string`, `-C`/`--chdir`, `-u`, and inline `K=V`.
            cur = toks[1:]
            for _ in range(8):
                flags, rest = _parse_cli_flags(
                    cur, short_val="uSC", long_val=frozenset({"--unset", "--split-string", "--chdir"}),
                    stop_at_positional=True, stop_on_flags=frozenset({"-S", "--split-string"}),
                )
                split_val: str | None = None
                for k, v in flags:
                    if k in ("-C", "--chdir") and v:
                        stage_cwd = _resolve_dir(v, stage_cwd)
                    elif k in ("-S", "--split-string"):
                        split_val = v
                tail = [x for x, _ in rest]
                if split_val is not None:
                    cur = _shlex_split_loose(split_val) + tail
                    continue
                while tail and (m := _ENV_ASSIGN_RE.fullmatch(tail[0])):
                    inline_env[m.group(1)] = m.group(2)
                    tail = tail[1:]
                    # Flags may follow VAR=val in GNU env, so re-scan if next starts with '-'.
                    if tail and tail[0].startswith("-") and tail[0] != "-":
                        cur = tail
                        break
                else:
                    toks = tail
                    break
            continue

        if head == "command":
            flags, rest = _parse_cli_flags(toks[1:], stop_at_positional=True)
            if any(k in ("-v", "-V") for k, _ in flags):
                return [], stage_cwd, inline_env
            toks = [x for x, _ in rest]
            continue

        if head == "flock":
            flags, rest = _parse_cli_flags(
                toks[1:], short_val="cwE",
                long_val=frozenset({"--command", "--timeout", "--conflict-exit-code"}),
                stop_at_positional=True,
            )
            cmd_val = next((v for k, v in flags if k in ("-c", "--command") and v), "")
            tail = [x for x, _ in rest]
            if cmd_val:
                toks = ["sh", "-c", cmd_val]
            elif len(tail) >= 3 and tail[1] in ("-c", "--command"):
                toks = ["sh", "-c", tail[2]]
            else:
                toks = tail[1:] if tail else []
            continue

        spec = _WRAPPER_SPECS.get(head)
        if spec is not None:
            short_v, long_v, skip_pos, chdir_ch = spec
            flags, rest = _parse_cli_flags(toks[1:], short_val=short_v, long_val=long_v, stop_at_positional=True)
            for k, v in flags:
                if chdir_ch and k in (f"-{chdir_ch}", "--chdir") and v:
                    stage_cwd = _resolve_dir(v, stage_cwd)
            tail = [x for x, _ in rest]
            has_pid = any(k in ("-p", "--pid", "-c", "--cpu-list") for k, _ in flags)
            if skip_pos and not (head in ("taskset", "chrt") and has_pid):
                tail = tail[skip_pos:]
            toks = tail
            continue

        break
    return toks, stage_cwd, inline_env


# ---------------------------------------------------------------------------
# Command-specific target extractors (mutating, in-place, git, find, xargs, inline)
# ---------------------------------------------------------------------------

def _extract_mutating_cmd_targets(cmd_name: str, args: list[str]) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]]:
    """Return (full_check_targets, protected_only_targets) as [(arg, allow_dash_prefix), ...]."""
    short_v, long_v = _CMD_VALUE_FLAGS.get(cmd_name, ("", frozenset()))
    flags, pos = _parse_cli_flags(args, short_val=short_v, long_val=long_v)
    target_dirs = [(v, True) for k, v in flags if k in ("-t", "--target-directory") and v]
    is_sym = cmd_name == "ln" and any(k in ("-s", "--symbolic") for k, _ in flags)
    has_ref = any(k == "--reference" for k, _ in flags)

    if cmd_name in ("cp", "install"):
        return (target_dirs if target_dirs else pos[-1:]), []
    if cmd_name == "mv":
        return pos + target_dirs, []
    if cmd_name == "ln":
        if is_sym:
            return (target_dirs if target_dirs else (pos[-1:] if len(pos) >= 2 else pos)), pos
        return pos + target_dirs, []
    if cmd_name in ("chmod", "chown", "chflags"):
        return (pos, []) if (has_ref or len(pos) <= 1) else (pos[1:], pos[:1])
    return pos + target_dirs, []


def _extract_inplace_targets(cmd_name: str, args: list[str]) -> list[str] | None:
    """If sed/perl/awk/ruby is invoked with an in-place flag, return its target file args."""
    if cmd_name in ("sed", "gsed"):
        flags, pos_pairs = _parse_cli_flags(
            args, short_val="ef", opt_short_val="i", long_val=frozenset({"--expression", "--file"}),
        )
        if not any(k in ("-i", "--in-place") for k, _ in flags):
            return None
        bare_i = any(k == "-i" and v == "" for k, v in flags)
        has_expr = any(k in ("-e", "-f", "--expression", "--file") for k, _ in flags)
        pos = [p for p, _ in pos_pairs]
        if has_expr or not pos:
            return pos
        if bare_i and len(pos) >= 3 and (pos[0] == "" or (pos[0].startswith(".") and not pos[0].startswith(("..", "./", ".loom")))):
            return pos[2:]
        return pos[1:] if len(pos) >= 2 else pos

    if cmd_name in ("perl", "ruby"):
        val_chars = "eEIMmFdDx0" if cmd_name == "perl" else "eIrCF"
        flags, pos_pairs = _parse_cli_flags(args, short_val=val_chars, opt_short_val="i")
        if not any(k == "-i" for k, _ in flags):
            return None
        has_expr = any(k in ("-e", "-E") for k, _ in flags)
        pos = [p for p, _ in pos_pairs]
        return pos if (has_expr or not pos) else (pos[1:] if len(pos) >= 2 else pos)

    if cmd_name in ("awk", "gawk", "mawk"):
        flags, pos_pairs = _parse_cli_flags(
            args, short_val="ifvF",
            long_val=frozenset({"--include", "--file", "--assign", "--field-separator"}),
        )
        def _is_awk_ip(val: str) -> bool:
            low = val.strip().lower()
            return low in ("inplace", "inplace.awk") or low.endswith(("/inplace", "/inplace.awk"))
        if not any(k in ("-i", "--include") and _is_awk_ip(v) for k, v in flags):
            return None
        has_f = any(k in ("-f", "--file") for k, _ in flags)
        pos = [p for p, _ in pos_pairs]
        return pos if (has_f or not pos) else (pos[1:] if len(pos) >= 2 else pos)

    return None


def _strip_git_pathspec_magic(raw_path: str) -> tuple[str, bool]:
    s = raw_path.strip().strip("'\"")
    is_top = False
    while s.startswith(":"):
        if s.startswith(":("):
            end = s.find(")")
            if end == -1:
                break
            if "top" in [part.strip().lower() for part in s[2:end].split(",")]:
                is_top = True
            s = s[end + 1:]
        elif s.startswith(":/"):
            is_top, s = True, s[2:]
        else:
            break
    return s, is_top


def _git_path_protected_reason(
    raw_path: str,
    bases: list[Path],
    root: Path | None,
    is_sealed: bool,
    *,
    protect_root: bool = True,
    mutating_out: list[tuple[Path, bool, bool]] | None = None,
    creating: bool = False,
    deleting: bool = False,
    work_trees: set[Path] | None = None,
) -> str | None:
    if "\x00" in raw_path:
        return "Loom guard: NUL byte is not allowed in path or command."
    clean_path, is_top = _strip_git_pathspec_magic(raw_path)
    if not clean_path:
        if not is_top:
            return None
        clean_path = "."
    resolve_bases = list(bases)
    if is_top:
        top_bases: list[Path] = []
        wt_set = work_trees or set()
        found_git_top = False
        for base in bases:
            if base in wt_set:
                cands = [base]
            else:
                git_top = _find_git_toplevel(base)
                if git_top is not None:
                    found_git_top = True
                    cands = [git_top]
                else:
                    cands = [base, _find_thread_root(base)]
            for cand in cands:
                if cand is not None and cand not in top_bases:
                    top_bases.append(cand)
        if not found_git_top and root is not None and root not in top_bases:
            top_bases.append(root)
        resolve_bases = top_bases
    for base in resolve_bases:
        b_root = _find_thread_root(base)
        active_root = root if root is not None else b_root
        if b_root is not None and b_root != active_root:
            r_other = _protected_reason(
                clean_path, base, b_root, (b_root / ".loom" / "seal.json").is_file(),
                protect_root=protect_root, contain_in_root=False,
            )
            if r_other:
                return r_other
        active_sealed = (active_root / ".loom" / "seal.json").is_file() if active_root is not None else is_sealed
        reason = _protected_reason(
            clean_path, base, active_root, active_sealed, protect_root=protect_root, contain_in_root=True,
        )
        if reason:
            return reason
        if mutating_out is not None and not any(ch in clean_path for ch in "*?["):
            resolved = _resolve_target(base, clean_path)
            if resolved is not None:
                mutating_out.append((resolved, creating, deleting))
    return _glob_protected_reason(
        clean_path, resolve_bases, root, is_sealed, protect_root=protect_root, contain_in_root=True,
    )


def _bases_in_sealed_scope(bases: list[Path], root: Path | None, is_sealed: bool) -> bool:
    for base in bases:
        b_root = _find_thread_root(base)
        if b_root is not None and (b_root / ".loom" / "seal.json").is_file():
            return True
        if root is not None and is_sealed and root.is_relative_to(base):
            return True
    return False


def _git_protected_reason(
    args: list[str],
    cwd: Path,
    root: Path | None,
    is_sealed: bool,
    *,
    extra_env: dict[str, str] | None = None,
    mutating_out: list[tuple[Path, bool, bool]] | None = None,
) -> str | None:
    """Block destructive git commands that mutate sealed files, .loom/, or escape thread root."""
    gflags, rest = _parse_cli_flags(args, short_val="Cc", long_val=_GIT_GLOBAL_LONG, stop_at_positional=True)
    if not rest:
        return None
    git_cwd = cwd
    raw_work_trees: list[tuple[str, Path]] = []
    if extra_env and extra_env.get("GIT_WORK_TREE"):
        raw_work_trees.append((extra_env["GIT_WORK_TREE"], cwd))
    for k, v in gflags:
        if k == "-C" and v:
            git_cwd = _resolve_dir(v, git_cwd)
        elif k == "--work-tree" and v:
            raw_work_trees.append((v, git_cwd))

    subcmd = rest[0][0].lower()
    sub_args = [x for x, _ in rest[1:]]
    check_bases = [git_cwd]
    wt_bases: set[Path] = set()
    for raw_wt, seen_cwd in raw_work_trees:
        for base in (seen_cwd, git_cwd):
            wt_path = _resolve_dir(raw_wt, base)
            wt_bases.add(wt_path)
            if wt_path not in check_bases:
                check_bases.append(wt_path)

    in_thread = root is not None or _bases_in_sealed_scope(check_bases, root, is_sealed)

    if subcmd == "reset":
        pre_dash = sub_args[:sub_args.index("--")] if "--" in sub_args else sub_args
        if ("--hard" in pre_dash or "--merge" in pre_dash) and _bases_in_sealed_scope(check_bases, root, is_sealed):
            return (
                "Loom guard: `git reset --hard/--merge` is blocked inside a sealed thread because "
                "it can overwrite sealed CHARTER.md or loom.toml."
            )
        return None

    if subcmd in ("rm", "mv"):
        sflags, spos = _parse_cli_flags(sub_args, long_val=frozenset({"--pathspec-from-file"}))
        if in_thread and any(k == "--pathspec-from-file" for k, _ in sflags):
            return f"Loom guard: `git {subcmd} --pathspec-from-file` is blocked inside a Loom thread."
        for p, _ in spos:
            reason = _git_path_protected_reason(
                p, check_bases, root, is_sealed,
                mutating_out=mutating_out, creating=(subcmd == "mv"), deleting=True, work_trees=wt_bases,
            )
            if reason:
                return reason
        return None

    if subcmd in ("checkout", "switch"):
        dash_idx = sub_args.index("--") if "--" in sub_args else len(sub_args)
        sflags, spos = _parse_cli_flags(
            sub_args[:dash_idx], short_val="bBcC",
            long_val=frozenset({"--orphan", "--conflict", "--recurse-submodules", "--pathspec-from-file"}),
        )
        if in_thread and any(k == "--pathspec-from-file" for k, _ in sflags):
            return f"Loom guard: `git {subcmd} --pathspec-from-file` is blocked inside a Loom thread."
        if any(k in ("-f", "--force", "--discard-changes") for k, _ in sflags) and _bases_in_sealed_scope(check_bases, root, is_sealed):
            return (
                f"Loom guard: forced `git {subcmd} -f` is blocked inside a sealed thread because "
                "it can overwrite sealed CHARTER.md or loom.toml."
            )
        if subcmd == "switch":
            return None
        has_dash = dash_idx < len(sub_args)
        path_tokens = sub_args[dash_idx + 1:] if has_dash else [p for p, _ in spos]
        for p in path_tokens:
            reason = _git_path_protected_reason(
                p, check_bases, root, is_sealed,
                mutating_out=mutating_out if has_dash else None, creating=has_dash, work_trees=wt_bases,
            )
            if reason:
                return reason
        return None

    if subcmd == "restore":
        sflags, spos = _parse_cli_flags(
            sub_args, short_val="s",
            long_val=frozenset({"--source", "--conflict", "--pathspec-from-file"}),
        )
        if in_thread and any(k == "--pathspec-from-file" for k, _ in sflags):
            return "Loom guard: `git restore --pathspec-from-file` is blocked inside a Loom thread."
        fkeys = {k for k, _ in sflags}
        staged_only = bool(fkeys & {"--staged", "-S"}) and not (fkeys & {"--worktree", "-W"})
        for p, _ in spos:
            reason = _git_path_protected_reason(
                p, check_bases, root, is_sealed,
                mutating_out=None if staged_only else mutating_out, creating=not staged_only, work_trees=wt_bases,
            )
            if reason:
                return reason
        return None

    if subcmd == "clean":
        sflags, spos = _parse_cli_flags(sub_args, short_val="e", long_val=frozenset({"--exclude"}))
        if any(k in ("-n", "--dry-run") for k, _ in sflags):
            return None
        for p in ([p for p, _ in spos] or ["."]):
            reason = _git_path_protected_reason(
                p, check_bases, root, is_sealed, mutating_out=mutating_out, deleting=True, work_trees=wt_bases,
            )
            if reason:
                return reason
        return None

    return None


def _parse_find_command(args: list[str]) -> tuple[list[str], list[str], bool, list[list[str]], list[str]]:
    """Parse `find` args into (start_paths, name_patterns, has_delete, exec_cmds, output_files)."""
    start_paths, name_patterns, exec_cmds, output_files = [], [], [], []
    has_delete, negated_filter = False, False
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in ("-D", "-f") else 1
    while i < len(args) and not args[i].startswith("-") and args[i] not in ("(", "!", ",", ")"):
        start_paths.append(args[i])
        i += 1
    if not start_paths:
        start_paths = ["."]
    while i < len(args):
        a = args[i]
        if a == "-delete":
            has_delete = True
            i += 1
        elif a in ("!", "-not") and i + 1 < len(args) and args[i + 1] in ("-name", "-iname", "-path", "-ipath"):
            negated_filter = True
            i += 3
        elif a in ("-name", "-iname", "-path", "-ipath", "-wholename", "-iwholename") and i + 1 < len(args):
            name_patterns.append(args[i + 1])
            i += 2
        elif a in ("-fprint", "-fprint0", "-fls") and i + 1 < len(args):
            output_files.append(args[i + 1])
            i += 2
        elif a == "-fprintf" and i + 2 < len(args):
            output_files.append(args[i + 1])
            i += 3
        elif a in ("-exec", "-execdir", "-ok", "-okdir"):
            cmd_toks = []
            i += 1
            while i < len(args) and args[i] not in (";", "+"):
                cmd_toks.append(args[i])
                i += 1
            if cmd_toks:
                exec_cmds.append(cmd_toks)
            i += 1
        else:
            i += 1
    if negated_filter:
        name_patterns = []
    return start_paths, name_patterns, has_delete, exec_cmds, output_files


def _find_protected_reason(
    args: list[str], cwd: Path, root: Path | None, is_sealed: bool,
    *, depth: int, shell_vars: dict[str, str], loop_vars: dict[str, list[str]],
    mutating_out: list[tuple[Path, bool, bool]] | None,
) -> str | None:
    start_paths, name_patterns, has_delete, exec_cmds, output_files = _parse_find_command(args)
    for out_f in output_files:
        if r := _check_shell_target(out_f, cwd, root, is_sealed, allow_safe_device=True, mutating_out=mutating_out, creating=True):
            return r

    if has_delete:
        for sp in start_paths:
            if not name_patterns:
                if r := _check_shell_target(sp, cwd, root, is_sealed, protect_root=True, mutating_out=mutating_out, deleting=True):
                    return r
            else:
                if r := _check_shell_target(sp, cwd, root, is_sealed):
                    return r
                for pat in name_patterns:
                    joined = f"{sp.rstrip('/')}/{pat}" if "/" not in pat else pat
                    if r := _check_shell_target(joined, cwd, root, is_sealed, protect_root=True, mutating_out=mutating_out, deleting=True):
                        return r
                    if r := _glob_protected_reason(pat, [_resolve_dir(sp, cwd)], root, is_sealed, protect_root=True):
                        return r

    for cmd_toks in exec_cmds:
        substs = [
            (f"{sp.rstrip('/')}/{pat}" if "/" not in pat else pat)
            for sp in start_paths for pat in name_patterns
        ] if name_patterns else start_paths
        expanded = [
            tok.replace("{}", s) for tok in cmd_toks for s in (substs if "{}" in tok else [""])
        ]
        if r := _check_stage_tokens(
            expanded, "", cwd, root, is_sealed,
            depth=depth + 1, shell_vars=shell_vars, loop_vars=loop_vars, mutating_out=mutating_out,
        ):
            return r
    return None


def _xargs_protected_reason(
    args: list[str], stage: str, prev_stage: str, cwd: Path, root: Path | None, is_sealed: bool,
    *, depth: int, shell_vars: dict[str, str], loop_vars: dict[str, list[str]],
    mutating_out: list[tuple[Path, bool, bool]] | None,
) -> str | None:
    flags, rest = _parse_cli_flags(
        args, short_val="IJLnPsdEaR",
        long_val=frozenset({
            "--replace", "--max-lines", "--max-args", "--max-procs",
            "--max-chars", "--delimiter", "--eof", "--arg-file",
        }),
        stop_at_positional=True,
    )
    inner_toks = [x for x, _ in rest]
    if not inner_toks:
        return None
    replace_str = next((v for k, v in flags if k in ("-I", "-J", "--replace") and v), "")
    has_arg_file = any(k in ("-a", "--arg-file") for k, _ in flags)

    piped_targets: list[str] = []
    if prev_stage.strip():
        up_toks, up_cwd, _ = _unwrap_shell_wrappers(_shlex_split_loose(prev_stage), cwd)
        if up_toks:
            up_cmd, up_args = Path(up_toks[0]).name.lower(), up_toks[1:]
            if up_cmd in ("echo", "printf"):
                for u in up_args:
                    if not u.startswith("-") and not (up_cmd == "printf" and "%" in u):
                        piped_targets.extend(
                            p.strip() for p in u.replace("\\n", "\n").replace("\\0", "\n").splitlines() if p.strip()
                        )
            elif up_cmd == "ls":
                piped_targets.extend([u for u in up_args if not u.startswith("-")] or ["."])
            elif up_cmd == "find":
                sp, pats, _, _, _ = _parse_find_command(up_args)
                piped_targets.extend(
                    [(f"{s.rstrip('/')}/{pat}" if "/" not in pat else pat) for s in sp for pat in pats]
                    if pats else sp
                )
            if up_cwd != cwd:
                piped_targets = [
                    str(_resolve_dir(p, up_cwd)) if not any(c in p for c in "*?[") else p
                    for p in piped_targets
                ]

    # Block hidden-file `xargs -a paths.txt rm` / `xargs rm < paths.txt` inside a thread.
    unwrapped_inner, _, _ = _unwrap_shell_wrappers(inner_toks, cwd)
    inner_head = Path(unwrapped_inner[0]).name.lower() if unwrapped_inner else ""
    if root is not None and inner_head in DESTRUCTIVE_DIR_CMDS and (has_arg_file or ("<" in stage and not piped_targets)):
        return f"Loom guard: `xargs {inner_head}` reading dynamic target paths from a file is blocked inside a Loom thread."

    if replace_str and piped_targets:
        combined = [
            tok.replace(replace_str, pt)
            for tok in inner_toks for pt in (piped_targets if replace_str in tok else [""])
        ]
    else:
        combined = inner_toks + piped_targets

    return _check_stage_tokens(
        combined, "", cwd, root, is_sealed,
        depth=depth + 1, shell_vars=shell_vars, loop_vars=loop_vars, mutating_out=mutating_out,
    )


def _extra_cmd_protected_reason(
    cmd_name: str, args: list[str], cwd: Path, root: Path | None, is_sealed: bool,
    mutating_out: list[tuple[Path, bool, bool]] | None,
) -> str | None:
    """Guard `dd`, `rsync`, `tar`, `unzip`, `curl`, `wget`, `patch`, `ed`, `ex`."""
    if cmd_name == "dd":
        for arg in args:
            if arg.startswith("of="):
                if r := _check_shell_target(arg[3:], cwd, root, is_sealed, allow_safe_device=True, mutating_out=mutating_out, creating=True):
                    return r
        return None

    if cmd_name == "rsync":
        flags, pos = _parse_cli_flags(
            args, short_val="e", long_val=frozenset({
                "--rsh", "--exclude", "--include", "--exclude-from", "--include-from",
                "--files-from", "--log-file", "--compare-dest", "--copy-dest", "--link-dest",
                "--bwlimit", "--chmod", "--chown", "--backup-dir", "--suffix", "--temp-dir",
            }),
        )
        has_del = any(k == "--delete" or k.startswith("--delete-") for k, _ in flags)
        if len(pos) >= 2 and ":" not in pos[-1][0].split("/", 1)[0]:
            return _check_shell_target(
                pos[-1][0], cwd, root, is_sealed, protect_root=has_del,
                mutating_out=mutating_out, creating=True, deleting=has_del,
            )
        return None

    if cmd_name == "tar":
        flags, pos = _parse_cli_flags(args, short_val="Cf", long_val=frozenset({"--directory", "--file"}))
        fkeys = {k for k, _ in flags}
        legacy = pos[0][0] if (pos and pos[0][0].isalnum()) else ""
        is_extract = bool(fkeys & {"-x", "--extract", "--get"}) or "x" in legacy
        is_create = bool(fkeys & {"-c", "-r", "-u", "--create", "--append", "--update"}) or any(c in legacy for c in "cru")
        dest_dir = next((v for k, v in flags if k in ("-C", "--directory") and v), "")
        archive = next((v for k, v in flags if k in ("-f", "--file") and v), "")
        if not archive and legacy.endswith("f") and len(pos) >= 2:
            archive = pos[1][0]
        if is_extract:
            if r := _check_shell_target(dest_dir or ".", cwd, root, is_sealed, mutating_out=mutating_out, creating=True):
                return r
        if is_create and archive and archive != "-":
            return _check_shell_target(archive, cwd, root, is_sealed, mutating_out=mutating_out, creating=True)
        return None

    if cmd_name == "unzip":
        flags, _ = _parse_cli_flags(args, short_val="d")
        fkeys = {k for k, _ in flags}
        if not (fkeys & {"-l", "-t", "-v", "-p", "-Z"}):
            dest_dir = next((v for k, v in flags if k == "-d" and v), ".")
            return _check_shell_target(dest_dir, cwd, root, is_sealed, mutating_out=mutating_out, creating=True)
        return None

    if cmd_name in ("curl", "wget"):
        short_v, long_v = ("o", frozenset({"--output", "--output-dir"})) if cmd_name == "curl" else (
            "OP", frozenset({"--output-document", "--directory-prefix"}),
        )
        flags, _ = _parse_cli_flags(args, short_val=short_v, long_val=long_v)
        for k, v in flags:
            if k in ("-o", "--output", "--output-dir", "-O", "--output-document", "-P", "--directory-prefix"):
                if cmd_name == "curl" and k == "-O":
                    if r := _check_shell_target(".", cwd, root, is_sealed):
                        return r
                elif v and v != "-":
                    if r := _check_shell_target(v, cwd, root, is_sealed, allow_safe_device=True, mutating_out=mutating_out, creating=True):
                        return r
        return None

    if cmd_name == "patch":
        flags, pos = _parse_cli_flags(
            args, short_val="doiprbBYz",
            long_val=frozenset({"--directory", "--output", "--input", "--strip", "--reject-file"}),
        )
        patch_cwd = cwd
        targets = [p for p, _ in pos]
        for k, v in flags:
            if k in ("-d", "--directory") and v:
                if r := _check_shell_target(v, cwd, root, is_sealed):
                    return r
                patch_cwd = _resolve_dir(v, patch_cwd)
            elif k in ("-o", "--output") and v:
                targets.append(v)
        for t in targets:
            if r := _check_shell_target(t, patch_cwd, root, is_sealed, mutating_out=mutating_out, creating=True):
                return r
        return None

    if cmd_name in ("ed", "ex"):
        _, pos = _parse_cli_flags(args, short_val="pc")
        for p, _ in pos:
            if r := _check_shell_target(p, cwd, root, is_sealed, mutating_out=mutating_out, creating=True):
                return r
    return None


def _find_unquoted(text: str, needle: str) -> int:
    quote: str | None = None
    i, n, m = 0, len(text), len(needle)
    while i < n:
        ch = text[i]
        if quote == "'":
            if ch == "'":
                quote = None
            i += 1
        elif quote == '"':
            if ch == "\\" and i + 1 < n:
                i += 2
            else:
                if ch == '"':
                    quote = None
                i += 1
        elif ch == "\\" and i + 1 < n:
            i += 2
        elif ch in ("'", '"'):
            quote = ch
            i += 1
        elif text[i:i + m] == needle:
            return i
        else:
            i += 1
    return -1


def _extract_stdin_payload(stage: str, prev_stage: str, rest_segments: list[str], cwd: Path) -> str:
    """Extract code/commands forwarded via `<<<` here-string, `<<` heredoc, or piped `echo`/`printf`."""
    parts: list[str] = []
    if stage:
        hs_idx = _find_unquoted(stage, "<<<")
        if hs_idx != -1:
            toks = _shlex_split_loose(stage[hs_idx + 3:].strip())
            if toks:
                parts.append(toks[0])
        elif _find_unquoted(stage, "<<") != -1 and rest_segments:
            parts.append("\n".join(rest_segments))
    if prev_stage.strip():
        if _find_unquoted(prev_stage, "<<<") == -1 and _find_unquoted(prev_stage, "<<") != -1 and rest_segments:
            parts.append("\n".join(rest_segments))
        up_toks, _, _ = _unwrap_shell_wrappers(_shlex_split_loose(prev_stage), cwd)
        if up_toks:
            up_cmd, up_args = Path(up_toks[0]).name.lower(), up_toks[1:]
            if up_cmd == "echo":
                idx = 0
                while idx < len(up_args) and up_args[idx].startswith("-") and len(up_args[idx]) >= 2 and set(up_args[idx][1:]) <= {"n", "e", "E"}:
                    idx += 1
                text = " ".join(up_args[idx:]).replace("\\n", "\n")
                if text.strip():
                    parts.append(text)
            elif up_cmd == "printf":
                pargs = up_args[1:] if up_args and up_args[0] == "--" else up_args
                if pargs:
                    fmt, rest_p = pargs[0], pargs[1:]
                    if "%" in fmt and rest_p:
                        rendered = fmt
                        for val in rest_p:
                            rendered = re.sub(r"%[+-]?\d*(?:\.\d+)?[sdfibxXo]", lambda _m, v=val: v, rendered, count=1)
                        text = rendered.replace("\\n", "\n")
                    else:
                        text = " ".join(pargs).replace("\\n", "\n")
                    if text.strip():
                        parts.append(text)
    return "\n".join(parts)


def _extract_inline_code(cmd_name: str, args: list[str], stage: str, rest_segments: list[str], prev_stage: str, cwd: Path) -> str:
    """Extract inline code from python/perl/ruby/node `-c`/`-e`/`--eval`, here-strings, heredocs, or pipes."""
    opt_v = ""
    if cmd_name.startswith(("python", "pypy")):
        short_v, long_v, code_keys, stop_keys = "cWXm", frozenset(), frozenset({"-c"}), frozenset({"-c", "-m"})
    elif cmd_name == "perl":
        short_v, opt_v, long_v, code_keys, stop_keys = "eEIFMmdDx", "i", frozenset(), frozenset({"-e", "-E"}), frozenset()
    elif cmd_name == "ruby":
        short_v, opt_v, long_v, code_keys, stop_keys = "eIrCF", "i", frozenset(), frozenset({"-e"}), frozenset()
    elif cmd_name in ("node", "nodejs", "bun"):
        short_v, long_v, code_keys, stop_keys = "eprC", frozenset({"--eval", "--print"}), frozenset({"-e", "-p", "--eval", "--print"}), frozenset()
    else:
        return ""
    flags, rest = _parse_cli_flags(
        args, short_val=short_v, opt_short_val=opt_v, long_val=long_v,
        stop_at_positional=True, stop_on_flags=stop_keys,
    )
    parts = [v for k, v in flags if k in code_keys and v]
    if not parts and not any(k == "-m" for k, _ in flags):
        if stdin_code := _extract_stdin_payload(stage, prev_stage, rest_segments, cwd):
            parts.append(stdin_code)
    return "\n".join(parts)


def _extract_code_literals(code_str: str) -> list[str]:
    lits = [next((g for g in groups if g), "") for groups in _QUOTED_LITERAL_RE.findall(code_str)]
    lits = [x for x in lits if x]
    for qw in re.findall(r"\bqw\s*\(([^)]+)\)", code_str):
        lits.extend(qw.split())
    return lits


def _inline_script_protected_reason(
    code_str: str, cwd: Path, root: Path | None, is_sealed: bool,
    *, depth: int, mutating_out: list[tuple[Path, bool, bool]] | None,
    force_code_out: set[Path] | None = None,
) -> str | None:
    if not code_str.strip():
        return None
    if INLINE_SHELL_EXEC_RE.search(code_str):
        for list_body in _SUBPROCESS_LIST_RE.findall(code_str):
            if toks := _extract_code_literals(list_body):
                if r := _check_stage_tokens(
                    toks, "", cwd, root, is_sealed,
                    depth=depth + 1, shell_vars={}, loop_vars={}, mutating_out=mutating_out,
                    force_code_out=force_code_out,
                ):
                    return r
        for lit in _extract_code_literals(code_str):
            if any(ch in lit for ch in (" ", "/", ">", ";", "|", "&")):
                if r := _bash_protected_reason(
                    lit, cwd, root, is_sealed, _depth=depth + 1,
                    _mutating_out=mutating_out, _force_code_out=force_code_out,
                ):
                    return r

    if not INLINE_WRITE_RE.search(code_str):
        return None
    is_del = bool(INLINE_DELETE_RE.search(code_str))
    has_shebang = "#!" in code_str

    for lit in _extract_code_literals(code_str):
        if r := _protected_reason(lit, cwd, root, is_sealed, protect_root=is_del, contain_in_root=False, allow_safe_device=True):
            return r

    mut_code = _INLINE_READONLY_OPEN_RE.sub("", code_str)
    if root is not None and _INLINE_HOME_RE.search(mut_code):
        if r := _protected_reason(str(Path.home()), cwd, root, is_sealed, protect_root=is_del, contain_in_root=True):
            return r
    for lit in _extract_code_literals(mut_code):
        if r := _protected_reason(lit, cwd, root, is_sealed, protect_root=is_del, contain_in_root=True, allow_safe_device=True):
            return r
        if mutating_out is not None and not lit.startswith("-") and not _is_safe_device(lit) and any(c in lit for c in "/.\\"):
            if (resolved := _resolve_target(cwd, lit)) is not None:
                mutating_out.append((resolved, not is_del or "write" in code_str.lower() or "open" in code_str.lower(), is_del))
                if has_shebang and force_code_out is not None:
                    force_code_out.add(resolved)
    return None


def _stage_writes_shebang(stage: str, prev_stage: str, rest_segments: list[str] | None) -> bool:
    return (
        "#!" in prev_stage
        or "#!" in stage
        or (_find_unquoted(stage, "<<") != -1 and any("#!" in s for s in (rest_segments or [])))
    )


def _mark_force_code(
    mutating_out: list[tuple[Path, bool, bool]] | None,
    before_len: int,
    force_code_out: set[Path] | None,
    cond: bool,
) -> None:
    if cond and force_code_out is not None and mutating_out is not None:
        for resolved_t, _c, _d in mutating_out[before_len:]:
            force_code_out.add(resolved_t)


def _is_exempt_rel(rel: Path, scratch_clean: str, ignored_dirs: set[str]) -> bool:
    rel_posix = rel.as_posix()
    if rel_posix.lower() == "state.md":
        return True
    if scratch_clean and (rel_posix == scratch_clean or rel_posix.startswith(scratch_clean + "/")):
        return True
    return bool(rel.parts and any(Path(*rel.parts[:i]).as_posix() in ignored_dirs for i in range(1, len(rel.parts) + 1)))


def _check_stage_tokens(
    raw_tokens: list[str], stage: str, cur_cwd: Path, root: Path | None, is_sealed: bool,
    *, depth: int, shell_vars: dict[str, str], loop_vars: dict[str, list[str]],
    mutating_out: list[tuple[Path, bool, bool]] | None,
    force_code_out: set[Path] | None = None,
    rest_segments: list[str] | None = None, prev_stage: str = "",
) -> str | None:
    tokens, stage_cwd, inline_env = _unwrap_shell_wrappers(raw_tokens, cur_cwd)
    if not tokens or _is_loom_cli_segment(tokens, stage_cwd) or depth > MAX_SHELL_DEPTH:
        return None

    local_vars = {**shell_vars, **inline_env} if inline_env else shell_vars
    cmd_name, raw_args = Path(tokens[0]).name.lower(), tokens[1:]

    def _expand_args(arg_list: list[str]) -> list[str]:
        return [c for a in arg_list for c in _expand_token_candidates(a, local_vars, loop_vars, stage_cwd)]

    if cmd_name in SUBSHELL_INTERPRETERS:
        # In POSIX shells, `-c` is a boolean option: after all flags and `--`,
        # rest[0] is the command string, rest[1] is $0, and rest[2:] are $1, $2, ...
        cleaned: list[str] = []
        j = 0
        while j < len(raw_args):
            if raw_args[j] == "+o":
                j += 2
            elif raw_args[j].startswith("+") and len(raw_args[j]) >= 2:
                j += 1
            else:
                cleaned.append(raw_args[j])
                j += 1
        flags, rest = _parse_cli_flags(cleaned, short_val="o", stop_at_positional=True)

        def _run_subshell(scripts: list[str], pos_args: list[str]) -> str | None:
            pos_vars = {str(i): v for i, v in enumerate(pos_args, 1)}
            if pos_args:
                pos_vars["@"] = pos_vars["*"] = " ".join(pos_args)
            merged_vars = {**local_vars, **pos_vars}
            for sc in scripts:
                if r := _bash_protected_reason(
                    sc, stage_cwd, root, is_sealed,
                    _depth=depth + 1, _vars=merged_vars,
                    _loop_vars=loop_vars, _mutating_out=mutating_out, _force_code_out=force_code_out,
                ):
                    return r
            return None

        if any(k == "-c" for k, _ in flags) and rest:
            return _run_subshell(
                _expand_token_candidates(rest[0][0], local_vars, loop_vars, stage_cwd),
                [x for x, _ in rest[2:]],
            )
        if stdin_script := _extract_stdin_payload(stage, prev_stage, rest_segments or [], stage_cwd):
            pos_args = [x for x, _ in rest if not x.startswith("<")] if any(k == "-s" for k, _ in flags) else []
            return _run_subshell([stdin_script], pos_args)
        return None

    if cmd_name == "eval":
        eval_cmd = " ".join(raw_args[1:] if raw_args and raw_args[0] == "--" else raw_args)
        if eval_cmd.strip():
            for exp_cmd in _expand_token_candidates(eval_cmd, local_vars, loop_vars, stage_cwd):
                if r := _bash_protected_reason(
                    exp_cmd, stage_cwd, root, is_sealed,
                    _depth=depth + 1, _vars=local_vars, _loop_vars=loop_vars,
                    _mutating_out=mutating_out, _force_code_out=force_code_out,
                ):
                    return r
        return None

    if cmd_name in MUTATING_CMDS:
        full_targets, prot_targets = _extract_mutating_cmd_targets(cmd_name, raw_args)
        for em in (_extract_sub_emitted_paths(stage) if stage else []):
            full_targets.append((em, False))
        is_del = cmd_name in DESTRUCTIVE_DIR_CMDS
        is_create = cmd_name not in ("rm", "rmdir", "unlink", "shred", "srm")
        writes_shebang = cmd_name in ("tee", "sponge") and _stage_writes_shebang(stage, prev_stage, rest_segments)
        for arg, allow_dash in full_targets:
            for cand in _expand_token_candidates(arg, local_vars, loop_vars, stage_cwd):
                before_len = len(mutating_out) if mutating_out is not None else 0
                if r := _check_shell_target(
                    cand, stage_cwd, root, is_sealed, protect_root=is_del,
                    allow_safe_device=(cmd_name in ("tee", "cp", "dd")), allow_dash_prefix=allow_dash,
                    unlink_only=(cmd_name in ("rm", "unlink")),
                    mutating_out=mutating_out, creating=is_create, deleting=is_del,
                ):
                    return r
                _mark_force_code(mutating_out, before_len, force_code_out, writes_shebang)
        for arg, allow_dash in prot_targets:
            for cand in _expand_token_candidates(arg, local_vars, loop_vars, stage_cwd):
                if r := _check_shell_target(cand, stage_cwd, root, is_sealed, contain_in_root=False, allow_dash_prefix=allow_dash):
                    return r
        return None

    inplace_targets = _extract_inplace_targets(cmd_name, raw_args)
    if inplace_targets is not None:
        inplace_shebang = "#!" in stage
        for arg in inplace_targets + (_extract_sub_emitted_paths(stage) if stage else []):
            for cand in _expand_token_candidates(arg, local_vars, loop_vars, stage_cwd):
                before_len = len(mutating_out) if mutating_out is not None else 0
                if r := _check_shell_target(cand, stage_cwd, root, is_sealed, mutating_out=mutating_out, creating=True):
                    return r
                _mark_force_code(mutating_out, before_len, force_code_out, inplace_shebang)
        if cmd_name in ("perl", "ruby"):
            code_str = _extract_inline_code(cmd_name, raw_args, stage, rest_segments or [], prev_stage, stage_cwd)
            if code_str:
                return _inline_script_protected_reason(
                    code_str, stage_cwd, root, is_sealed, depth=depth,
                    mutating_out=mutating_out, force_code_out=force_code_out,
                )
        return None

    if cmd_name == "git":
        return _git_protected_reason(_expand_args(raw_args), stage_cwd, root, is_sealed, extra_env=local_vars, mutating_out=mutating_out)
    if cmd_name == "find":
        return _find_protected_reason(
            _expand_args(raw_args), stage_cwd, root, is_sealed,
            depth=depth, shell_vars=local_vars, loop_vars=loop_vars, mutating_out=mutating_out,
        )
    if cmd_name == "xargs":
        return _xargs_protected_reason(
            raw_args, stage, prev_stage, stage_cwd, root, is_sealed,
            depth=depth, shell_vars=local_vars, loop_vars=loop_vars, mutating_out=mutating_out,
        )
    if cmd_name in ("dd", "rsync", "tar", "unzip", "curl", "wget", "patch", "ed", "ex"):
        before_len = len(mutating_out) if mutating_out is not None else 0
        if reason := _extra_cmd_protected_reason(cmd_name, _expand_args(raw_args), stage_cwd, root, is_sealed, mutating_out):
            return reason
        _mark_force_code(
            mutating_out, before_len, force_code_out,
            cmd_name == "dd" and _stage_writes_shebang(stage, prev_stage, rest_segments),
        )
        return None

    if code_str := _extract_inline_code(cmd_name, raw_args, stage, rest_segments or [], prev_stage, stage_cwd):
        return _inline_script_protected_reason(
            code_str, stage_cwd, root, is_sealed, depth=depth,
            mutating_out=mutating_out, force_code_out=force_code_out,
        )
    return None


def _strip_outer_group(seg: str) -> str | None:
    """If `seg` starts with a subshell `(...)` or group `{ ... }` (even with trailing redirects), return inner."""
    s = seg.strip()
    if len(s) < 2:
        return None
    if s[0] == "(":
        open_c, close_c = "(", ")"
    elif s[0] == "{" and s[1] in (" ", "\t", "\n"):
        open_c, close_c = "{", "}"
    else:
        return None
    depth, quote = 0, None
    for idx, ch in enumerate(s):
        if quote == "'":
            if ch == "'":
                quote = None
            continue
        if quote == '"':
            if ch == '"':
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == open_c:
            depth += 1
        elif ch == close_c:
            depth -= 1
            if depth == 0:
                tail = s[idx + 1:].strip()
                # Allow empty tail or trailing redirections (`> /dev/null`, `2>&1`).
                if not tail or tail[0] in (">", "<", "&") or tail[0].isdigit():
                    return s[1:idx].strip()
                return None
    return None


def _bash_protected_reason(
    command: str,
    cwd: Path,
    root: Path | None,
    is_sealed: bool,
    *,
    _depth: int = 0,
    _vars: dict[str, str] | None = None,
    _loop_vars: dict[str, list[str]] | None = None,
    _mutating_out: list[tuple[Path, bool, bool]] | None = None,
    _force_code_out: set[Path] | None = None,
) -> str | None:
    if "\x00" in command:
        return "Loom guard: NUL byte is not allowed in path or command."
    if not command.strip() or _depth > MAX_SHELL_DEPTH:
        return None

    decoded = _decode_ansi_c_quotes(command)
    if "\x00" in decoded:
        return "Loom guard: NUL byte is not allowed in path or command."

    cur_cwd = cwd
    dir_stack: list[Path] = []
    shell_vars = dict(_vars or {})
    loop_vars = {k: list(v) for k, v in (_loop_vars or {}).items()}
    segments = _split_shell(decoded, mode="segments")

    for seg_idx, segment in enumerate(segments):
        seg = segment.strip()
        if not seg or seg.startswith("#"):
            continue

        for sub_body in _extract_substitutions(seg):
            if r := _bash_protected_reason(
                sub_body, cur_cwd, root, is_sealed,
                _depth=_depth + 1, _vars=shell_vars, _loop_vars=loop_vars,
                _mutating_out=_mutating_out, _force_code_out=_force_code_out,
            ):
                return r

        seg_has_shebang = _stage_writes_shebang(seg, "", segments[seg_idx + 1:])
        for target in _extract_redirect_targets(seg):
            for cand in _expand_token_candidates(target, shell_vars, loop_vars, cur_cwd):
                before_len = len(_mutating_out) if _mutating_out is not None else 0
                if r := _check_shell_target(
                    cand, cur_cwd, root, is_sealed, allow_safe_device=True,
                    mutating_out=_mutating_out, creating=True,
                ):
                    return r
                _mark_force_code(_mutating_out, before_len, _force_code_out, seg_has_shebang)

        if (inner := _strip_outer_group(seg)) is not None:
            if r := _bash_protected_reason(
                inner, cur_cwd, root, is_sealed,
                _depth=_depth + 1, _vars=shell_vars, _loop_vars=loop_vars,
                _mutating_out=_mutating_out, _force_code_out=_force_code_out,
            ):
                return r
            continue

        stages = _split_shell(seg, mode="pipeline")
        prev_stage = ""
        for stage_idx, stage in enumerate(stages):
            stage = stage.strip()
            if not stage:
                continue
            if (stage_inner := _strip_outer_group(stage)) is not None:
                if r := _bash_protected_reason(
                    stage_inner, cur_cwd, root, is_sealed,
                    _depth=_depth + 1, _vars=shell_vars, _loop_vars=loop_vars,
                    _mutating_out=_mutating_out, _force_code_out=_force_code_out,
                ):
                    return r
                prev_stage = stage
                continue

            tokens = _shlex_split_loose(stage)
            if not tokens:
                prev_stage = stage
                continue

            if len(stages) == 1:
                head_low = tokens[0].lower()
                if head_low in ("export", "local", "declare", "typeset", "readonly") or all(
                    _ENV_ASSIGN_RE.fullmatch(t) for t in tokens
                ):
                    assign_toks = tokens[1:] if head_low in ("export", "local", "declare", "typeset", "readonly") else tokens
                    for tok in assign_toks:
                        if not tok.startswith("-") and (m := _ENV_ASSIGN_RE.fullmatch(tok)):
                            shell_vars[m.group(1)] = m.group(2)
                    prev_stage = stage
                    continue
                if head_low == "for" and len(tokens) >= 4 and tokens[2] == "in":
                    loop_vars[tokens[1]] = list(tokens[3:])
                    prev_stage = stage
                    continue

            unwrapped, _, _ = _unwrap_shell_wrappers(tokens, cur_cwd)
            if unwrapped and len(stages) == 1:
                cmd0 = Path(unwrapped[0]).name.lower()
                if cmd0 in ("cd", "pushd"):
                    dest_arg = next((a for a in unwrapped[1:] if not a.startswith("-")), "")
                    if cmd0 == "pushd":
                        dir_stack.append(cur_cwd)
                    if not dest_arg:
                        cur_cwd = Path.home().resolve()
                    elif dest_arg != "-":
                        cands = _expand_token_candidates(dest_arg, shell_vars, loop_vars, cur_cwd)
                        resolved_cands = [_resolve_dir(c, cur_cwd) for c in cands]
                        cur_cwd = next(
                            (d for d in resolved_cands if root is not None and not d.is_relative_to(root)),
                            resolved_cands[0],
                        )
                    prev_stage = stage
                    continue
                if cmd0 == "popd":
                    if dir_stack:
                        cur_cwd = dir_stack.pop()
                    prev_stage = stage
                    continue

            if r := _check_stage_tokens(
                tokens, stage, cur_cwd, root, is_sealed,
                depth=_depth, shell_vars=shell_vars, loop_vars=loop_vars,
                mutating_out=_mutating_out, force_code_out=_force_code_out,
                rest_segments=segments[seg_idx + 1:], prev_stage=prev_stage if stage_idx > 0 else "",
            ):
                return r
            prev_stage = stage
    return None


def check_shell_command(
    command: str,
    root: Path,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    stepback: bool = False,
    scratch_dir: Path | None = None,
    ignored_dirs: set[str] | frozenset[str] | None = None,
) -> str | None:
    """Canonical single-source-of-truth shell command containment & stepback guard.

    Shared by interactive lifecycle hooks (`handle_pre_tool_use`) and headless direct-API
    `run_shell` (`agents.py`). Returns a human-readable deny reason string, or `None` if allowed.
    """
    if not isinstance(command, str) or not command.strip():
        return None
    root_resolved = Path(root).expanduser().resolve()
    eff_cwd = Path(cwd).expanduser().resolve() if cwd is not None else root_resolved
    is_sealed = (root_resolved / ".loom" / "seal.json").is_file()
    init_vars = {k: v for k, v in (env or {}).items() if isinstance(k, str) and isinstance(v, str)}
    mutating_targets: list[tuple[Path, bool, bool]] = []
    force_code: set[Path] = set()
    if reason := _bash_protected_reason(
        command, eff_cwd, root_resolved, is_sealed,
        _vars=init_vars, _mutating_out=mutating_targets, _force_code_out=force_code,
    ):
        return reason

    if stepback and mutating_targets:
        scratch_rel = "scratch"
        if scratch_dir is not None:
            try:
                scratch_rel = Path(scratch_dir).expanduser().resolve().relative_to(root_resolved).as_posix()
            except (OSError, ValueError):
                scratch_rel = "scratch"
        ign = set(ignored_dirs) if ignored_dirs is not None else set()
        loom_mod = None
        try:
            loom_mod = _load_loom_module()
            if ignored_dirs is None and (root_resolved / "loom.toml").is_file():
                cfg = loom_mod.Thread(str(root_resolved)).config()
                ign = set(loom_mod._normalized_ignores(cfg))
                if scratch_dir is None:
                    scratch_rel = cfg["resources"]["scratch"]
        except Exception:
            pass
        scratch_clean = scratch_rel.strip("/")
        for target, creating, _deleting in mutating_targets:
            if not target.is_relative_to(root_resolved):
                continue
            rel = target.relative_to(root_resolved)
            if _is_exempt_rel(rel, scratch_clean, ign):
                continue
            rel_posix = rel.as_posix()
            try:
                exists = target.exists()
            except OSError:
                exists = False
            is_code = bool(loom_mod.is_code_file(root_resolved, rel)) if loom_mod is not None else (
                rel.suffix.lower() not in (".md", ".txt", ".rst", "")
            )
            is_new_extless = creating and Path(rel_posix).suffix == "" and not exists
            if is_code or target in force_code or is_new_extless:
                return (
                    f"Loom guard: this cycle is a step back. No code edits allowed ({rel_posix}); "
                    "update STATE.md and run `loom done stepback`."
                )
    return None


# ---------------------------------------------------------------------------
# Payload parsing, session baseline, and Layer 1-2 lifecycle handlers
# ---------------------------------------------------------------------------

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
        if isinstance(item, str) and item.strip() and "\x00" not in item:
            if (resolved := _resolve_path(item.strip(), Path.cwd())[0]) is not None:
                paths.append(resolved)
    return paths


def _resolve_cwd_and_root(payload: dict) -> tuple[Path, Path | None]:
    raw_cwd = payload.get("cwd")
    ws_paths = _workspace_paths(payload)

    def _first_ws_root() -> tuple[Path, Path] | None:
        for ws in ws_paths:
            try:
                if ws.exists() and (ws_root := _find_thread_root(ws)) is not None:
                    return ws, ws_root
            except OSError:
                continue
        return None

    if isinstance(raw_cwd, str) and raw_cwd.strip() and "\x00" not in raw_cwd:
        if (cwd := _resolve_path(raw_cwd.strip(), Path.cwd())[0]) is not None:
            if (root := _find_thread_root(cwd)) is not None:
                return cwd, root
            if (found := _first_ws_root()) is not None:
                return cwd, found[1]
            return cwd, None
    if ws_paths:
        if (found := _first_ws_root()) is not None:
            return found
        return next((ws for ws in ws_paths if ws.exists()), ws_paths[0]), None
    cwd = Path(os.getcwd()).expanduser().resolve()
    return cwd, _find_thread_root(cwd)


def _extract_session_id(payload: dict) -> str:
    for key in ("conversationId", "session_id"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _parse_tool_input_obj(raw) -> dict | str | None:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError, RecursionError):
            pass
        return raw
    return raw if isinstance(raw, dict) else None


def _extract_tool_call(payload: dict) -> tuple[str, dict | str | None]:
    tool_call = payload.get("toolCall")
    if isinstance(tool_call, dict):
        raw_name = tool_call.get("name")
        name = raw_name.strip().lower() if isinstance(raw_name, str) else ""
        return name, _parse_tool_input_obj(tool_call.get("args"))
    raw_name = payload.get("tool_name")
    name = raw_name.strip().lower() if isinstance(raw_name, str) else ""
    return name, _parse_tool_input_obj(payload.get("tool_input"))


def _iter_edit_items(tool_input: dict):
    for key, val in tool_input.items():
        if isinstance(key, str) and key.lower() in ("edits", "replacementchunks") and isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    yield item


def _iter_patch_blobs(tool_input: dict | str) -> list[str]:
    if isinstance(tool_input, str):
        return [tool_input]
    if isinstance(tool_input, dict):
        return [
            val for key, val in tool_input.items()
            if isinstance(key, str) and isinstance(val, str)
            and (key.lower() in APPLY_PATCH_TEXT_KEYS_LOWER or "*** " in val)
        ]
    return []


def _extract_apply_patch_info(
    tool_input: dict | str,
) -> tuple[list[str], set[str], set[str], set[str], bool]:
    """Extract (targets, added_targets, deleted_targets, shebang_targets, has_nul) from `apply_patch`."""
    targets: list[str] = []
    seen: set[str] = set()
    added, deleted, shebang = set(), set(), set()
    has_nul = False

    def _add(raw_path: str) -> str:
        nonlocal has_nul
        if "\x00" in raw_path:
            has_nul = True
        cleaned = raw_path.strip().strip("'\"")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            targets.append(cleaned)
        return cleaned

    blobs = _iter_patch_blobs(tool_input)
    if isinstance(tool_input, str):
        has_nul = "\x00" in tool_input
    elif isinstance(tool_input, dict):
        for key, val in tool_input.items():
            if not isinstance(key, str) or not isinstance(val, str):
                continue
            if "\x00" in val:
                has_nul = True
            low = key.lower()
            if low not in APPLY_PATCH_TEXT_KEYS_LOWER and "*** " not in val and low in FILE_TARGET_KEYS_LOWER:
                _add(val)

    for blob in blobs:
        current = ""
        for line in blob.splitlines():
            if match := _APPLY_PATCH_HEADER_RE.match(line):
                verb = " ".join(match.group(1).lower().split())
                current = _add(match.group(2))
                if verb == "add file" and current:
                    added.add(current)
                elif verb == "delete file" and current:
                    deleted.add(current)
            elif current and line.startswith("+") and line[1:].lstrip("\ufeff").startswith("#!"):
                shebang.add(current)
    return targets, added, deleted, shebang, has_nul


def _extract_file_targets(tool_input: dict) -> list[str]:
    targets, seen = [], set()
    for mapping in (tool_input, *_iter_edit_items(tool_input)):
        for key, val in mapping.items():
            if isinstance(key, str) and key.lower() in FILE_TARGET_KEYS_LOWER and isinstance(val, str):
                if (cleaned := val.strip()) and cleaned not in seen:
                    seen.add(cleaned)
                    targets.append(cleaned)
    return targets


def _has_shebang_payload(tool_input: dict) -> bool:
    return any(
        isinstance(k, str) and k.lower() in _SHEBANG_KEYS_LOWER and isinstance(v, str)
        and v.lstrip("\ufeff").startswith("#!")
        for mapping in (tool_input, *_iter_edit_items(tool_input))
        for k, v in mapping.items()
    )


def _read_small_regular_text(path: Path) -> str | None:
    open_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(path), open_flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_HOOK_PREVIEW_BYTES:
            return None
        os.set_inheritable(fd, False)
        fh = os.fdopen(fd, "rb")
        fd = -1
        with fh:
            blob = fh.read(MAX_HOOK_PREVIEW_BYTES + 1)
    except OSError:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
    if len(blob) > MAX_HOOK_PREVIEW_BYTES or b"\x00" in blob:
        return None
    try:
        return blob.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _edit_introduces_shebang(target: Path, tool_input: dict, cwd: Path) -> bool:
    """Return True if applying edit/append operations turns `target` into a `#!` script."""
    pair_keys = (
        ("old_string", "new_string"),
        ("targetcontent", "replacementcontent"),
        ("target", "replacement"),
    )

    def _extract_op(m: dict) -> tuple[str, str, bool] | None:
        low = {k.lower(): v for k, v in m.items() if isinstance(k, str)}
        explicit_all = low.get("replace_all") is True or low.get("allowmultiple") is True
        for old_k, new_k in pair_keys:
            old_v, new_v = low.get(old_k), low.get(new_k)
            if isinstance(old_v, str) and old_v and isinstance(new_v, str):
                return old_v, new_v, (old_k == "target") or explicit_all
        return None

    ops: list[tuple[str, str, bool]] = []
    if (top_op := _extract_op(tool_input)) is not None:
        ops.append(top_op)
    for item in _iter_edit_items(tool_input):
        item_targets = _extract_file_targets(item)
        if item_targets and not any(_resolve_target(cwd, raw) == target for raw in item_targets):
            continue
        if (op := _extract_op(item)) is not None:
            ops.append(op)

    low_top = {k.lower(): v for k, v in tool_input.items() if isinstance(k, str)}
    append_content = (
        low_top.get("content")
        if low_top.get("append") is True and isinstance(low_top.get("content"), str)
        else None
    )
    if not ops and append_content is None:
        return False
    text = _read_small_regular_text(target)
    if text is None:
        return False
    for old_s, new_s, replace_all in ops:
        if old_s in text:
            text = text.replace(old_s, new_s) if replace_all else text.replace(old_s, new_s, 1)
    if append_content is not None:
        text += append_content
    return text.lstrip("\ufeff").startswith("#!")


def _apply_patch_exposes_shebang(target: Path, tool_input: dict | str, cwd: Path) -> bool:
    """Return True if an `apply_patch` Update deletes leading line(s) to expose `#!` at line 1."""
    blobs = _iter_patch_blobs(tool_input)
    text = _read_small_regular_text(target)
    if text is None:
        return False
    orig_lines = text.lstrip("\ufeff").splitlines()
    if not orig_lines:
        return False
    for blob in blobs:
        active = False
        in_hunk = False
        orig_idx = 0
        matched_top = False
        first_added: str | None = None
        def _check_exposed() -> bool:
            if not (active and matched_top):
                return False
            first = first_added if first_added is not None else (
                orig_lines[orig_idx] if orig_idx < len(orig_lines) else ""
            )
            return first.lstrip("\ufeff").startswith("#!")

        for line in blob.splitlines():
            if match := _APPLY_PATCH_HEADER_RE.match(line):
                if _check_exposed():
                    return True
                verb = " ".join(match.group(1).lower().split())
                active = verb == "update file" and _resolve_target(cwd, match.group(2).strip().strip("'\"")) == target
                in_hunk, orig_idx, matched_top, first_added = False, 0, False, None
                continue
            if not active:
                continue
            if line.startswith("*** "):
                if _check_exposed():
                    return True
                active = False
                continue
            if line.startswith("@@"):
                in_hunk = True
                continue
            if not in_hunk:
                continue
            if line.startswith("-"):
                if orig_idx < len(orig_lines) and line[1:] == orig_lines[orig_idx]:
                    orig_idx += 1
                    matched_top = True
                else:
                    in_hunk = False
            elif line.startswith("+"):
                if first_added is None and (matched_top or orig_idx == 0):
                    first_added = line[1:]
            else:
                if _check_exposed():
                    return True
                in_hunk = False
        if _check_exposed():
            return True
    return False


def _extract_shell_command(tool_input: dict) -> str:
    for key in ("command", "CommandLine"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val
    for key, val in tool_input.items():
        if isinstance(key, str) and key.lower() in ("command", "commandline", "cmd") and isinstance(val, str) and val.strip():
            return val
    return ""


def _extract_shell_cwd(tool_input: dict, default_cwd: Path) -> tuple[Path, str | None]:
    for key, val in tool_input.items():
        if isinstance(key, str) and key.lower() == "cwd" and isinstance(val, str) and val.strip():
            resolved, err = _resolve_path(val.strip(), default_cwd)
            return (default_cwd, err) if err else ((resolved or default_cwd), None)
    return default_cwd, None


def _load_sibling(name: str, cache_key: str):
    if (existing := sys.modules.get(cache_key)) is not None:
        return existing
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(cache_key, path)
    if spec is None or spec.loader is None:
        raise HookError(f"missing {name}.py beside hooks.py: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_loom_module():
    return _load_sibling("loom", "_loom_core_for_hooks")


def _load_pool_module():
    return _load_sibling("pool", "_loom_pool")


def _open_hook_lock(store: Path):
    return _load_pool_module()._open_lockfile(store / "hook_session.lock")


def _load_hook_sessions(store: Path) -> dict:
    path = store / "hook_session.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, dict)} if isinstance(data, dict) else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return {}


def _trim_hook_sessions(sessions: dict, max_entries: int = MAX_HOOK_SESSIONS) -> dict:
    return sessions if len(sessions) <= max_entries else {k: sessions[k] for k in list(sessions.keys())[-max_entries:]}


def _save_hook_sessions(store: Path, sessions: dict) -> None:
    _atomic_write_json(store / "hook_session.json", _trim_hook_sessions(sessions))


def _code_hashes(loom, thread) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in thread.files():
        if loom.is_code_file(thread.root, rel):
            full = thread.root / rel
            try:
                st = full.stat()
                hashes[rel.as_posix()] = (
                    hashlib.sha256(full.read_bytes()).hexdigest()
                    if stat.S_ISREG(st.st_mode)
                    else f"special:{stat.S_IFMT(st.st_mode)}"
                )
            except OSError:
                hashes[rel.as_posix()] = "unreadable"
    return hashes


def _ensure_session_baseline(loom, thread, session_id: str, overwrite: bool = False) -> dict:
    with _load_pool_module()._exclusive_lock(thread.store / "hook_session.lock"):
        sessions = _load_hook_sessions(thread.store)
        changed = False
        if overwrite or session_id not in sessions:
            sessions.pop(session_id, None)
            sessions[session_id] = {"cycles": len(thread.cycles()), "code_hashes": _code_hashes(loom, thread)}
            changed = True
        elif next(reversed(sessions)) != session_id:
            sessions[session_id] = sessions.pop(session_id)
            changed = True
        if len(sessions) > MAX_HOOK_SESSIONS:
            sessions, changed = _trim_hook_sessions(sessions), True
        if changed:
            _save_hook_sessions(thread.store, sessions)
        return sessions[session_id]


def _pre_tool_allow_json(client: str = "claude") -> str:
    return json.dumps({"decision": "allow"}, ensure_ascii=False) if client == "antigravity" else ""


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
    return "{}" if client == "antigravity" else ""


def _block_json(reason: str, client: str = "claude") -> str:
    decision = "continue" if client == "antigravity" else "block"
    return json.dumps({"decision": decision, "reason": reason}, ensure_ascii=False)


def _session_start_json(brief: str, client: str = "claude") -> str:
    if client == "antigravity":
        return "{}" if not brief else json.dumps(
            {"injectSteps": [{"systemMessage": {"systemMessage": brief}}]}, ensure_ascii=False,
        )
    return brief


def _fail_open_output(event: str, client: str) -> str:
    if client != "antigravity":
        return ""
    return _pre_tool_allow_json("antigravity") if event in ("pre-tool", "pre-tool-use") else "{}"


def _check_cycle_guards(
    target_entries: list[tuple[Path, bool, bool]],
    root: Path | None,
    is_sealed: bool,
    payload: dict,
    resolved_client: str,
    allow_out: str,
    *,
    force_code_paths: set[Path] | None = None,
    added_paths: set[Path] | None = None,
    include_session_root: bool = True,
    shebang_checker=None,
) -> tuple[int, str]:
    """Enforce Layer 1-2 cycle-mode guards (seal integrity, disk stop, stepback, cleanup)."""
    roots_to_targets: dict[Path, list[tuple[Path, bool, bool]]] = {}
    if include_session_root and root is not None and is_sealed:
        roots_to_targets[root] = []
    for target, creating, deleting in target_entries:
        t_root = _find_thread_root_for_target(target) or (
            root if root is not None and target.is_relative_to(root) else None
        )
        if t_root is not None and target.is_relative_to(t_root) and (t_root / ".loom" / "seal.json").is_file():
            roots_to_targets.setdefault(t_root, []).append((target, creating, deleting))

    if not roots_to_targets:
        return 0, allow_out

    session_id = _extract_session_id(payload) or "default"
    for t_root, t_entries in roots_to_targets.items():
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
        any_writing = any(creating for _, creating, _ in t_entries) or not t_entries
        if report["disk"] >= report["stop_at"] and any_writing:
            return 0, _deny_json(
                f"Loom guard: disk is {report['disk']}% full (stop mark {report['stop_at']}%). "
                "Free disk space before writing files.",
                resolved_client,
            )

        ignored_dirs = loom._normalized_ignores(config)
        scratch_clean = scratch_name.strip("/")
        for target, creating, _deleting in t_entries:
            rel = target.relative_to(t_root)
            if _is_exempt_rel(rel, scratch_clean, ignored_dirs):
                continue
            rel_posix = rel.as_posix()
            try:
                target_exists = target.exists()
            except OSError:
                target_exists = False
            is_forced = bool(force_code_paths and target in force_code_paths)
            is_new_extless = bool(
                ((added_paths and target in added_paths) or creating)
                and Path(rel_posix).suffix == ""
                and not target_exists
            )
            if mode == "stepback" and (
                loom.is_code_file(t_root, rel)
                or is_forced
                or is_new_extless
                or (shebang_checker is not None and shebang_checker(target))
            ):
                return 0, _deny_json(
                    f"Loom guard: this cycle is a step back ({loom.step_back_due(thread)}). "
                    f"No code edits allowed ({rel_posix}); update STATE.md and run `loom done stepback`.",
                    resolved_client,
                )
            if mode == "cleanup" and report["budget_problems"] and creating and not target_exists:
                return 0, _deny_json(
                    f"Loom guard: project is over budget ({report['budget_problems'][0]}). "
                    f"Delete or merge files instead of creating {rel_posix}.",
                    resolved_client,
                )
    return 0, allow_out


def _check_file_write(
    targets: list[str], cwd: Path, root: Path | None, is_sealed: bool,
    payload: dict, resolved_client: str, allow_out: str,
    *, force_code_paths: set[Path] | None = None, added_paths: set[Path] | None = None,
    deleted_paths: set[Path] | None = None, protect_root: bool = False,
    shebang_checker=None,
) -> tuple[int, str]:
    entries: list[tuple[Path, bool, bool]] = []
    for raw_target in targets:
        if reason := _protected_reason(raw_target, cwd, root, is_sealed, protect_root=protect_root, contain_in_root=True):
            return 0, _deny_json(reason, resolved_client)
        target, err = _resolve_path(raw_target, cwd)
        if err:
            return 0, _deny_json(err, resolved_client)
        if target is not None:
            is_del = bool(deleted_paths and target in deleted_paths)
            entries.append((target, not is_del, is_del))
    return _check_cycle_guards(
        entries, root, is_sealed, payload, resolved_client, allow_out,
        force_code_paths=force_code_paths, added_paths=added_paths,
        shebang_checker=shebang_checker,
    )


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
        targets, raw_added, raw_deleted, raw_shebang, has_nul = _extract_apply_patch_info(tool_input)
        if has_nul:
            return 0, _deny_json("Loom guard: NUL byte is not allowed in path or command.", resolved_client)
        return _check_file_write(
            targets, cwd, root, is_sealed, payload, resolved_client, allow_out,
            force_code_paths={p for r in raw_shebang if (p := _resolve_target(cwd, r)) is not None},
            added_paths={p for r in raw_added if (p := _resolve_target(cwd, r)) is not None},
            deleted_paths={p for r in raw_deleted if (p := _resolve_target(cwd, r)) is not None},
            protect_root=bool(raw_deleted),
            shebang_checker=lambda p: _apply_patch_exposes_shebang(p, tool_input, cwd),
        )

    if not isinstance(tool_input, dict):
        return 0, allow_out

    if tool_name in FILE_WRITE_TOOLS:
        targets = _extract_file_targets(tool_input)
        resolved = [p for r in targets if (p := _resolve_target(cwd, r)) is not None]
        added = set()
        if tool_name in FILE_CREATE_TOOLS:
            for p in resolved:
                try:
                    if not p.exists():
                        added.add(p)
                except OSError:
                    pass
        return _check_file_write(
            targets, cwd, root, is_sealed, payload, resolved_client, allow_out,
            force_code_paths=set(resolved) if _has_shebang_payload(tool_input) else set(),
            added_paths=added,
            deleted_paths=set(resolved) if tool_name in FILE_DELETE_TOOLS else None,
            protect_root=(tool_name in FILE_DELETE_TOOLS or tool_name in ("move_file", "rename_file")),
            shebang_checker=lambda p: _edit_introduces_shebang(p, tool_input, cwd),
        )

    if tool_name in SHELL_TOOLS:
        command = _extract_shell_command(tool_input)
        shell_cwd, cwd_err = _extract_shell_cwd(tool_input, cwd)
        if cwd_err:
            return 0, _deny_json(cwd_err, resolved_client)
        cwd_root = _find_thread_root(shell_cwd)
        if root is not None:
            boundary_root = root
            baseline_root = cwd_root if (cwd_root is not None and cwd_root.is_relative_to(root)) else root
            effective_sealed = is_sealed or (baseline_root != root and (baseline_root / ".loom" / "seal.json").is_file())
        else:
            boundary_root = baseline_root = cwd_root
            effective_sealed = (cwd_root / ".loom" / "seal.json").is_file() if cwd_root is not None else False

        mutating_targets: list[tuple[Path, bool, bool]] = []
        force_code: set[Path] = set()
        if reason := _bash_protected_reason(
            command, shell_cwd, boundary_root, effective_sealed,
            _mutating_out=mutating_targets, _force_code_out=force_code,
        ):
            return 0, _deny_json(reason, resolved_client)
        if mutating_targets:
            code, out = _check_cycle_guards(
                mutating_targets, baseline_root, effective_sealed, payload, resolved_client, allow_out,
                force_code_paths=force_code, include_session_root=False,
            )
            if out and out != allow_out:
                return code, out
        if baseline_root is not None and (baseline_root / ".loom" / "seal.json").is_file():
            try:
                loom = _load_loom_module()
                _ensure_session_baseline(loom, loom.Thread(str(baseline_root)), _extract_session_id(payload) or "default")
            except Exception:
                pass
        return 0, allow_out

    return 0, allow_out


def handle_stop(payload: dict, *, client: str = "auto") -> tuple[int, str]:
    """Return (exit_code, stdout_json_or_empty) for a Stop event."""
    resolved_client = _resolve_client(payload, client)
    allow_out = _stop_allow_json(resolved_client)

    if payload.get("stop_hook_active") is True or payload.get("continuationActive") is True:
        return 0, allow_out
    term_reason = payload.get("terminationReason")
    if term_reason is not None and (not isinstance(term_reason, str) or (term_reason.strip() not in ("", "NO_TOOL_CALL"))):
        return 0, allow_out

    _cwd, root = _resolve_cwd_and_root(payload)
    if root is None:
        return 0, allow_out
    try:
        if stat.S_ISREG(os.lstat(root / ".loom" / "STOP").st_mode):
            return 0, allow_out
    except OSError:
        pass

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
                f"Loom reminder: CHARTER.md or loom.toml changed after it was sealed ({exc}). "
                "Put the change back, or the researcher runs `loom seal`.",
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

    raw_sid = _extract_session_id(payload)
    session_id = raw_sid or "default"
    sessions = _load_hook_sessions(thread.store)
    if raw_sid and session_id not in sessions:
        pass
    elif session_id in sessions and len(thread.cycles()) == sessions[session_id].get("cycles"):
        prev_hashes = sessions[session_id].get("code_hashes") or {}
        if isinstance(prev_hashes, dict):
            cur_hashes = _code_hashes(loom, thread)
            changed = sorted(p for p in set(prev_hashes) | set(cur_hashes) if prev_hashes.get(p) != cur_hashes.get(p))
            if changed:
                sample = ", ".join(changed[:4]) + ("..." if len(changed) > 4 else "")
                reasons.append(f"unclosed code changes in this session ({sample})")
    elif (prev := loom.load_snapshot(thread)) is not None:
        diff = loom.diff_snapshots(prev, loom.take_snapshot(thread, report=report), thread=thread)
        if diff["code_changed_paths"]:
            sample = ", ".join(diff["code_changed_paths"][:4]) + ("..." if len(diff["code_changed_paths"]) > 4 else "")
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
        _ensure_session_baseline(loom, thread, _extract_session_id(payload) or "default", overwrite=True)
        return 0, _session_start_json(loom.render_brief(thread), resolved_client)
    except Exception:
        return 0, empty_out


# ---------------------------------------------------------------------------
# Claude Code, Codex & Antigravity hook config generation and installers
# ---------------------------------------------------------------------------

def hooks_script_path() -> Path:
    return Path(__file__).resolve()


def _hook_cmd(script_path: Path | None, args_suffix: str, *, timeout: int | None = None) -> dict:
    script = (script_path or hooks_script_path()).resolve()
    entry: dict = {"type": "command", "command": f"{shlex.quote(sys.executable)} {shlex.quote(str(script))} {args_suffix}"}
    if timeout is not None:
        entry["timeout"] = timeout
    return entry


def build_claude_hooks(script_path: Path | None = None) -> dict:
    return {
        "PreToolUse": [{"matcher": CLAUDE_PRE_TOOL_MATCHER, "hooks": [_hook_cmd(script_path, "pre-tool-use")]}],
        "Stop": [{"hooks": [_hook_cmd(script_path, "stop")]}],
    }


def build_codex_hooks(script_path: Path | None = None) -> dict:
    return {
        "PreToolUse": [{"matcher": CODEX_PRE_TOOL_MATCHER, "hooks": [_hook_cmd(script_path, "--client codex pre-tool-use")]}],
        "Stop": [{"hooks": [_hook_cmd(script_path, "--client codex stop")]}],
        "SessionStart": [{"hooks": [_hook_cmd(script_path, "--client codex session-start")]}],
    }


def build_antigravity_hooks(script_path: Path | None = None) -> dict:
    return {
        ANTIGRAVITY_HOOK_KEY: {
            "PreToolUse": [{
                "matcher": ANTIGRAVITY_PRE_TOOL_MATCHER,
                "hooks": [_hook_cmd(script_path, "--client antigravity pre-tool-use", timeout=15)],
            }],
            "Stop": [_hook_cmd(script_path, "--client antigravity stop", timeout=15)],
        }
    }


_GUARDED_HOOK_DIRS = frozenset({".claude", ".codex", ".agents", ".gemini"})


def _is_loom_hook_command(cmd: str) -> bool:
    return HOOK_MARKER in cmd or bool(_LOOM_HOOK_CMD_RE.search(cmd)) or bool(_LOOM_CLI_HOOK_CMD_RE.search(cmd))


def _is_loom_handler(item: dict) -> bool:
    return isinstance(item, dict) and _is_loom_hook_command(str(item.get("command", "")))


def _strip_loom_entries(entries: list) -> tuple[list, bool]:
    """Remove Loom handlers (flat or grouped) while preserving user handlers even inside mixed groups."""
    kept, removed = [], False
    for entry in entries:
        if _is_loom_handler(entry):
            removed = True
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("hooks"), list):
            kept.append(entry)
            continue
        user_handlers = [h for h in entry["hooks"] if not _is_loom_handler(h)]
        if len(user_handlers) == len(entry["hooks"]):
            kept.append(entry)
        else:
            removed = True
            if user_handlers:
                kept.append({**entry, "hooks": user_handlers})
    return kept, removed


def _resolve_scope_and_path(
    scope: str, explicit: str | None, home: str | None = None, *, client: str = "claude",
) -> tuple[Path, Path | None]:
    norm_client = _normalize_config_client(client)
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_absolute():
            p = Path.cwd() / p
        preserve_from: Path | None = None
        for cand in (p, *p.parents):
            if cand == cand.parent:
                break
            if (cand in (p, p.parent) or cand.name in _GUARDED_HOOK_DIRS) and cand.is_symlink():
                preserve_from = cand
        if preserve_from is not None:
            return preserve_from.parent.resolve() / p.relative_to(preserve_from.parent), None
        return p.resolve(), None
    if scope == "user":
        if norm_client == "antigravity":
            home_dir = Path.home()
            return home_dir / ".gemini" / "config" / "hooks.json", home_dir
        if norm_client == "codex":
            codex_home = os.environ.get("CODEX_HOME", "").strip()
            base_dir = Path(codex_home).expanduser() if codex_home else Path.home() / ".codex"
            return base_dir / "hooks.json", (base_dir if codex_home else Path.home())
        home_dir = Path.home()
        return home_dir / ".claude" / "settings.json", home_dir
    base = Path(home).expanduser().resolve() if home else Path.cwd().resolve()
    root = _find_thread_root(base) or base
    rel = {"antigravity": (".agents", "hooks.json"), "codex": (".codex", "hooks.json"), "claude": (".claude", "settings.json")}[norm_client]
    return root.joinpath(*rel), root


def resolve_settings_path(
    scope: str, explicit: str | None, home: str | None = None, *, client: str = "claude",
) -> Path:
    return _resolve_scope_and_path(scope, explicit, home, client=client)[0]


def _validate_dir_not_escaping(cur: Path, allowed_root: Path) -> None:
    try:
        st = os.lstat(cur)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise HookError(f"cannot access settings directory {cur}: {exc}")
    if stat.S_ISLNK(st.st_mode):
        try:
            resolved = cur.resolve()
        except (OSError, RuntimeError) as exc:
            raise HookError(f"refusing to traverse symlink directory {cur}: {exc}")
        if cur.name in _GUARDED_HOOK_DIRS or not resolved.is_dir() or not resolved.is_relative_to(allowed_root):
            raise HookError(f"refusing to traverse symlink directory {cur}")
    elif not stat.S_ISDIR(st.st_mode):
        raise HookError(f"{cur} is not a directory")


def _validate_settings_path(path: Path, *, scope_root: Path | None = None) -> os.stat_result | None:
    if "\x00" in str(path):
        raise HookError("settings path must not contain NUL bytes")
    if scope_root is not None:
        try:
            scope_res = scope_root.resolve()
            rel_parent = path.parent.relative_to(scope_root)
        except (OSError, ValueError) as exc:
            raise HookError(f"settings path {path} is outside expected scope {scope_root}: {exc}")
        cur = scope_root
        for part in rel_parent.parts:
            cur = cur / part
            _validate_dir_not_escaping(cur, scope_res)
    else:
        parent = path.parent
        for anc in reversed((parent, *parent.parents)):
            if anc != anc.parent and (anc == parent or anc.name in _GUARDED_HOOK_DIRS):
                _validate_dir_not_escaping(anc, anc.parent.resolve())
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise HookError(f"cannot inspect {path}: {exc}")
    if stat.S_ISLNK(st.st_mode):
        raise HookError(f"{path} must be a regular file, not a symlink")
    if stat.S_ISDIR(st.st_mode):
        raise HookError(f"{path} is a directory, not a settings file")
    if not stat.S_ISREG(st.st_mode):
        raise HookError(f"{path} is not a regular file")
    return st


def _read_settings(path: Path, *, scope_root: Path | None = None) -> dict:
    if _validate_settings_path(path, scope_root=scope_root) is None:
        return {}
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise HookError(f"cannot read {path}: {exc}")
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise HookError(f"{path} is not a regular file")
        os.set_inheritable(fd, False)
        handle = os.fdopen(fd, "r", encoding="utf-8-sig")
    except BaseException:
        os.close(fd)
        raise
    try:
        with handle:
            data = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise HookError(f"{path} is not valid JSON: {exc}")
    if not isinstance(data, dict):
        raise HookError(f"{path} must contain a JSON object")
    return data


def _atomic_write_json(path: Path, data: dict) -> None:
    _load_pool_module()._atomic_write_json(path, data)


def _install_hooks_envelope(
    settings_path: Path,
    new_hooks: dict,
    *,
    envelope_key: str = "hooks",
    clear_disabled: bool = False,
    scope_root: Path | None = None,
) -> Path:
    data = _read_settings(settings_path, scope_root=scope_root)
    existing = data.get(envelope_key)
    if existing is None:
        existing = {}
    elif not isinstance(existing, dict):
        raise HookError(f"{settings_path}: `{envelope_key}` must be a JSON object")
    merged: dict = {}
    for event, current in existing.items():
        if event not in new_hooks and isinstance(current, list):
            kept, removed = _strip_loom_entries(current)
            if kept or not removed:
                merged[event] = kept
        else:
            merged[event] = current
    for event, entries in new_hooks.items():
        current = merged.get(event)
        if current is None:
            current = []
        elif not isinstance(current, list):
            raise HookError(f"{settings_path}: `{envelope_key}.{event}` must be a JSON array")
        preserved, _ = _strip_loom_entries(current)
        merged[event] = preserved + entries
    if clear_disabled and merged.get("enabled") is False:
        merged.pop("enabled", None)
    data[envelope_key] = merged
    _atomic_write_json(settings_path, data)
    return settings_path


def _uninstall_hooks_envelope(
    settings_path: Path,
    *,
    envelope_key: str = "hooks",
    drop_only_keys: frozenset[str] = frozenset(),
    scope_root: Path | None = None,
) -> bool:
    if _validate_settings_path(settings_path, scope_root=scope_root) is None:
        return False
    data = _read_settings(settings_path, scope_root=scope_root)
    existing = data.get(envelope_key)
    if existing is None:
        return False
    if not isinstance(existing, dict):
        raise HookError(f"{settings_path}: `{envelope_key}` must be a JSON object")
    removed, updated = False, {}
    for event, current in existing.items():
        if not isinstance(current, list):
            updated[event] = current
            continue
        kept, ev_removed = _strip_loom_entries(current)
        removed = removed or ev_removed
        if kept or not ev_removed:
            updated[event] = kept
    if not removed:
        return False
    if set(updated) - drop_only_keys:
        data[envelope_key] = updated
    else:
        data.pop(envelope_key, None)
    _atomic_write_json(settings_path, data)
    return True


def install_claude_hooks(settings_path: Path, script_path: Path | None = None, *, _scope_root: Path | None = None) -> Path:
    return _install_hooks_envelope(settings_path, build_claude_hooks(script_path), scope_root=_scope_root)


def uninstall_claude_hooks(settings_path: Path, *, _scope_root: Path | None = None) -> bool:
    return _uninstall_hooks_envelope(settings_path, scope_root=_scope_root)


def install_codex_hooks(settings_path: Path, script_path: Path | None = None, *, _scope_root: Path | None = None) -> Path:
    return _install_hooks_envelope(settings_path, build_codex_hooks(script_path), scope_root=_scope_root)


def uninstall_codex_hooks(settings_path: Path, *, _scope_root: Path | None = None) -> bool:
    return _uninstall_hooks_envelope(settings_path, scope_root=_scope_root)


def install_antigravity_hooks(settings_path: Path, script_path: Path | None = None, *, _scope_root: Path | None = None) -> Path:
    return _install_hooks_envelope(
        settings_path,
        build_antigravity_hooks(script_path)[ANTIGRAVITY_HOOK_KEY],
        envelope_key=ANTIGRAVITY_HOOK_KEY,
        clear_disabled=True,
        scope_root=_scope_root,
    )


def uninstall_antigravity_hooks(settings_path: Path, *, _scope_root: Path | None = None) -> bool:
    return _uninstall_hooks_envelope(
        settings_path,
        envelope_key=ANTIGRAVITY_HOOK_KEY,
        drop_only_keys=frozenset({"enabled"}),
        scope_root=_scope_root,
    )


def _extract_hook_script_tokens(cmd: str) -> tuple[list[str], bool]:
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        return [], True
    return [t for t in tokens if t and not t.startswith("-") and Path(t).name in ("hooks.py", "loom.py")], False


def _script_token_exists(tok: str, settings_path: Path, client: str) -> bool:
    try:
        p = Path(tok).expanduser()
        if p.is_absolute():
            return p.is_file()
        candidates = [settings_path.parent / p]
        if settings_path.parent.name == {"claude": ".claude", "codex": ".codex", "antigravity": ".agents"}.get(client):
            candidates.append(settings_path.parent.parent / p)
        candidates.append(p)
        return any(c.is_file() for c in candidates)
    except (OSError, ValueError):
        return False


def _collect_missing_scripts(commands: list[str], settings_path: Path, client: str) -> list[str]:
    missing: set[str] = set()
    for cmd in commands:
        tokens, malformed = _extract_hook_script_tokens(cmd)
        if malformed:
            missing.add(cmd.strip()[:120] or "<malformed-hook-command>")
        else:
            missing.update(tok for tok in tokens if not _script_token_exists(tok, settings_path, client))
    return sorted(missing)


def _extract_event_commands(entries, *, grouped: bool) -> list[str]:
    if not isinstance(entries, list):
        return []
    if grouped:
        return [
            str(item.get("command", ""))
            for group in entries if isinstance(group, dict) and isinstance(group.get("hooks"), list)
            for item in group["hooks"] if _is_loom_handler(item)
        ]
    return [str(item.get("command", "")) for item in entries if _is_loom_handler(item)]


_HEALTH_SCHEMAS = {
    "antigravity": (ANTIGRAVITY_HOOK_KEY, (("PreToolUse", True), ("Stop", False)), ("SessionStart", False)),
    "codex": ("hooks", (("PreToolUse", True), ("Stop", True), ("SessionStart", True)), None),
    "claude": ("hooks", (("PreToolUse", True), ("Stop", True)), ("SessionStart", True)),
}


def hooks_health(settings_path: Path, client: str = "claude") -> dict:
    """Inspect installed Loom hooks read-only and detect missing script targets."""
    norm_client = _normalize_config_client(client)
    path = Path(settings_path)
    try:
        data = _read_settings(path)
    except HookError:
        return {"events": [], "missing_scripts": []}
    env_key, tracked, extra_scan = _HEALTH_SCHEMAS[norm_client]
    envelope = data.get(env_key)
    if not isinstance(envelope, dict) or (norm_client == "antigravity" and envelope.get("enabled") is False):
        return {"events": [], "missing_scripts": []}
    events, commands = [], []
    for event, grouped in tracked:
        if ev_cmds := _extract_event_commands(envelope.get(event), grouped=grouped):
            events.append(event)
            commands.extend(ev_cmds)
    if extra_scan is not None:
        commands.extend(_extract_event_commands(envelope.get(extra_scan[0]), grouped=extra_scan[1]))
    return {"events": events, "missing_scripts": _collect_missing_scripts(commands, path, norm_client)}


def hooks_installed(settings_path: Path, *, client: str = "claude") -> list[str]:
    return hooks_health(settings_path, client)["events"]


# ---------------------------------------------------------------------------
# CLI and stdin entrypoints
# ---------------------------------------------------------------------------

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
        builders = {
            "antigravity": build_antigravity_hooks,
            "codex": lambda: {"hooks": build_codex_hooks()},
            "claude": lambda: {"hooks": build_claude_hooks()},
        }
        print(json.dumps(builders[client](), indent=2, ensure_ascii=False))
        return 0
    if action == "install":
        path, scope_root = _resolve_scope_and_path(args.scope, args.settings, getattr(args, "home", None), client=client)
        fn, label = {
            "antigravity": (install_antigravity_hooks, "Antigravity hooks (PreToolUse, Stop)"),
            "codex": (install_codex_hooks, "Codex hooks (PreToolUse, Stop, SessionStart)"),
            "claude": (install_claude_hooks, "Claude Code hooks (PreToolUse, Stop)"),
        }[client]
        fn(path, _scope_root=scope_root)
        print(f"Installed Loom {label} in {path}")
        return 0
    if action == "uninstall":
        path, scope_root = _resolve_scope_and_path(args.scope, args.settings, getattr(args, "home", None), client=client)
        fn = {"antigravity": uninstall_antigravity_hooks, "codex": uninstall_codex_hooks, "claude": uninstall_claude_hooks}[client]
        print(f"Removed Loom hooks from {path}" if fn(path, _scope_root=scope_root) else f"No Loom hooks found in {path}")
        return 0
    if action == "status":
        paths = [("custom", resolve_settings_path(args.scope, args.settings, getattr(args, "home", None), client=client))] if args.settings else [
            ("project", resolve_settings_path("project", None, getattr(args, "home", None), client=client)),
            ("user", resolve_settings_path("user", None, getattr(args, "home", None), client=client)),
        ]
        for label, path in paths:
            found = hooks_installed(path, client=client)
            print(f"{label:<8} {path}: {', '.join(found) if found else 'not installed'}")
        return 0
    if action in ("pre-tool", "pre-tool-use", "stop", "session-start"):
        return _run_hook_from_stdin(action, getattr(args, "home", None), client=client)
    raise HookError(f"unknown hooks action: {action}")


def _read_bounded_stdin(max_bytes: int | None = None) -> tuple[str | None, bool, str | None]:
    limit = MAX_HOOK_STDIN_BYTES if max_bytes is None else max_bytes
    buf = getattr(sys.stdin, "buffer", None)
    if buf is not None:
        raw_bytes = buf.read(limit + 1)
        if len(raw_bytes) > limit:
            return None, True, None
        try:
            return raw_bytes.decode("utf-8"), False, None
        except UnicodeDecodeError as exc:
            return None, False, str(exc)
    raw_text = sys.stdin.read(limit + 1)
    return (None, True, None) if len(raw_text) > limit else (raw_text, False, None)


def _run_hook_from_stdin(event: str, home: str | None = None, *, client: str = "auto") -> int:
    resolved_client = client if client in VALID_CONFIG_CLIENTS else "claude"

    def _emit_fallback() -> int:
        if fallback := _fail_open_output(event, resolved_client):
            print(fallback)
        return 0

    try:
        raw_text, oversized, decode_err = _read_bounded_stdin()
        if oversized:
            print(f"loom hook: stdin payload exceeds {MAX_HOOK_STDIN_BYTES} bytes", file=sys.stderr)
            if event in ("pre-tool", "pre-tool-use"):
                print(_deny_json("Loom guard: hook payload exceeds maximum size limit.", resolved_client))
                return 0
            return _emit_fallback()
        if decode_err is not None:
            print(f"loom hook: invalid UTF-8 on stdin ({decode_err}); failing open", file=sys.stderr)
            return _emit_fallback()

        raw = (raw_text or "").lstrip("\ufeff").strip()
        if raw:
            try:
                payload = json.loads(raw)
            except (json.JSONDecodeError, ValueError, RecursionError):
                print("loom hook: malformed JSON on stdin (failing open)", file=sys.stderr)
                return _emit_fallback()
        else:
            payload = {}
        if not isinstance(payload, dict):
            return _emit_fallback()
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
        return _emit_fallback()


def register(sub, parents=None) -> None:
    command = sub.add_parser(
        "hooks", aliases=["hook"], parents=list(parents or []),
        help="show, install, or run interactive lifecycle hooks (Claude Code, Codex & Antigravity)",
    )
    command.add_argument(
        "action", nargs="?", default="show",
        choices=["show", "install", "uninstall", "status", "pre-tool", "pre-tool-use", "stop", "session-start"],
        help="show JSON template (default), install/uninstall/status, or run hook event",
    )
    command.add_argument(
        "--client", choices=list(VALID_EXEC_CLIENTS), default=None,
        help="client format: claude (default for config), codex, antigravity, or auto (default for events)",
    )
    command.add_argument(
        "--scope", choices=["project", "user"], default="project",
        help="where to install/uninstall hooks (project: .claude/settings.json, .codex/hooks.json, or .agents/hooks.json; "
             "user: ~/.claude/settings.json, ~/.codex/hooks.json, or ~/.gemini/config/hooks.json)",
    )
    command.add_argument("--settings", metavar="FILE", help="explicit settings.json / hooks.json path (overrides --scope)")
    command.set_defaults(func=cmd_hooks)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="loom-hooks")
    parser.add_argument(
        "--client", choices=list(VALID_EXEC_CLIENTS), default="auto",
        help="hook wire protocol: auto (default), claude, codex, or antigravity",
    )
    parser.add_argument("event", choices=["pre-tool", "pre-tool-use", "stop", "session-start"])
    args = parser.parse_args(argv)
    return _run_hook_from_stdin(args.event, client=args.client)


if __name__ == "__main__":
    sys.exit(main())
