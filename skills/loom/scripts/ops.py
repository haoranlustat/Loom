"""Operational recovery, metrics, and diagnostics for Loom.

Standard library only, Python 3.11+. Implements:
  - loom history (alias: log)     chronological cycle timeline
  - loom rollback <N> [--dry-run] thread-scoped git checkpoint restore
  - loom answer [--next STEP] MSG record researcher decision and unblock waiting thread
  - loom report [--json | --csv]  standardized portfolio metrics
  - loom doctor [FOLDER] [--json] environment, GPU, agent, hook, and thread health
"""
from __future__ import annotations

import csv
import datetime as _dt
import fcntl
import hashlib
import inspect as _inspect
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
from pathlib import Path

SHA_RE = re.compile(r"^[0-9a-fA-F]{4,64}$")

GIT_OP_MARKERS = (
    "MERGE_HEAD",
    "REBASE_HEAD",
    "rebase-merge",
    "rebase-apply",
    "CHERRY_PICK_HEAD",
    "BISECT_LOG",
)

CLI_NAMES = ("claude", "codex", "agy", "grok", "dsh")

API_ENV_NAMES = (
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
    "LOOM_API_KEY",
)

REPORT_CSV_COLUMNS = (
    "thread",
    "root",
    "status",
    "sealed",
    "finished",
    "verified",
    "finished_verified",
    "finished_unverified",
    "cycles_total",
    "cycles_principle",
    "cycles_detail",
    "cycles_stepback",
    "cycles_cleanup",
    "cycles_waiting",
    "cycles_finished",
    "rollbacks",
    "principle_ratio",
    "oscillations",
    "stepback_code_edits",
    "baseline_missing_cycles",
    "files",
    "files_budget",
    "depth",
    "depth_budget",
    "state_lines",
    "state_lines_budget",
    "within_budget",
    "budget_violations",
    "net_loc_delta",
    "net_bytes_delta",
    "lines_added",
    "lines_deleted",
    "disk_peak_pct",
    "commits",
    "elapsed_seconds",
    "gpu_config",
    "running",
    "agents",
    "error",
    "last_exit_code",
    "last_stop_reason",
    "total_cycle_seconds",
    "median_cycle_seconds",
    "total_gpu_seconds",
    "total_tokens_in",
    "total_tokens_out",
)


class OpsError(Exception):
    pass


# ---------------------------------------------------------------------------
# loom history (alias: loom log)
# ---------------------------------------------------------------------------

def _format_cycle_duration(raw) -> str | None:
    dur = _as_float(raw)
    if dur is None:
        return None
    rounded = round(dur, 1)
    text = str(int(rounded)) if rounded == int(rounded) else f"{rounded:.1f}"
    return f"[{text}s]"


def _format_cycle_tokens(cycle: dict) -> str | None:
    tin = _as_nonneg_int(cycle.get("tokens_in"))
    tout = _as_nonneg_int(cycle.get("tokens_out"))
    if tin is None and tout is None:
        return None
    return f"tok:{0 if tin is None else tin}/{0 if tout is None else tout}"


def cmd_history(args, core) -> int:
    if args.last < 0:
        raise OpsError("--last must be >= 0")
    thread = core.Thread(args.home)
    cycles = thread.cycles()
    shown = cycles if args.last == 0 else cycles[-args.last:]
    if args.json:
        print(json.dumps(shown, indent=2, ensure_ascii=False))
        return 0
    if not shown:
        print("No cycles recorded yet.")
        return 0
    for cycle in shown:
        cyc_tag = f"c{cycle.get('n', '?')}"
        ts = str(cycle.get("ts") or "-")
        kind = str(cycle.get("kind") or "?")
        parts = [f"{cyc_tag:<4}", ts, f"{kind:<9}"]
        if cycle.get("agent"):
            parts.append(f"[{cycle['agent']}]")
        dur_tag = _format_cycle_duration(cycle.get("duration_s"))
        if dur_tag:
            parts.append(dur_tag)
        gpu_raw = str(cycle.get("gpu") or "").strip()
        if gpu_raw and gpu_raw.lower() != "none":
            parts.append(f"gpu:{gpu_raw}")
        tok_tag = _format_cycle_tokens(cycle)
        if tok_tag:
            parts.append(tok_tag)
        diff_str = core.format_diff(cycle.get("diff"))
        if diff_str:
            parts.append(diff_str)
        if cycle.get("commit"):
            parts.append(f"[{cycle['commit']}]")
        note = str(cycle.get("note") or "").strip()
        if note:
            parts.append(core.clip(note, 120))
        print("  ".join(parts))
    return 0


# ---------------------------------------------------------------------------
# loom rollback <N> [--dry-run]
# ---------------------------------------------------------------------------

def _run_git(
    git_bin: str,
    cwd: Path,
    git_args: list[str],
    *,
    text: bool = True,
) -> subprocess.CompletedProcess:
    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        return subprocess.run(
            [git_bin, "-C", str(cwd), *git_args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=text,
            timeout=30,
            env=git_env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise OpsError(f"git command failed: {exc}")


def _resolve_git_context(git_bin: str, thread) -> tuple[Path, Path, Path, Path]:
    probe = _run_git(
        git_bin,
        thread.root,
        ["rev-parse", "--show-toplevel", "--git-dir", "--git-common-dir"],
    )
    if probe.returncode != 0:
        raise OpsError("thread is not inside a git repository")
    lines = probe.stdout.splitlines()
    if len(lines) < 3:
        raise OpsError("could not resolve git repository directories")
    toplevel = Path(lines[0]).resolve()
    raw_git_dir = Path(lines[1])
    git_dir = raw_git_dir if raw_git_dir.is_absolute() else (thread.root / raw_git_dir).resolve()
    raw_common = Path(lines[2])
    common_dir = raw_common if raw_common.is_absolute() else (thread.root / raw_common).resolve()

    for marker in GIT_OP_MARKERS:
        if (git_dir / marker).exists():
            raise OpsError(f"cannot rollback while git operation is in progress ({marker})")

    try:
        thread_prefix = thread.root.resolve().relative_to(toplevel)
    except ValueError:
        raise OpsError("thread path is outside git worktree")
    return toplevel, git_dir, common_dir, thread_prefix


def _has_hidden_part(rel: str) -> bool:
    return any(part.startswith(".") for part in Path(rel).parts)


def _is_git_or_env_path(rel: str) -> bool:
    for part in Path(rel).parts:
        low = part.lower()
        if low == ".git" or low == ".env" or low.startswith(".env."):
            return True
    return False


def _is_inside_child_dirs(rel: str, child_dirs: set[str]) -> bool:
    if not child_dirs:
        return False
    parts = Path(rel).parts
    cur = Path(".")
    for part in parts[:-1]:
        cur = cur / part
        if cur.as_posix() in child_dirs:
            return True
    return False


def _verify_safe_thread_path(thread_root_resolved: Path, rel: str) -> Path:
    rel_path = Path(rel)
    if rel_path.is_absolute() or not rel_path.parts or ".." in rel_path.parts or "." in rel_path.parts:
        raise OpsError(f"refusing unsafe path during rollback: {rel!r}")
    cur = thread_root_resolved
    for part in rel_path.parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            bad = cur.relative_to(thread_root_resolved).as_posix()
            raise OpsError(f"refusing to traverse symlink directory during rollback: {bad}")
        if cur.exists() and not cur.is_dir():
            # Allowed during planning if `cur` itself is scheduled for removal;
            # validated again before writing on disk.
            break
    dest = thread_root_resolved / rel_path
    try:
        dest.relative_to(thread_root_resolved)
    except ValueError:
        raise OpsError(f"path escapes thread root: {rel!r}")
    if dest == thread_root_resolved:
        raise OpsError(f"refusing rollback path equal to thread root: {rel!r}")
    return dest


def _parse_ls_tree_z(raw: bytes) -> list[tuple[str, str, str, str]]:
    """Parse `git ls-tree -r -z` output into (mode, obj_type, sha, repo_rel) tuples."""
    entries: list[tuple[str, str, str, str]] = []
    for rec in raw.split(b"\x00"):
        if not rec:
            continue
        tab = rec.find(b"\t")
        if tab == -1:
            continue
        header = rec[:tab].decode("ascii", errors="replace").split()
        if len(header) < 3:
            continue
        mode, obj_type, obj_sha = header[0], header[1], header[2]
        repo_rel = rec[tab + 1:].decode("utf-8", errors="surrogateescape")
        entries.append((mode, obj_type, obj_sha, repo_rel))
    return entries


def _rel_under_prefix(repo_rel: str, thread_prefix: Path) -> str | None:
    if thread_prefix == Path("."):
        return repo_rel
    try:
        return Path(repo_rel).relative_to(thread_prefix).as_posix()
    except ValueError:
        return None


def _check_clean_index(git_bin: str, toplevel: Path) -> bool:
    """Verify git index has no staged entries. Returns has_head."""
    has_head = _run_git(git_bin, toplevel, ["rev-parse", "--verify", "HEAD"]).returncode == 0
    if has_head:
        cached = _run_git(git_bin, toplevel, ["diff", "--cached", "--name-only"])
        if cached.returncode != 0 or cached.stdout.strip():
            raise OpsError("cannot rollback: git index has pre-existing staged changes")
    else:
        staged = _run_git(git_bin, toplevel, ["ls-files", "--stage"])
        if staged.returncode != 0 or staged.stdout.strip():
            raise OpsError("cannot rollback: git index has pre-existing staged changes")
    return has_head


def _atomic_write_bytes(dest: Path, data: bytes, *, executable: bool) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        cur_perm = tmp.stat().st_mode & 0o777
        new_perm = (cur_perm | 0o111) if executable else (cur_perm & ~0o111)
        os.chmod(tmp, new_perm)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_replace_symlink(dest: Path, link_target: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    tmp.unlink(missing_ok=True)
    try:
        os.symlink(link_target, tmp)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _dir_blockers(dir_path: Path, thread_root_resolved: Path, remove_set: set[str]) -> list[str]:
    """Return paths under `dir_path` that would prevent clearing it during rollback."""
    blockers: list[str] = []
    stack = [dir_path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    entry_path = Path(entry.path)
                    rel = entry_path.relative_to(thread_root_resolved).as_posix()
                    if entry.is_symlink():
                        if rel not in remove_set:
                            blockers.append(rel)
                    elif entry.is_dir(follow_symlinks=False):
                        stack.append(entry_path)
                    else:
                        if rel not in remove_set:
                            blockers.append(rel)
        except OSError:
            blockers.append(cur.relative_to(thread_root_resolved).as_posix())
    return sorted(blockers)


def _remove_empty_dir_tree(dir_path: Path, thread_root_resolved: Path) -> None:
    """Remove `dir_path` and any empty subdirectories strictly below `thread_root_resolved`."""
    if dir_path == thread_root_resolved or not dir_path.is_relative_to(thread_root_resolved):
        return
    if dir_path.is_symlink() or not dir_path.is_dir():
        return
    for root_str, _dirs, _files in os.walk(dir_path, topdown=False, followlinks=False):
        cur = Path(root_str)
        if cur != thread_root_resolved and cur.is_relative_to(thread_root_resolved) and not cur.is_symlink():
            cur.rmdir()


def _compute_rollback_plan(
    git_bin: str,
    toplevel: Path,
    thread_prefix: Path,
    thread,
    config: dict,
    commit_sha: str,
    short_sha: str,
    has_head: bool,
    core,
) -> dict:
    thread_root_resolved = thread.root.resolve()
    prefix_arg = "." if thread_prefix == Path(".") else thread_prefix.as_posix()

    ls_res = _run_git(
        git_bin,
        toplevel,
        ["ls-tree", "-r", "-z", commit_sha, "--", prefix_arg],
        text=False,
    )
    if ls_res.returncode != 0:
        err = ls_res.stderr.decode("utf-8", errors="replace").strip()
        raise OpsError(f"failed to inspect commit {short_sha}: {err}")

    raw_entries = _parse_ls_tree_z(ls_res.stdout)
    scoped_entries: list[tuple[str, str, str, str, str]] = []
    for mode, obj_type, obj_sha, repo_rel in raw_entries:
        rel = _rel_under_prefix(repo_rel, thread_prefix)
        if rel is not None:
            scoped_entries.append((mode, obj_type, obj_sha, repo_rel, rel))

    if not scoped_entries:
        raise OpsError(
            f"commit {short_sha} has zero entries under thread path '{prefix_arg}'; "
            "refusing rollback"
        )

    # Identify nested child threads recorded in the target tree itself.
    tree_child_dirs: set[str] = set()
    for _mode, obj_type, _obj_sha, _repo_rel, rel in scoped_entries:
        rel_p = Path(rel)
        if obj_type == "blob" and rel_p.name == core.CHARTER and len(rel_p.parts) >= 2:
            tree_child_dirs.add(rel_p.parent.as_posix())

    sealed_files = (core.CHARTER, core.CONFIG)
    preserved_sealed: list[str] = []
    target_map: dict[str, tuple[str, str]] = {}

    for mode, obj_type, _obj_sha, repo_rel, rel in scoped_entries:
        if obj_type != "blob":
            continue
        if rel in sealed_files:
            cat = _run_git(git_bin, toplevel, ["cat-file", "-p", f"{commit_sha}:{repo_rel}"], text=False)
            cur_path = thread.root / rel
            if cat.returncode == 0:
                cur_bytes = cur_path.read_bytes() if cur_path.is_file() and not cur_path.is_symlink() else None
                if cur_bytes != cat.stdout:
                    preserved_sealed.append(rel)
            continue
        if _is_git_or_env_path(rel):
            continue
        if _is_inside_child_dirs(rel, tree_child_dirs):
            continue
        if core._path_is_excluded_for_commit(rel, thread, config):
            continue
        _verify_safe_thread_path(thread_root_resolved, rel)
        target_map[rel] = (repo_rel, mode)

    # Collect current tracked files under thread_prefix from HEAD, plus budget-counted files.
    head_files: set[str] = set()
    if has_head:
        head_res = _run_git(
            git_bin,
            toplevel,
            ["ls-tree", "-r", "-z", "--name-only", "HEAD", "--", prefix_arg],
            text=False,
        )
        if head_res.returncode == 0:
            for tok in head_res.stdout.split(b"\x00"):
                if not tok:
                    continue
                repo_rel = tok.decode("utf-8", errors="surrogateescape")
                rel = _rel_under_prefix(repo_rel, thread_prefix)
                if rel is not None:
                    head_files.add(rel)

    budget_files = {p.as_posix() for p in thread.files()}
    current_candidates = head_files | budget_files

    remove_list: list[str] = []
    for rel in sorted(current_candidates - set(target_map)):
        if rel in sealed_files or rel == core.STATE:
            continue
        if _has_hidden_part(rel) or _is_git_or_env_path(rel):
            continue
        if _is_inside_child_dirs(rel, tree_child_dirs):
            continue
        if core._path_is_excluded_for_commit(rel, thread, config):
            continue
        dest = _verify_safe_thread_path(thread_root_resolved, rel)
        if dest.is_symlink() or dest.is_file():
            remove_list.append(rel)

    restore_list: list[tuple[str, str, str, bytes]] = []
    for rel, (repo_rel, mode) in sorted(target_map.items()):
        dest = _verify_safe_thread_path(thread_root_resolved, rel)
        cat = _run_git(git_bin, toplevel, ["cat-file", "-p", f"{commit_sha}:{repo_rel}"], text=False)
        if cat.returncode != 0:
            err = cat.stderr.decode("utf-8", errors="replace").strip()
            raise OpsError(f"failed to read {repo_rel} from {short_sha}: {err}")
        target_bytes = cat.stdout
        if mode == "120000":
            link_target = target_bytes.decode("utf-8", errors="surrogateescape")
            link_path = Path(link_target)
            if link_path.is_absolute():
                raise OpsError(f"refusing to restore absolute symlink {rel} -> {link_target}")
            resolved_target = (dest.parent / link_path).resolve()
            if not resolved_target.is_relative_to(thread_root_resolved):
                raise OpsError(f"refusing to restore escaping symlink {rel} -> {link_target}")
            needs = not (dest.is_symlink() and os.readlink(dest) == link_target)
        else:
            want_exec = mode == "100755"
            if dest.is_symlink() or not dest.exists() or dest.is_dir():
                needs = True
            else:
                try:
                    cur_bytes = dest.read_bytes()
                    cur_exec = bool(dest.stat().st_mode & 0o111)
                    needs = (cur_bytes != target_bytes) or (cur_exec != want_exec)
                except OSError:
                    needs = True
        if needs:
            restore_list.append((rel, repo_rel, mode, target_bytes))

    # Pre-validate all file/directory conflicts before any disk mutation (dry-run and execute).
    remove_set = set(remove_list)
    for rel, _repo_rel, _mode, _data in restore_list:
        cur = thread_root_resolved
        for part in Path(rel).parts[:-1]:
            cur = cur / part
            cur_rel = cur.relative_to(thread_root_resolved).as_posix()
            if cur.is_symlink():
                raise OpsError(f"refusing to traverse symlink directory during rollback: {cur_rel}")
            if cur.exists() and not cur.is_dir() and cur_rel not in remove_set:
                raise OpsError(
                    f"cannot restore {rel}: existing file blocks parent directory ({cur_rel})"
                )
        dest = thread_root_resolved / rel
        if not dest.is_symlink() and dest.is_dir():
            blockers = _dir_blockers(dest, thread_root_resolved, remove_set)
            if blockers:
                sample = ", ".join(blockers[:4]) + ("..." if len(blockers) > 4 else "")
                raise OpsError(
                    f"cannot restore file {rel}: non-empty directory exists at path ({sample})"
                )

    return {
        "restore": restore_list,
        "remove": remove_list,
        "preserved_sealed": sorted(set(preserved_sealed)),
        "head_files": head_files,
    }


def _forward_commit_rollback(
    git_bin: str,
    toplevel: Path,
    thread_prefix: Path,
    thread,
    config: dict,
    cycle_num: int,
    short_sha: str,
    touched_repo_paths: set[str],
    has_head: bool,
    core,
) -> tuple[str | None, str | None]:
    """Create a scoped forward git commit for rollback changes (caller holds loom-commit.lock)."""
    if not touched_repo_paths:
        return None, None

    status = _run_git(
        git_bin,
        thread.root,
        ["status", "--porcelain=v1", "-z", "--untracked-files=all", "--", "."],
        text=False,
    )
    if status.returncode != 0:
        return None, "rollback forward commit skipped: git status failed"

    stage_repo_paths: list[str] = []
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
        if repo_rel not in touched_repo_paths:
            continue
        rel_to_thread = _rel_under_prefix(repo_rel, thread_prefix)
        if rel_to_thread is None or rel_to_thread in (core.CHARTER, core.CONFIG):
            continue
        if core._path_is_excluded_for_commit(rel_to_thread, thread, config):
            continue
        stage_repo_paths.append(repo_rel)

    if not stage_repo_paths:
        return None, None

    def _unstage(paths: list[str]) -> None:
        if not paths:
            return
        if has_head:
            res = _run_git(git_bin, toplevel, ["reset", "-q", "--", *paths])
            if res.returncode != 0:
                _run_git(git_bin, toplevel, ["reset", "-q"])
        else:
            res = _run_git(git_bin, toplevel, ["rm", "--cached", "-r", "--ignore-unmatch", "-q", "--", *paths])
            if res.returncode != 0:
                _run_git(git_bin, toplevel, ["read-tree", "--empty"])

    add_res = _run_git(git_bin, toplevel, ["add", "--", *stage_repo_paths])
    if add_res.returncode != 0:
        err = core.clip((add_res.stderr or add_res.stdout).strip(), 120)
        return None, f"rollback forward commit skipped: git add failed ({err})"

    staged_check = _run_git(git_bin, toplevel, ["diff", "--cached", "--name-only", "-z"], text=False)
    if staged_check.returncode != 0 and not has_head:
        staged_check = _run_git(git_bin, toplevel, ["ls-files", "--cached", "-z"], text=False)
    if staged_check.returncode != 0:
        _unstage(stage_repo_paths)
        return None, "rollback forward commit aborted: could not verify staged paths"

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
            outside = ".." in sp_path.parts or _rel_under_prefix(sp, thread_prefix) is None
            if outside:
                _unstage(list(dict.fromkeys([*stage_repo_paths, *staged_paths])))
                return None, f"rollback forward commit aborted: staged path outside thread ({sp})"

    commit_cmd = ["-c", "commit.gpgsign=false"]
    if _run_git(git_bin, toplevel, ["config", "user.name"]).returncode != 0:
        commit_cmd.extend(["-c", "user.name=Loom"])
    if _run_git(git_bin, toplevel, ["config", "user.email"]).returncode != 0:
        commit_cmd.extend(["-c", "user.email=loom@local"])
    commit_cmd.extend([
        "commit",
        "--no-verify",
        "-m",
        f"loom: rollback to cycle {cycle_num} ({short_sha})",
    ])
    commit_res = _run_git(git_bin, toplevel, commit_cmd)
    if commit_res.returncode != 0:
        _unstage(list(dict.fromkeys([*stage_repo_paths, *staged_paths])))
        err = core.clip((commit_res.stderr or commit_res.stdout).strip(), 140)
        return None, f"rollback forward commit failed: {err}"

    sha_res = _run_git(git_bin, toplevel, ["rev-parse", "--short", "HEAD"])
    new_sha = sha_res.stdout.strip() if sha_res.returncode == 0 else None
    return new_sha, None


def cmd_rollback(args, core) -> int:
    thread = core.Thread(args.home)
    config = thread.config()
    cycles = thread.cycles()
    if not cycles:
        raise OpsError("no cycles recorded yet; nothing to roll back to")
    if args.cycle < 1 or args.cycle > len(cycles):
        raise OpsError(f"cycle {args.cycle} out of range (1..{len(cycles)})")

    target_cycle = cycles[args.cycle - 1]
    commit_sha = str(target_cycle.get("commit") or "").strip()
    if not commit_sha:
        raise OpsError(
            f"cycle {args.cycle} has no recorded git commit; "
            "enable `cycle.auto_commit = true` in loom.toml to use rollback"
        )
    if not SHA_RE.fullmatch(commit_sha):
        raise OpsError(f"cycle {args.cycle} has invalid commit SHA: {commit_sha!r}")

    git_bin = shutil.which("git")
    if not git_bin:
        raise OpsError("git not found in PATH")

    toplevel, _git_dir, common_dir, thread_prefix = _resolve_git_context(git_bin, thread)

    verify_res = _run_git(git_bin, toplevel, ["cat-file", "-e", f"{commit_sha}^{{commit}}"])
    if verify_res.returncode != 0:
        raise OpsError(f"commit {commit_sha} does not exist in git repository")
    short_res = _run_git(git_bin, toplevel, ["rev-parse", "--short", f"{commit_sha}^{{commit}}"])
    short_sha = short_res.stdout.strip() if short_res.returncode == 0 else commit_sha[:7]

    if args.dry_run:
        has_head = _run_git(git_bin, toplevel, ["rev-parse", "--verify", "HEAD"]).returncode == 0
        plan = _compute_rollback_plan(
            git_bin, toplevel, thread_prefix, thread, config, commit_sha, short_sha, has_head, core,
        )
        print(f"Dry run: rollback {thread.root.name} to cycle {args.cycle} ({short_sha})")
        if plan["restore"]:
            print(f"Would restore ({len(plan['restore'])}):")
            for rel, _repo_rel, _mode, _data in plan["restore"]:
                print(f"  {rel}")
        if plan["remove"]:
            print(f"Would remove ({len(plan['remove'])}):")
            for rel in plan["remove"]:
                print(f"  {rel}")
        if not plan["restore"] and not plan["remove"]:
            print(f"No thread file changes needed (already matches cycle {args.cycle}).")
        if plan["preserved_sealed"]:
            names = ", ".join(plan["preserved_sealed"])
            print(f"Note: preserved sealed {names} (differs from cycle {args.cycle}; seal kept intact).")
        return 0

    # Strict lock hierarchy: ThreadLock -> .loom/done.lock -> <common_dir>/loom-commit.lock
    thread_root_resolved = thread.root.resolve()
    lock = core.ThreadLock(thread)
    lock.acquire({
        "pid": os.getpid(),
        "agent": "rollback",
        "started": core.now(),
        "cycle": len(cycles) + 1,
        "gpu": "",
        "gpu_mode": "",
    })
    try:
        with core._open_lockfile(thread.store / "done.lock") as done_handle:
            fcntl.flock(done_handle.fileno(), fcntl.LOCK_EX)
            try:
                with core._open_lockfile(common_dir / "loom-commit.lock") as commit_handle:
                    fcntl.flock(commit_handle.fileno(), fcntl.LOCK_EX)
                    try:
                        has_head = _check_clean_index(git_bin, toplevel)

                        # Re-read cycles under locks to prevent TOCTOU.
                        cycles = thread.cycles()
                        if args.cycle > len(cycles):
                            raise OpsError(f"cycle {args.cycle} out of range (1..{len(cycles)})")
                        plan = _compute_rollback_plan(
                            git_bin, toplevel, thread_prefix, thread, config,
                            commit_sha, short_sha, has_head, core,
                        )
                        restore_list = plan["restore"]
                        remove_list = plan["remove"]
                        preserved_sealed = plan["preserved_sealed"]

                        # 1. Unlink post-N files and prune empty dirs strictly below thread.root.
                        for rel in remove_list:
                            dest = _verify_safe_thread_path(thread_root_resolved, rel)
                            if dest.is_symlink() or dest.is_file():
                                dest.unlink()
                            parent = dest.parent
                            while parent != thread_root_resolved and parent.is_relative_to(thread_root_resolved):
                                try:
                                    parent.rmdir()
                                except OSError:
                                    break
                                parent = parent.parent

                        # 2. Extract target bytes directly to worktree (never mutating .git/index).
                        for rel, _repo_rel, mode, data in restore_list:
                            dest = _verify_safe_thread_path(thread_root_resolved, rel)
                            cur = thread_root_resolved
                            for part in Path(rel).parts[:-1]:
                                cur = cur / part
                                if cur.is_symlink():
                                    bad = cur.relative_to(thread_root_resolved).as_posix()
                                    raise OpsError(f"refusing to write through symlink directory: {bad}")
                                if cur.exists() and not cur.is_dir():
                                    bad = cur.relative_to(thread_root_resolved).as_posix()
                                    raise OpsError(f"cannot create directory over existing file: {bad}")
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            if dest.is_symlink():
                                dest.unlink()
                            elif dest.is_dir():
                                try:
                                    _remove_empty_dir_tree(dest, thread_root_resolved)
                                except OSError:
                                    raise OpsError(
                                        f"cannot restore file {rel}: non-empty directory exists at path"
                                    )
                            if mode == "120000":
                                link_target = data.decode("utf-8", errors="surrogateescape")
                                _atomic_replace_symlink(dest, link_target)
                            else:
                                _atomic_write_bytes(dest, data, executable=(mode == "100755"))

                        # 3. Optional forward commit when auto_commit is enabled and files changed.
                        new_commit_sha, commit_warn = None, None
                        changed_files = bool(restore_list or remove_list)
                        if config["cycle"].get("auto_commit") and changed_files:
                            touched_repo_paths: set[str] = {
                                repo_rel for _rel, repo_rel, _mode, _data in restore_list
                            }
                            for rel in remove_list:
                                repo_rel = (
                                    rel if thread_prefix == Path(".")
                                    else (thread_prefix / rel).as_posix()
                                )
                                touched_repo_paths.add(repo_rel)
                            new_commit_sha, commit_warn = _forward_commit_rollback(
                                git_bin, toplevel, thread_prefix, thread, config,
                                args.cycle, short_sha, touched_repo_paths, has_head, core,
                            )

                        # 4. Append rollback record to cycles.jsonl (never truncate).
                        number = len(cycles) + 1
                        used_disk, _ = core.disk(thread.root)
                        record_commit = new_commit_sha or short_sha
                        entry = {
                            "n": number,
                            "ts": core.now(),
                            "kind": "rollback",
                            "rollback_to": args.cycle,
                            "target_commit": short_sha,
                            "commit": record_commit,
                            "note": f"Rolled back thread files to cycle {args.cycle} ({short_sha}).",
                            "disk": used_disk,
                            "next": core.next_step(thread),
                        }
                        core.append_jsonl(thread.store / "cycles.jsonl", entry)

                        # 5. Clear cleanup baseline, clear stale last_run, and refresh snapshot.json immediately.
                        core.clear_cleanup_baseline(thread)
                        clear_last_run = getattr(core, "clear_last_run", None)
                        if callable(clear_last_run):
                            clear_last_run(thread)
                        core.save_snapshot(thread, core.take_snapshot(thread, cache_text=True))
                    finally:
                        fcntl.flock(commit_handle.fileno(), fcntl.LOCK_UN)
            finally:
                fcntl.flock(done_handle.fileno(), fcntl.LOCK_UN)
    finally:
        lock.release()

    print(
        f"Rolled back {thread.root.name} to cycle {args.cycle} ({short_sha}): "
        f"restored {len(restore_list)}, removed {len(remove_list)} "
        f"[cycle {number}, commit {record_commit}]."
    )
    if preserved_sealed:
        names = ", ".join(preserved_sealed)
        print(f"Note: preserved sealed {names} (differs from cycle {args.cycle}; seal kept intact).")
    if commit_warn:
        print(f"Note: {commit_warn}")
    return 0


# ---------------------------------------------------------------------------
# loom answer [--home THREAD] [--next STEP] MESSAGE
# ---------------------------------------------------------------------------

def _parse_state_sections(text: str) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Split STATE.md into preamble lines and an ordered list of (heading, body_lines)."""
    preamble: list[str] = []
    ordered: list[tuple[str, list[str]]] = []
    current: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            body: list[str] = []
            ordered.append((heading, body))
            current = body
        elif current is None:
            preamble.append(line)
        else:
            current.append(line)
    while preamble and not preamble[-1].strip():
        preamble.pop()
    if not preamble:
        preamble = ["# State"]
    return preamble, ordered


def _render_state_sections(
    preamble: list[str],
    ordered: list[tuple[str, str]],
) -> str:
    blocks = ["\n".join(preamble).rstrip()]
    for heading, body in ordered:
        body_clean = body.strip()
        blocks.append(f"## {heading}\n{body_clean}" if body_clean else f"## {heading}")
    return "\n\n".join(blocks) + "\n"


def _next_step_hash(text: str, core) -> str:
    return hashlib.sha256(core.flat(text).encode()).hexdigest()[:12]


def cmd_answer(args, core) -> int:
    flat_msg = core.flat(args.message)
    if not flat_msg or core.blank(flat_msg):
        raise OpsError("answer message must not be blank")
    flat_next: str | None = None
    if args.next_step is not None:
        flat_next = core.flat(args.next_step)
        if not flat_next or core.blank(flat_next):
            raise OpsError("--next must not be blank")
        if flat_next.startswith("## "):
            flat_next = "- " + flat_next

    thread = core.Thread(args.home)
    config = thread.config()
    sealed = thread.seal()
    if sealed != "sealed":
        raise OpsError(
            f"{core.CHARTER} is {sealed}; seal the thread with `loom seal` before running `loom answer`"
        )
    state_path = thread.root / core.STATE
    if state_path.is_symlink():
        raise OpsError(f"{core.STATE} must be a regular file, not a symlink")
    if not state_path.is_file():
        raise OpsError(f"{core.STATE} is missing or empty; create it before running `loom answer`")
    try:
        initial_state_text = state_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        raise OpsError(f"{core.STATE} could not be read: {exc}") from exc
    if not initial_state_text.strip():
        raise OpsError(f"{core.STATE} is missing or empty; create it before running `loom answer`")

    cycles = thread.cycles()
    lock = core.ThreadLock(thread)
    lock.acquire({
        "pid": os.getpid(),
        "agent": "answer",
        "started": core.now(),
        "cycle": len(cycles) + 1,
        "gpu": "",
        "gpu_mode": "",
    })
    try:
        # Re-validate under ThreadLock to avoid TOCTOU races.
        sealed = thread.seal()
        if sealed != "sealed":
            raise OpsError(
                f"{core.CHARTER} is {sealed}; seal the thread with `loom seal` before running `loom answer`"
            )
        try:
            state_text = state_path.read_text(encoding="utf-8") if state_path.is_file() else ""
        except (UnicodeDecodeError, OSError) as exc:
            raise OpsError(f"{core.STATE} could not be read: {exc}") from exc
        if not state_text.strip():
            raise OpsError(f"{core.STATE} is missing or empty; create it before running `loom answer`")

        cycles = thread.cycles()
        prev_next_hash = core.next_step(thread)
        last_cycle_next_hash = str(cycles[-1].get("next") or "") if cycles else ""
        forbidden_hashes = {h for h in (prev_next_hash, last_cycle_next_hash) if h}

        preamble, raw_sections = _parse_state_sections(state_text)
        # Preserve original heading casing and all custom sections; deduplicate the 3
        # standard Loom headings by keeping their last occurrence (matching core.sections).
        standard_keys = ("big picture", "next", "waiting on the researcher")
        last_idx: dict[str, int] = {}
        for idx, (heading, _body) in enumerate(raw_sections):
            low = heading.lower()
            if low in standard_keys:
                last_idx[low] = idx

        sec_map = core.sections(state_text)
        old_big = (sec_map.get("big picture") or "").strip()
        old_next = (sec_map.get("next") or "").strip()

        date_str = core.now()[:10]
        decision_line = f"- Researcher decision ({date_str}): {flat_msg}"
        new_big = decision_line if core.blank(old_big) else f"{old_big}\n{decision_line}"

        if flat_next is not None:
            new_next = flat_next
        elif not core.blank(old_next):
            new_next = f"{core.first_line(old_next)} — apply researcher decision: {core.clip(flat_msg, 160)}"
        else:
            new_next = f"Apply researcher decision: {core.clip(flat_msg, 180)}"

        if _next_step_hash(new_next, core) in forbidden_hashes:
            new_next = f"{new_next} (answered)"
        suffix_n = 2
        while _next_step_hash(new_next, core) in forbidden_hashes:
            new_next = f"{new_next} ({date_str}-{suffix_n})"
            suffix_n += 1

        new_bodies = {
            "big picture": new_big,
            "next": new_next,
            "waiting on the researcher": "Nothing.",
        }
        canonical_titles = {
            "big picture": "Big picture",
            "next": "Next",
            "waiting on the researcher": "Waiting on the researcher",
        }

        rebuilt: list[tuple[str, str]] = []
        placed: set[str] = set()
        for idx, (heading, body_lines) in enumerate(raw_sections):
            low = heading.lower()
            if low in standard_keys:
                if idx != last_idx[low]:
                    continue
                rebuilt.append((heading, new_bodies[low]))
                placed.add(low)
            else:
                rebuilt.append((heading, "\n".join(body_lines).strip()))

        for key in standard_keys:
            if key not in placed:
                rebuilt.append((canonical_titles[key], new_bodies[key]))

        rendered = _render_state_sections(preamble, rebuilt)
        core.atomic_write(state_path, rendered)

        clear_last_run = getattr(core, "clear_last_run", None)
        if callable(clear_last_run):
            clear_last_run(thread)
    finally:
        lock.release()

    line_count = len(rendered.splitlines())
    limit = int(config["budget"]["state_lines"])
    print(f"Answered {thread.root.name}: updated {core.STATE} and cleared waiting state.")
    print(f"  next  {core.clip(new_next, 110)}")
    if line_count > limit:
        print(
            f"Warning: {core.STATE} is {line_count} lines (budget is {limit}); "
            "shorten it or let the next cleanup cycle trim it."
        )
    return 0


# ---------------------------------------------------------------------------
# loom report [FOLDERS...] [--json | --csv]
# ---------------------------------------------------------------------------

def _as_int(value, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) else default
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return default
    return default


def _as_nonneg_int(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value >= 0 and value == int(value) else None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            num = int(raw)
        except ValueError:
            return None
        return num if num >= 0 else None
    return None


def _as_float(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) and num >= 0.0 else None
    if isinstance(value, str):
        try:
            num = float(value.strip())
        except ValueError:
            return None
        return num if math.isfinite(num) and num >= 0.0 else None
    return None


def _concrete_gpu_count(raw_gpu, core) -> int:
    if not raw_gpu or isinstance(raw_gpu, bool):
        return 0
    try:
        parsed = core.parse_gpu_spec(raw_gpu)
    except (core._pool.PoolError, ValueError, TypeError):
        return 0
    if not parsed or parsed.lower() == "none" or core._pool.pool_request_count(parsed) > 0:
        return 0
    return len([tok for tok in parsed.split(",") if tok.strip()])


def _fallback_is_last_run_failed(last_run: dict | None, cycles: list[dict], *, finished: bool = False) -> bool:
    if not isinstance(last_run, dict) or finished:
        return False
    if _as_int(last_run.get("exit_code"), 0) == 0:
        return False
    for key in ("last_cycle_n", "cycles_total"):
        val = last_run.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return len(cycles) <= val
    return not cycles or str(last_run.get("ts", "")) >= str(cycles[-1].get("ts", ""))


def _parse_iso_ts(raw) -> _dt.datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    val = raw.strip()
    if val.endswith("Z"):
        val = val[:-1] + "+00:00"
    try:
        dt = _dt.datetime.fromisoformat(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        return dt
    except ValueError:
        return None


def _error_report_row(root: Path, exc: Exception) -> dict:
    return {
        "thread": root.name,
        "root": str(root),
        "status": "error",
        "sealed": "error",
        "finished": False,
        "verified": False,
        "finished_verified": False,
        "finished_unverified": False,
        "cycles_total": 0,
        "cycles_principle": 0,
        "cycles_detail": 0,
        "cycles_stepback": 0,
        "cycles_cleanup": 0,
        "cycles_waiting": 0,
        "cycles_finished": 0,
        "rollbacks": 0,
        "principle_ratio": None,
        "oscillations": 0,
        "stepback_code_edits": 0,
        "baseline_missing_cycles": 0,
        "files": 0,
        "files_budget": 0,
        "depth": 0,
        "depth_budget": 0,
        "state_lines": 0,
        "state_lines_budget": 0,
        "within_budget": False,
        "budget_violations": 0,
        "net_loc_delta": 0,
        "net_bytes_delta": 0,
        "lines_added": 0,
        "lines_deleted": 0,
        "disk_peak_pct": 0,
        "commits": 0,
        "elapsed_seconds": 0,
        "gpu_config": "",
        "running": False,
        "agents": [],
        "error": str(exc),
        "last_exit_code": None,
        "last_stop_reason": "",
        "total_cycle_seconds": 0.0,
        "median_cycle_seconds": None,
        "total_gpu_seconds": 0.0,
        "total_tokens_in": 0,
        "total_tokens_out": 0,
    }


def _collect_thread_metrics(root: Path, core) -> tuple[dict, dict | None]:
    thread = core.Thread(str(root))
    config = thread.config()
    cycles = thread.cycles()
    report = core.inspect(thread)
    live = core.running_info(thread)
    files = thread.files()
    depth = max((len(p.parts) - 1 for p in files), default=0)
    state_lines = len(thread.text(core.STATE).splitlines())
    budget = config["budget"]

    last = cycles[-1] if cycles else None
    finished = bool(report["finished"])
    verified = bool(
        finished
        and last
        and last.get("kind") == "finished"
        and bool(last.get("verified"))
    )

    load_last_run = getattr(core, "load_last_run", None)
    last_run = load_last_run(thread) if callable(load_last_run) else None
    if last_run is None and not callable(load_last_run):
        lr_path = thread.store / "last_run.json"
        if lr_path.is_file():
            try:
                raw_lr = json.loads(lr_path.read_text(encoding="utf-8"))
                if isinstance(raw_lr, dict):
                    last_run = raw_lr
            except (OSError, json.JSONDecodeError):
                last_run = None
    is_failed_fn = getattr(core, "is_last_run_failed", None)
    if callable(is_failed_fn):
        last_run_failed = bool(is_failed_fn(last_run, cycles, finished=finished))
    else:
        last_run_failed = _fallback_is_last_run_failed(last_run, cycles, finished=finished)

    is_waiting_fn = getattr(core, "is_thread_waiting", None)
    if callable(is_waiting_fn):
        is_waiting = bool(is_waiting_fn(thread, cycles))
    else:
        is_waiting = bool(
            last and last.get("kind") == "waiting"
            and core.next_step(thread) == last.get("next")
            and not core.blank(core.sections(thread.text(core.STATE)).get("waiting on the researcher"))
        )

    if live is not None:
        status = "running"
    elif finished:
        status = "finished"
    elif last_run_failed:
        status = "failed"
    elif is_waiting:
        status = "waiting"
    else:
        status = "idle"

    kind_counts = {
        "principle": 0,
        "detail": 0,
        "stepback": 0,
        "cleanup": 0,
        "waiting": 0,
        "finished": 0,
        "rollback": 0,
    }
    oscillations = 0
    work_nexts: list[str] = []
    stepback_code_edits = 0
    baseline_missing_cycles = 0
    net_loc_delta = 0
    net_bytes_delta = 0
    lines_added = 0
    lines_deleted = 0
    disk_peak = int(report["disk"])
    commits = 0
    agents_seen: list[str] = []
    agents_set: set[str] = set()
    first_ts: _dt.datetime | None = None
    last_ts: _dt.datetime | None = None
    cycle_durations: list[float] = []
    total_gpu_seconds = 0.0
    total_tokens_in = 0
    total_tokens_out = 0

    for cycle in cycles:
        kind = str(cycle.get("kind") or "")
        if kind in kind_counts:
            kind_counts[kind] += 1

        if kind in ("stepback", "rollback"):
            work_nexts = []
        elif kind in core.WORK:
            nxt = cycle.get("next")
            if isinstance(nxt, str) and nxt:
                if nxt in work_nexts:
                    oscillations += 1
                work_nexts.append(nxt)

        diff = cycle.get("diff")
        if isinstance(diff, dict):
            if diff.get("baseline_missing"):
                baseline_missing_cycles += 1
            if kind == "stepback" and _as_int(diff.get("code_changed", 0)) > 0:
                stepback_code_edits += 1
            net_loc_delta += _as_int(diff.get("loc_delta", 0))
            net_bytes_delta += _as_int(diff.get("bytes_delta", 0))
            lines_added += _as_int(diff.get("lines_added", 0))
            lines_deleted += _as_int(diff.get("lines_deleted", 0))

        dur = _as_float(cycle.get("duration_s"))
        if dur is not None:
            cycle_durations.append(dur)
            gpu_count = _concrete_gpu_count(cycle.get("gpu"), core)
            if gpu_count > 0:
                total_gpu_seconds += dur * gpu_count

        tin = _as_nonneg_int(cycle.get("tokens_in"))
        if tin is not None:
            total_tokens_in += tin
        tout = _as_nonneg_int(cycle.get("tokens_out"))
        if tout is not None:
            total_tokens_out += tout

        c_disk = cycle.get("disk")
        if isinstance(c_disk, (int, float)) and not isinstance(c_disk, bool) and math.isfinite(c_disk):
            disk_peak = max(disk_peak, int(c_disk))

        if cycle.get("commit"):
            commits += 1

        ag = str(cycle.get("agent") or "").strip()
        if ag and ag not in agents_set:
            agents_set.add(ag)
            agents_seen.append(ag)

        dt = _parse_iso_ts(cycle.get("ts"))
        if dt is not None:
            if first_ts is None:
                first_ts = dt
            last_ts = dt

    work_total = kind_counts["principle"] + kind_counts["detail"]
    principle_ratio = round(kind_counts["principle"] / work_total, 4) if work_total > 0 else None
    elapsed_seconds = (
        max(0, int(round((last_ts - first_ts).total_seconds())))
        if first_ts is not None and last_ts is not None
        else 0
    )
    total_cycle_seconds = round(sum(cycle_durations), 3)
    median_cycle_seconds = round(float(statistics.median(cycle_durations)), 3) if cycle_durations else None
    total_gpu_seconds = round(total_gpu_seconds, 3)

    if isinstance(last_run, dict):
        raw_rc = last_run.get("exit_code")
        last_exit_code = None if (raw_rc is None or isinstance(raw_rc, bool)) else _as_int(raw_rc, 0)
        last_stop_reason = str(last_run.get("reason") or "")
    else:
        last_exit_code = None
        last_stop_reason = ""

    row = {
        "thread": thread.root.name,
        "root": str(thread.root),
        "status": status,
        "sealed": report["sealed"],
        "finished": finished,
        "verified": verified,
        "finished_verified": bool(finished and verified),
        "finished_unverified": bool(finished and not verified),
        "cycles_total": len(cycles),
        "cycles_principle": kind_counts["principle"],
        "cycles_detail": kind_counts["detail"],
        "cycles_stepback": kind_counts["stepback"],
        "cycles_cleanup": kind_counts["cleanup"],
        "cycles_waiting": kind_counts["waiting"],
        "cycles_finished": kind_counts["finished"],
        "rollbacks": kind_counts["rollback"],
        "principle_ratio": principle_ratio,
        "oscillations": oscillations,
        "stepback_code_edits": stepback_code_edits,
        "baseline_missing_cycles": baseline_missing_cycles,
        "files": len(files),
        "files_budget": int(budget["files"]),
        "depth": depth,
        "depth_budget": int(budget["depth"]),
        "state_lines": state_lines,
        "state_lines_budget": int(budget["state_lines"]),
        "within_budget": not bool(report["budget_problems"]),
        "budget_violations": len(report["budget_problems"]),
        "net_loc_delta": net_loc_delta,
        "net_bytes_delta": net_bytes_delta,
        "lines_added": lines_added,
        "lines_deleted": lines_deleted,
        "disk_peak_pct": disk_peak,
        "commits": commits,
        "elapsed_seconds": elapsed_seconds,
        "gpu_config": core.parse_gpu_spec(config["resources"].get("gpu", "")),
        "running": live is not None,
        "agents": agents_seen,
        "error": "",
        "last_exit_code": last_exit_code,
        "last_stop_reason": last_stop_reason,
        "total_cycle_seconds": total_cycle_seconds,
        "median_cycle_seconds": median_cycle_seconds,
        "total_gpu_seconds": total_gpu_seconds,
        "total_tokens_in": total_tokens_in,
        "total_tokens_out": total_tokens_out,
    }
    return row, live


def _build_portfolio_summary(rows: list[dict], gpu_owners: dict[str, list[str]], roots: list[Path], core) -> dict:
    total = len(rows)
    finished = sum(1 for r in rows if r["finished"])
    finished_verified = sum(1 for r in rows if r["finished_verified"])
    finished_unverified = sum(1 for r in rows if r["finished_unverified"])
    within_budget = sum(1 for r in rows if r["within_budget"] and r["status"] != "error")
    running = sum(1 for r in rows if r["status"] == "running")
    failed = sum(1 for r in rows if r["status"] == "failed")
    waiting = sum(1 for r in rows if r["status"] == "waiting")
    idle = sum(1 for r in rows if r["status"] == "idle")
    errors = sum(1 for r in rows if r["status"] == "error")

    total_principle = sum(r["cycles_principle"] for r in rows)
    total_detail = sum(r["cycles_detail"] for r in rows)
    total_work = total_principle + total_detail
    principle_ratio = round(total_principle / total_work, 4) if total_work > 0 else None
    total_gpu_seconds = round(sum(float(r.get("total_gpu_seconds") or 0.0) for r in rows), 3)
    total_tokens_in = sum(int(r.get("total_tokens_in") or 0) for r in rows)
    total_tokens_out = sum(int(r.get("total_tokens_out") or 0) for r in rows)

    gpu_conflicts = sum(1 for owners in gpu_owners.values() if len(owners) > 1)
    pool_dir = core._pool.default_pool_dir(roots[0] if roots else Path.cwd())
    configured_pool = os.environ.get("LOOM_GPU_POOL", "").strip()
    try:
        pool_ids = core._pool.parse_gpu_pool_list(configured_pool) if configured_pool else None
    except core._pool.PoolError:
        pool_ids = None
    leases = core._pool.pool_status(pool_dir, pool_ids)
    active_gpu_leases = sum(1 for holder in leases.values() if holder is not None)
    active_cooldowns = len(core._agents.active_cooldowns())

    return {
        "threads_total": total,
        "threads_finished": finished,
        "threads_verified": finished_verified,
        "finished_verified": finished_verified,
        "finished_unverified": finished_unverified,
        "threads_within_budget": within_budget,
        "threads_running": running,
        "threads_failed": failed,
        "threads_waiting": waiting,
        "threads_idle": idle,
        "threads_error": errors,
        "completion_rate": round(finished / total, 4) if total > 0 else 0.0,
        "budget_compliance_rate": round(within_budget / total, 4) if total > 0 else 0.0,
        "cycles_total": sum(r["cycles_total"] for r in rows),
        "rollbacks_total": sum(r["rollbacks"] for r in rows),
        "baseline_missing_cycles_total": sum(r["baseline_missing_cycles"] for r in rows),
        "principle_ratio": principle_ratio,
        "oscillations_total": sum(r["oscillations"] for r in rows),
        "stepback_code_edits_total": sum(r["stepback_code_edits"] for r in rows),
        "total_gpu_seconds": total_gpu_seconds,
        "total_tokens_in": total_tokens_in,
        "total_tokens_out": total_tokens_out,
        "gpu_conflicts": gpu_conflicts,
        "active_gpu_leases": active_gpu_leases,
        "active_cooldowns": active_cooldowns,
    }


def _render_report_table(rows: list[dict], summary: dict, core) -> str:
    out = [
        f"  {'THREAD':<18} {'STATUS':<9} {'CYC':>4} {'P/D':>7} {'BUDGET':<8} "
        f"{'LOC':>7} {'OSC':>3} {'RB':>2} {'GPU':<8} AGENTS"
    ]
    errors: list[tuple[str, str]] = []
    for row in rows:
        if row["status"] == "error":
            errors.append((row["thread"], row["error"]))
            out.append(
                f"  {core.clip(row['thread'], 18):<18} {'error':<9} {'-':>4} {'-':>7} "
                f"{'-':<8} {'-':>7} {'-':>3} {'-':>2} {'-':<8} -"
            )
            continue
        pd = f"{row['cycles_principle']}/{row['cycles_detail']}"
        b_txt = (
            f"{row['files']}/{row['files_budget']}"
            if row["within_budget"]
            else f"{row['files']}/{row['files_budget']}!"
        )
        loc = row["net_loc_delta"]
        loc_txt = f"+{loc}" if loc >= 0 else str(loc)
        gpu_txt = row["gpu_config"] or "-"
        ag_txt = ",".join(row["agents"]) if row["agents"] else "-"
        out.append(
            f"  {core.clip(row['thread'], 18):<18} {row['status']:<9} {row['cycles_total']:>4} "
            f"{pd:>7} {b_txt:<8} {loc_txt:>7} {row['oscillations']:>3} {row['rollbacks']:>2} "
            f"{core.clip(gpu_txt, 8):<8} {core.clip(ag_txt, 30)}"
        )

    pr = f"{summary['principle_ratio']:.2f}" if summary["principle_ratio"] is not None else "-"
    comp = f"{summary['completion_rate'] * 100:.0f}%"
    budg = f"{summary['budget_compliance_rate'] * 100:.0f}%"
    failed_part = f", {summary['threads_failed']} failed" if summary["threads_failed"] else ""
    tok_part = (
        f", {summary['total_tokens_in']}/{summary['total_tokens_out']} tokens (in/out)"
        if summary["total_tokens_in"] > 0 or summary["total_tokens_out"] > 0
        else ""
    )
    out += [
        "",
        (
            f"Portfolio: {summary['threads_finished']}/{summary['threads_total']} finished "
            f"({comp}; {summary['finished_verified']} verified, "
            f"{summary['finished_unverified']} unverified{failed_part}), "
            f"{summary['threads_within_budget']}/{summary['threads_total']} within budget ({budg}), "
            f"{summary['cycles_total']} cycles (principle ratio {pr}), "
            f"{summary['oscillations_total']} oscillations, "
            f"{summary['rollbacks_total']} rollbacks."
        ),
        (
            f"Resources: {summary['gpu_conflicts']} GPU conflict(s), "
            f"{summary['active_gpu_leases']} active GPU lease(s), "
            f"{summary['active_cooldowns']} active cooldown(s), "
            f"{summary['total_gpu_seconds']:.1f} GPU-s{tok_part}."
        ),
    ]
    if errors:
        out.append("")
        out.append("Errors:")
        for name, msg in errors:
            out.append(f"  {name}: {msg}")
    return "\n".join(out) + "\n"


def cmd_report(args, core) -> int:
    roots = core.discover_threads(args.folders, args.home)
    if not roots:
        msg = "No threads here. A thread is a folder with a CHARTER.md; `loom init NAME` makes one."
        stream = sys.stderr if (args.json or args.csv) else sys.stdout
        print(msg, file=stream)
        return 1

    rows: list[dict] = []
    gpu_owners: dict[str, list[str]] = {}
    had_error = False

    for root in roots:
        try:
            row, live = _collect_thread_metrics(root, core)
            rows.append(row)
            if live and live.get("gpu"):
                raw_gpu = str(live["gpu"]).strip()
                low_gpu = raw_gpu.lower()
                if low_gpu not in ("none", "pending", "auto", "pool") \
                        and not low_gpu.startswith(("auto:", "pool:")):
                    for gid in raw_gpu.split(","):
                        gid = gid.strip()
                        if gid:
                            gpu_owners.setdefault(gid, []).append(row["thread"])
        except (core.LoomError, core._pool.PoolError, core._agents.AgentError, OSError) as exc:
            had_error = True
            rows.append(_error_report_row(root, exc))

    summary = _build_portfolio_summary(rows, gpu_owners, roots, core)

    if args.json:
        payload = {"ts": core.now(), "threads": rows, "summary": summary}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif args.csv:
        writer = csv.DictWriter(
            sys.stdout,
            fieldnames=REPORT_CSV_COLUMNS,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["agents"] = ";".join(row["agents"])
            for nullable in ("principle_ratio", "last_exit_code", "median_cycle_seconds"):
                if csv_row.get(nullable) is None:
                    csv_row[nullable] = ""
            writer.writerow(csv_row)
    else:
        sys.stdout.write(_render_report_table(rows, summary, core))

    return 1 if had_error else 0


# ---------------------------------------------------------------------------
# loom doctor [FOLDER] [--json]
# ---------------------------------------------------------------------------

def _check_dir_writable(path: Path) -> tuple[bool, str]:
    if path.exists():
        if not path.is_dir():
            return False, f"{path} exists and is not a directory"
        probe = path / f".loom-doctor.{os.getpid()}.{threading.get_ident()}"
        try:
            with probe.open("w", encoding="utf-8") as handle:
                handle.write("")
            probe.unlink(missing_ok=True)
            return True, ""
        except OSError as exc:
            probe.unlink(missing_ok=True)
            return False, f"{path} is not writable ({exc.strerror or exc})"
    anc = path.parent
    while not anc.exists() and anc != anc.parent:
        anc = anc.parent
    if not anc.is_dir() or not os.access(anc, os.W_OK | os.X_OK):
        return False, f"parent directory {anc} is not writable for {path}"
    return True, ""


def _sanitize_alias_error(path: Path, exc: Exception) -> str:
    msg = str(exc)
    # Never echo arbitrary file lines that might contain api_key/secret literals.
    low = msg.lower()
    if any(tok in low for tok in ("api_key", "secret", "token", "sk-", "bearer")):
        return f"{path}: invalid TOML syntax"
    return msg


def _format_live_lock(info: dict) -> str:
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


def cmd_doctor(args, core) -> int:
    checks: list[dict] = []

    # Locate optional thread target cleanly without failing outside threads.
    explicit = args.folder or args.home
    target_dir = Path(explicit).expanduser().resolve() if explicit else Path.cwd().resolve()
    thread = None
    explicit_missing = False
    if explicit:
        if not target_dir.exists():
            explicit_missing = True
        elif (target_dir / core.CHARTER).is_file():
            thread = core.Thread(str(target_dir))
    else:
        try:
            thread = core.Thread(None)
        except core.LoomError:
            thread = None

    # 1. python
    ver = sys.version_info
    checks.append({
        "name": "python",
        "status": "ok" if ver >= (3, 11) else "fail",
        "detail": f"Python {ver.major}.{ver.minor}.{ver.micro}",
    })

    # 2. git
    git_bin = shutil.which("git")
    checks.append({
        "name": "git",
        "status": "ok" if git_bin else "warn",
        "detail": git_bin if git_bin else "git not found in PATH (auto_commit and rollback unavailable)",
    })

    # 3. gpus & pool_dir writability
    found_gpus = core.gpus()
    pool_base = thread.root if thread is not None else (target_dir if target_dir.is_dir() else Path.cwd())
    pool_dir = core._pool.default_pool_dir(pool_base)
    pool_ok, pool_err = _check_dir_writable(pool_dir)
    leases = core._pool.pool_status(pool_dir) if pool_dir.is_dir() else {}
    active_leases = sum(1 for holder in leases.values() if holder is not None)
    if not pool_ok:
        gpu_status = "fail"
        gpu_detail = pool_err
    elif found_gpus:
        gpu_status = "ok"
        gpu_detail = (
            f"{len(found_gpus)} GPU(s) detected; pool_dir={pool_dir} "
            f"({active_leases} active lease(s))"
        )
    else:
        gpu_status = "warn"
        gpu_detail = f"no GPUs detected (CPU-only); pool_dir={pool_dir} ({active_leases} active lease(s))"
    checks.append({
        "name": "gpus",
        "status": gpu_status,
        "detail": gpu_detail,
        "count": len(found_gpus),
        "active_leases": active_leases,
    })

    # 4. cooldowns
    cds = core._agents.active_cooldowns()
    if cds:
        cd_parts = [
            f"{prov} ({int(math.ceil(info['remaining']))}s)"
            for prov, info in sorted(cds.items())
        ]
        checks.append({
            "name": "cooldowns",
            "status": "warn",
            "detail": ", ".join(cd_parts),
            "active": sorted(cds),
        })
    else:
        checks.append({
            "name": "cooldowns",
            "status": "ok",
            "detail": "none active",
            "active": [],
        })

    # 5. clis (shutil.which ONLY — never invoke external CLIs)
    cli_found: dict[str, bool] = {}
    for name in CLI_NAMES:
        binary = core._agents.CLI_PRESETS[name][0]
        cli_found[name] = bool(shutil.which(binary))
    ready_clis = [name for name in CLI_NAMES if cli_found[name]]
    checks.append({
        "name": "clis",
        "status": "ok" if ready_clis else "warn",
        "detail": (
            "found: " + ", ".join(ready_clis)
            if ready_clis
            else "none found (checked: " + ", ".join(CLI_NAMES) + ")"
        ),
        "found": cli_found,
    })

    # 6. apis (env var NAMES + booleans ONLY — NEVER expose secret values or prefixes!)
    api_env_set: dict[str, bool] = {
        env_key: bool(os.environ.get(env_key, "").strip())
        for env_key in API_ENV_NAMES
    }
    set_env_names = [env_key for env_key in API_ENV_NAMES if api_env_set[env_key]]
    raw_api_base = os.environ.get("LOOM_API_BASE", "").strip()
    local_api = bool(raw_api_base and core._agents._is_local_url(raw_api_base))
    api_ready = bool(set_env_names or local_api)
    if api_ready:
        names = list(set_env_names)
        if local_api:
            names.append("LOOM_API_BASE (local)")
        api_status = "ok"
        api_detail = "set: " + ", ".join(names)
    elif ready_clis:
        api_status = "ok"
        api_detail = "none set (CLI agents available)"
    else:
        api_status = "warn"
        api_detail = "none set (and no CLI agents found)"
    checks.append({
        "name": "apis",
        "status": api_status,
        "detail": api_detail,
        "env": api_env_set,
        "local_api": local_api,
    })

    # 7. user_aliases (~/.loom/agents.toml or $LOOM_AGENTS_FILE)
    raw_agents_file = os.environ.get("LOOM_AGENTS_FILE")
    agents_path = Path(raw_agents_file).expanduser() if raw_agents_file else Path.home() / ".loom" / "agents.toml"
    if not agents_path.is_file():
        checks.append({
            "name": "user_aliases",
            "status": "ok",
            "detail": f"{agents_path} not present (using built-ins)",
            "aliases": [],
        })
    else:
        try:
            aliases = core._agents.load_user_aliases()
            alias_names = sorted(str(k) for k in aliases)
            sample = (", ".join(alias_names)) if alias_names else "none"
            checks.append({
                "name": "user_aliases",
                "status": "ok",
                "detail": f"{agents_path} valid ({len(alias_names)} alias(es): {sample})",
                "aliases": alias_names,
            })
        except (core._agents.AgentError, OSError) as exc:
            checks.append({
                "name": "user_aliases",
                "status": "fail",
                "detail": _sanitize_alias_error(agents_path, exc),
                "aliases": [],
            })

    # 8. claude_hooks, codex_hooks & antigravity_hooks (with stale script path detection)
    hook_home = str(thread.root) if thread is not None else (str(target_dir) if target_dir.is_dir() else None)
    health_fn = getattr(core._hooks, "hooks_health", None)
    valid_clients = set(getattr(core._hooks, "VALID_CONFIG_CLIENTS", ("claude",)))
    resolve_sig = _inspect.signature(core._hooks.resolve_settings_path)
    installed_sig = _inspect.signature(core._hooks.hooks_installed)

    def _build_hook_check(check_name: str, client: str, reinstall_cmd: str, label: str) -> dict:
        if client != "claude" and (
            client not in valid_clients
            or "client" not in resolve_sig.parameters
            or "client" not in installed_sig.parameters
        ):
            return {
                "name": check_name,
                "status": "warn",
                "detail": f"not installed (optional: run `{reinstall_cmd}` for {label})",
                "project": [],
                "user": [],
                "stale": [],
            }
        proj_path = (
            core._hooks.resolve_settings_path("project", None, hook_home, client=client)
            if "client" in resolve_sig.parameters
            else core._hooks.resolve_settings_path("project", None, hook_home)
        )
        user_path = (
            core._hooks.resolve_settings_path("user", None, hook_home, client=client)
            if "client" in resolve_sig.parameters
            else core._hooks.resolve_settings_path("user", None, hook_home)
        )
        if callable(health_fn):
            proj_info = health_fn(proj_path, client)
            user_info = health_fn(user_path, client)
            proj_events = list(proj_info.get("events") or [])
            user_events = list(user_info.get("events") or [])
            stale = sorted(set(proj_info.get("missing_scripts") or []) | set(user_info.get("missing_scripts") or []))
        else:
            proj_events = (
                core._hooks.hooks_installed(proj_path, client=client)
                if "client" in installed_sig.parameters
                else core._hooks.hooks_installed(proj_path)
            )
            user_events = (
                core._hooks.hooks_installed(user_path, client=client)
                if "client" in installed_sig.parameters
                else core._hooks.hooks_installed(user_path)
            )
            stale = []

        ready = ("PreToolUse" in proj_events and "Stop" in proj_events) or (
            "PreToolUse" in user_events and "Stop" in user_events
        )
        if stale:
            status = "warn"
            detail = (
                f"stale hook script missing on disk ({', '.join(stale)}); "
                f"re-run `{reinstall_cmd}`"
            )
        elif ready:
            where = []
            if proj_events:
                where.append(f"project ({', '.join(proj_events)})")
            if user_events:
                where.append(f"user ({', '.join(user_events)})")
            status = "ok"
            detail = "installed: " + "; ".join(where)
        else:
            status = "warn"
            detail = f"not installed (optional: run `{reinstall_cmd}` for {label})"
        return {
            "name": check_name,
            "status": status,
            "detail": detail,
            "project": proj_events,
            "user": user_events,
            "stale": stale,
        }

    checks.append(_build_hook_check(
        "claude_hooks", "claude", "loom hooks install", "interactive Claude Code",
    ))
    checks.append(_build_hook_check(
        "codex_hooks", "codex", "loom hooks install --client codex", "OpenAI Codex CLI",
    ))
    checks.append(_build_hook_check(
        "antigravity_hooks", "antigravity", "loom hooks install --client antigravity", "Antigravity",
    ))

    # 9. thread_* checks (only if pointing at / inside a thread, or explicit path missing)
    if explicit_missing:
        checks.append({
            "name": "thread_config",
            "status": "fail",
            "detail": f"folder not found: {explicit}",
        })
    elif thread is not None:
        config_ok = False
        try:
            thread.config()
            thread.cycles()
            config_ok = True
            checks.append({
                "name": "thread_config",
                "status": "ok",
                "detail": f"{core.CONFIG} and cycles.jsonl valid",
            })
        except core.LoomError as exc:
            checks.append({
                "name": "thread_config",
                "status": "fail",
                "detail": str(exc),
            })

        try:
            sealed = thread.seal()
            if sealed == "sealed":
                checks.append({
                    "name": "thread_seal",
                    "status": "ok",
                    "detail": f"{core.CHARTER} and {core.CONFIG} sealed",
                })
            elif sealed == "unsealed":
                checks.append({
                    "name": "thread_seal",
                    "status": "warn",
                    "detail": "not sealed yet (run `loom seal`)",
                })
            else:
                checks.append({
                    "name": "thread_seal",
                    "status": "fail",
                    "detail": f"{core.CHARTER} or {core.CONFIG} changed after sealing",
                })
        except core.LoomError as exc:
            checks.append({
                "name": "thread_seal",
                "status": "fail",
                "detail": str(exc),
            })

        if config_ok:
            try:
                rep = core.inspect(thread)
                if rep["disk"] >= rep["stop_at"]:
                    checks.append({
                        "name": "thread_budget",
                        "status": "fail",
                        "detail": f"disk {rep['disk']}% >= stop_at {rep['stop_at']}%",
                    })
                elif rep["budget_problems"] or rep["disk_problems"]:
                    probs = rep["budget_problems"] + rep["disk_problems"]
                    checks.append({
                        "name": "thread_budget",
                        "status": "warn",
                        "detail": "; ".join(probs),
                    })
                else:
                    checks.append({
                        "name": "thread_budget",
                        "status": "ok",
                        "detail": rep["facts"],
                    })
            except core.LoomError as exc:
                checks.append({
                    "name": "thread_budget",
                    "status": "fail",
                    "detail": str(exc),
                })

        live = core.running_info(thread)
        stop_present = (thread.store / "STOP").exists()
        if live is not None:
            checks.append({
                "name": "thread_lock",
                "status": "ok",
                "detail": f"active runner ({_format_live_lock(live)})",
            })
        elif stop_present:
            checks.append({
                "name": "thread_lock",
                "status": "warn",
                "detail": ".loom/STOP present (cleared on next `loom run`)",
            })
        else:
            checks.append({
                "name": "thread_lock",
                "status": "ok",
                "detail": "idle (no active runner lock)",
            })

    has_fail = any(c["status"] == "fail" for c in checks)
    if args.json:
        payload = {
            "ts": core.now(),
            "ok": not has_fail,
            "thread": str(thread.root) if thread is not None else None,
            "checks": checks,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        hdr = f"Loom doctor · {thread.root}" if thread is not None else "Loom doctor (no thread)"
        print(hdr)
        for c in checks:
            tag = c["status"].upper()
            print(f"  [{tag:<4}] {c['name']:<18} {c['detail']}")
        ok_n = sum(1 for c in checks if c["status"] == "ok")
        warn_n = sum(1 for c in checks if c["status"] == "warn")
        fail_n = sum(1 for c in checks if c["status"] == "fail")
        print(f"Summary: {ok_n} ok, {warn_n} warn, {fail_n} fail.")

    return 1 if has_fail else 0


# ---------------------------------------------------------------------------
# CLI registration
# ---------------------------------------------------------------------------

def register(sub, parents=None, core=None) -> None:
    if core is None:
        raise OpsError("ops.register requires live core module")
    shared = list(parents or [])

    cmd = sub.add_parser(
        "history",
        aliases=["log"],
        parents=shared,
        help="show chronological cycle history",
    )
    cmd.add_argument(
        "--last",
        type=int,
        default=20,
        metavar="N",
        help="show last N cycles (0 = all; default 20)",
    )
    cmd.add_argument("--json", action="store_true", help="emit cycle records as a JSON array")
    cmd.set_defaults(func=lambda args, _c=core: cmd_history(args, _c))

    cmd = sub.add_parser(
        "rollback",
        parents=shared,
        help="restore thread files to cycle N's git checkpoint (thread-scoped)",
    )
    cmd.add_argument("cycle", type=int, metavar="N", help="1-based cycle number to restore")
    cmd.add_argument(
        "--dry-run",
        action="store_true",
        help="preview files to restore/remove without modifying disk",
    )
    cmd.set_defaults(func=lambda args, _c=core: cmd_rollback(args, _c))

    cmd = sub.add_parser(
        "answer",
        parents=shared,
        help="record researcher decision in STATE.md and unblock a waiting thread",
    )
    cmd.add_argument(
        "--next",
        dest="next_step",
        metavar="STEP",
        help="explicit replacement text for `## Next` in STATE.md",
    )
    cmd.add_argument("message", help="researcher answer or decision to record")
    cmd.set_defaults(func=lambda args, _c=core: cmd_answer(args, _c))

    cmd = sub.add_parser(
        "report",
        parents=shared,
        help="portfolio metrics table, JSON, or CSV",
    )
    fmt = cmd.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="emit machine-readable JSON report")
    fmt.add_argument("--csv", action="store_true", help="emit fixed-column CSV rows")
    cmd.add_argument("folders", nargs="*", help="threads, or folders that contain threads")
    cmd.set_defaults(func=lambda args, _c=core: cmd_report(args, _c))

    cmd = sub.add_parser(
        "doctor",
        parents=shared,
        help="check environment, GPUs, agents, hooks, and thread health",
    )
    cmd.add_argument("folder", nargs="?", help="optional thread folder (default: --home or cwd)")
    cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON diagnostics")
    cmd.set_defaults(func=lambda args, _c=core: cmd_doctor(args, _c))
