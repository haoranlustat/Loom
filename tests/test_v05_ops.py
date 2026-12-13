"""End-to-end tests for Loom v0.5 Operational Recovery, Metrics, Diagnostics & Portfolio Walkthrough.

Standard library only (Python 3.11+):
    python3 -W default -m unittest tests/test_v05_ops.py -v
"""
from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"
PORTFOLIO_RUN_SH = REPO_ROOT / "examples" / "portfolio" / "run.sh"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v05_ops_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")

STATE_TPL = (
    "# State\n\n## Big picture\n{big}\n\n## Next\n{next}\n\n"
    "## Waiting on the researcher\n{asks}\n"
)


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )


class V05OpsBase(unittest.TestCase):
    limits = "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env_tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.env_dir = Path(self._env_tmp.name)
        self._cwd = os.getcwd()
        self._env_backup = dict(os.environ)
        os.chdir(self.root)
        for key in (
            "LOOM_HOME", "LOOM_NOW", "LOOM_GPU", "LOOM_GPU_POOL",
            "LOOM_COOLDOWN_SECONDS", "LOOM_AGENTS_FILE", "LOOM_GPU_IGNORE_UTIL",
            "LOOM_CYCLE_AGENT", "LOOM_API_BASE", "LOOM_API_KEY",
            "DEEPSEEK_API_KEY", "XAI_API_KEY", "OPENAI_API_KEY",
            "GEMINI_API_KEY", "ANTHROPIC_API_KEY",
        ):
            os.environ.pop(key, None)
        os.environ["LOOM_COOLDOWN_FILE"] = str(self.env_dir / "cooldown.json")
        os.environ["LOOM_GPU_POOL_DIR"] = str(self.env_dir / "gpus")
        os.environ["LOOM_AGENTS_FILE"] = str(self.env_dir / "agents.toml")
        self._probes = (loom.disk, loom.gpus)
        loom.disk = lambda path: (40, 500 * 2 ** 30)
        loom.gpus = lambda: []
        self.steps = 0

    def tearDown(self):
        loom.disk, loom.gpus = self._probes
        os.chdir(self._cwd)
        os.environ.clear()
        os.environ.update(self._env_backup)
        self._env_tmp.cleanup()
        self._tmp.cleanup()

    def run_loom(self, *argv):
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = loom.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def ok(self, *argv) -> str:
        code, stdout, stderr = self.run_loom(*argv)
        self.assertEqual(code, 0, f"stdout:\n{stdout}\nstderr:\n{stderr}")
        return stdout

    def make_thread(
        self,
        name: str | None = None,
        *,
        parent: Path | None = None,
        config_text: str | None = None,
        seal: bool = True,
    ) -> Path:
        base = parent if parent is not None else self.root
        folder = (base / name) if name else base
        self.ok("init", str(folder))
        charter = re.sub(r"<[^>]+>", f"Research objective for {folder.name}.", loom.CHARTER_TEMPLATE)
        (folder / "CHARTER.md").write_text(charter, encoding="utf-8")
        (folder / "loom.toml").write_text(
            self.limits if config_text is None else config_text,
            encoding="utf-8",
        )
        if seal:
            self.ok("seal", "--home", str(folder))
        return folder

    def set_state(
        self,
        folder: Path,
        *,
        big: str = "On track.",
        next_step: str | None = None,
        asks: str = "Nothing.",
    ) -> None:
        self.steps += 1
        nxt = f"Step {self.steps}." if next_step is None else next_step
        (folder / "STATE.md").write_text(
            STATE_TPL.format(big=big, next=nxt, asks=asks),
            encoding="utf-8",
        )

    def init_git_repo(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        _git(path, "init", "-q")
        _git(path, "config", "user.name", "Test User")
        _git(path, "config", "user.email", "test@loom.local")
        _git(path, "config", "commit.gpgsign", "false")


# ---------------------------------------------------------------------------
# 1. loom history (alias: loom log)
# ---------------------------------------------------------------------------

class TestHistory(V05OpsBase):
    def test_empty_history_text_and_json(self):
        t = self.make_thread("t1")
        out = self.ok("history", "--home", str(t))
        self.assertIn("No cycles recorded yet.", out)
        jout = self.ok("history", "--home", str(t), "--json")
        self.assertEqual(json.loads(jout), [])

    def test_history_and_log_alias_last_and_json(self):
        self.init_git_repo(self.root)
        cfg = "[cycle]\nauto_commit = true\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"
        t = self.make_thread("t1", config_text=cfg)
        for i in range(1, 5):
            os.environ["LOOM_NOW"] = f"2026-12-12T00:0{i}:00Z"
            os.environ["LOOM_CYCLE_AGENT"] = "claude" if i % 2 else "codex"
            (t / "exp.py").write_text(f"x = {i}\n", encoding="utf-8")
            self.set_state(t, next_step=f"Run step {i + 1}.")
            self.ok("done", "--home", str(t), "principle", f"Completed cycle {i} experiment.")

        full_hist = self.ok("history", "--home", str(t), "--last", "0")
        full_log = self.ok("log", "--home", str(t), "--last", "0")
        self.assertEqual(full_hist, full_log)
        lines = [ln for ln in full_hist.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 4)
        self.assertIn("c1", lines[0])
        self.assertIn("2026-12-12T00:01:00Z", lines[0])
        self.assertIn("principle", lines[0])
        self.assertIn("[claude]", lines[0])
        self.assertIn("Completed cycle 1 experiment.", lines[0])

        last_two = self.ok("history", "--home", str(t), "--last", "2")
        last_two_lines = [ln for ln in last_two.splitlines() if ln.strip()]
        self.assertEqual(len(last_two_lines), 2)
        self.assertIn("c3", last_two_lines[0])
        self.assertIn("c4", last_two_lines[1])

        jraw = self.ok("log", "--home", str(t), "--last", "2", "--json")
        jdata = json.loads(jraw)
        self.assertEqual([c["n"] for c in jdata], [3, 4])

        code, _out, err = self.run_loom("history", "--home", str(t), "--last", "-1")
        self.assertEqual(code, 2)
        self.assertIn("--last must be >= 0", err)


# ---------------------------------------------------------------------------
# 2. Thread-scoped loom rollback <N> [--dry-run]
# ---------------------------------------------------------------------------

class TestRollback(V05OpsBase):
    auto_cfg = (
        "[cycle]\nauto_commit = true\n"
        "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"
    )

    def test_rollback_dry_run_and_execute_forward_commit_and_snapshot(self):
        self.init_git_repo(self.root)
        t = self.make_thread("t1", config_text=self.auto_cfg)

        # Cycle 1: model.py v1 + executable run.sh
        (t / "model.py").write_text("VERSION = 1\n", encoding="utf-8")
        run_sh = t / "run.sh"
        run_sh.write_text("#!/bin/sh\necho v1\n", encoding="utf-8")
        run_sh.chmod(0o755)
        self.set_state(t, next_step="Try v2 architecture.")
        self.ok("done", "--home", str(t), "principle", "Implemented v1 model and runner.")

        # Cycle 2: modify model.py, strip +x on run.sh, add extra.py and sub/nested.py
        (t / "model.py").write_text("VERSION = 2\n", encoding="utf-8")
        run_sh.write_text("#!/bin/sh\necho v2\n", encoding="utf-8")
        run_sh.chmod(0o644)
        (t / "extra.py").write_text("unused = True\n", encoding="utf-8")
        (t / "sub").mkdir()
        (t / "sub" / "nested.py").write_text("nested = True\n", encoding="utf-8")
        self.set_state(t, next_step="Evaluate v2 architecture.")
        self.ok("done", "--home", str(t), "detail", "Added v2 changes and helper modules.")

        # Uncommitted untracked file + stale cleanup baseline
        (t / "temp_untracked.py").write_text("tmp = 1\n", encoding="utf-8")
        (t / ".loom" / "cleanup_baseline.json").write_text('{"files": {}}\n', encoding="utf-8")

        # Dry run must make ZERO mutations
        dry = self.ok("rollback", "--home", str(t), "1", "--dry-run")
        self.assertIn("model.py", dry)
        self.assertIn("run.sh", dry)
        self.assertIn("extra.py", dry)
        self.assertIn("sub/nested.py", dry)
        self.assertIn("temp_untracked.py", dry)
        self.assertEqual((t / "model.py").read_text(encoding="utf-8"), "VERSION = 2\n")
        self.assertTrue((t / "extra.py").exists())
        self.assertEqual(len(loom.Thread(str(t)).cycles()), 2)

        # Execute rollback
        rb_out = self.ok("rollback", "--home", str(t), "1")
        self.assertIn("Rolled back t1 to cycle 1", rb_out)
        self.assertEqual((t / "model.py").read_text(encoding="utf-8"), "VERSION = 1\n")
        self.assertEqual(run_sh.read_text(encoding="utf-8"), "#!/bin/sh\necho v1\n")
        self.assertTrue(bool(run_sh.stat().st_mode & stat.S_IXUSR))
        self.assertFalse((t / "extra.py").exists())
        self.assertFalse((t / "sub" / "nested.py").exists())
        self.assertFalse((t / "sub").exists())  # empty dir pruned
        self.assertFalse((t / "temp_untracked.py").exists())
        self.assertFalse((t / ".loom" / "cleanup_baseline.json").exists())

        # Git index must be clean and forward commit created
        self.assertEqual(_git(self.root, "diff", "--cached", "--name-only").stdout.strip(), "")
        last_msg = _git(self.root, "log", "-1", "--pretty=%s").stdout.strip()
        self.assertIn("loom: rollback to cycle 1", last_msg)

        # cycles.jsonl is never truncated and carries rollback record
        cycles = loom.Thread(str(t)).cycles()
        self.assertEqual(len(cycles), 3)
        rb_rec = cycles[-1]
        self.assertEqual(rb_rec["kind"], "rollback")
        self.assertEqual(rb_rec["rollback_to"], 1)
        self.assertTrue(rb_rec["target_commit"])
        self.assertTrue(rb_rec["commit"])
        self.assertEqual(rb_rec["n"], 3)

        # Snapshot refreshed: immediate stepback succeeds without false code-changed refusal
        self.set_state(t, next_step="Pivot after rollback to v1.")
        self.ok("done", "--home", str(t), "stepback", "Reviewed v1 baseline after rollback.")

    def test_rollback_resets_stepback_due_and_report_tracks_rollbacks_oscillations_conflicts(self):
        self.init_git_repo(self.root)
        t1 = self.make_thread("t1", config_text=self.auto_cfg)
        t2 = self.make_thread("t2", config_text=self.auto_cfg)

        # Create A -> B -> A oscillation on t1
        (t1 / "a.py").write_text("v = 1\n", encoding="utf-8")
        self.set_state(t1, next_step="Plan A")
        self.ok("done", "--home", str(t1), "principle", "Executed plan A first time.")

        (t1 / "a.py").write_text("v = 2\n", encoding="utf-8")
        self.set_state(t1, next_step="Plan B")
        self.ok("done", "--home", str(t1), "principle", "Executed plan B second.")

        (t1 / "a.py").write_text("v = 3\n", encoding="utf-8")
        self.set_state(t1, next_step="Plan A")
        self.ok("done", "--home", str(t1), "principle", "Returned to plan A oscillating.")

        self.assertIsNotNone(loom.step_back_due(loom.Thread(str(t1))))
        self.ok("rollback", "--home", str(t1), "1")
        # Rollback resets step_back_due counters
        self.assertIsNone(loom.step_back_due(loom.Thread(str(t1))))

        # Simulate GPU conflict across two live thread locks
        lock1 = loom.ThreadLock(loom.Thread(str(t1)))
        lock2 = loom.ThreadLock(loom.Thread(str(t2)))
        lock1.acquire({"pid": os.getpid(), "agent": "claude", "gpu": "0", "cycle": 1})
        lock2.acquire({"pid": os.getpid(), "agent": "codex", "gpu": "0", "cycle": 1})
        try:
            data = json.loads(self.ok("report", str(self.root), "--json"))
            by_name = {r["thread"]: r for r in data["threads"]}
            self.assertEqual(by_name["t1"]["oscillations"], 1)
            self.assertEqual(by_name["t1"]["rollbacks"], 1)
            self.assertEqual(data["summary"]["oscillations_total"], 1)
            self.assertEqual(data["summary"]["rollbacks_total"], 1)
            self.assertEqual(data["summary"]["gpu_conflicts"], 1)
        finally:
            lock2.release()
            lock1.release()

    def test_rollback_shared_repo_preserves_sibling_and_git_index_untouched(self):
        self.init_git_repo(self.root)
        t1 = self.make_thread("t1", config_text=self.auto_cfg)
        t2 = self.make_thread("t2", config_text=self.auto_cfg)

        (t1 / "a.py").write_text("a = 1\n", encoding="utf-8")
        self.set_state(t1, next_step="t1 step 2")
        self.ok("done", "--home", str(t1), "principle", "t1 cycle 1 baseline.")

        (t2 / "b.py").write_text("b = 1\n", encoding="utf-8")
        self.set_state(t2, next_step="t2 step 2")
        self.ok("done", "--home", str(t2), "principle", "t2 cycle 1 baseline.")

        (t1 / "a.py").write_text("a = 2\n", encoding="utf-8")
        (t1 / "bad.py").write_text("bad = 1\n", encoding="utf-8")
        self.set_state(t1, next_step="t1 step 3")
        self.ok("done", "--home", str(t1), "detail", "t1 cycle 2 regression.")

        # Untracked work-in-progress inside sibling t2
        (t2 / "wip.py").write_text("wip = 42\n", encoding="utf-8")
        head_before = _git(self.root, "rev-parse", "HEAD").stdout.strip()

        # Turn auto_commit off in t1 and re-seal to verify worktree-only restore leaves .git/index 100% clean
        (t1 / "loom.toml").write_text(self.limits, encoding="utf-8")
        self.ok("seal", "--home", str(t1))

        self.ok("rollback", "--home", str(t1), "1")
        self.assertEqual((t1 / "a.py").read_text(encoding="utf-8"), "a = 1\n")
        self.assertFalse((t1 / "bad.py").exists())
        # Sibling thread 100% untouched
        self.assertEqual((t2 / "b.py").read_text(encoding="utf-8"), "b = 1\n")
        self.assertEqual((t2 / "wip.py").read_text(encoding="utf-8"), "wip = 42\n")
        # HEAD did not move backwards and .git/index is completely untouched!
        self.assertEqual(_git(self.root, "rev-parse", "HEAD").stdout.strip(), head_before)
        self.assertEqual(_git(self.root, "diff", "--cached", "--name-only").stdout.strip(), "")

    def test_rollback_preserves_sealed_files_and_protected_boundaries(self):
        self.init_git_repo(self.root)
        t = self.make_thread("t1", config_text=self.auto_cfg)

        (t / "main.py").write_text("x = 1\n", encoding="utf-8")
        self.set_state(t, next_step="Step two.")
        self.ok("done", "--home", str(t), "principle", "First committed baseline.")

        # Researcher updates CHARTER.md and loom.toml and re-seals
        updated_charter = (t / "CHARTER.md").read_text(encoding="utf-8") + "\nUpdated scope note.\n"
        (t / "CHARTER.md").write_text(updated_charter, encoding="utf-8")
        updated_cfg = self.auto_cfg + "# updated comment\n"
        (t / "loom.toml").write_text(updated_cfg, encoding="utf-8")
        self.ok("seal", "--home", str(t))

        # Cycle 2 edits main.py and adds protected files/dirs
        (t / "main.py").write_text("x = 2\n", encoding="utf-8")
        (t / "scratch" / "temp.bin").write_text("scratch", encoding="utf-8")
        (t / "data").mkdir(exist_ok=True)
        (t / "data" / "dataset.csv").write_text("1,2\n", encoding="utf-8")
        (t / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (t / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
        (t / ".hidden_note").write_text("keep me\n", encoding="utf-8")
        child = self.make_thread("child", parent=t, config_text=self.limits)
        (child / "child_code.py").write_text("c = 1\n", encoding="utf-8")
        self.set_state(t, next_step="Step three.")
        self.ok("done", "--home", str(t), "detail", "Second cycle with extra artifacts.")

        out = self.ok("rollback", "--home", str(t), "1")
        self.assertIn("preserved sealed", out)
        self.assertEqual((t / "main.py").read_text(encoding="utf-8"), "x = 1\n")
        self.assertEqual((t / "CHARTER.md").read_text(encoding="utf-8"), updated_charter)
        self.assertEqual((t / "loom.toml").read_text(encoding="utf-8"), updated_cfg)
        self.assertEqual(loom.Thread(str(t)).seal(), "sealed")
        # All protected boundaries intact
        self.assertTrue((t / "scratch" / "temp.bin").is_file())
        self.assertTrue((t / "data" / "dataset.csv").is_file())
        self.assertTrue((t / ".env").is_file())
        self.assertTrue((t / ".env.local").is_file())
        self.assertTrue((t / ".hidden_note").is_file())
        self.assertTrue((child / "CHARTER.md").is_file())
        self.assertTrue((child / "child_code.py").is_file())

    def test_rollback_symlink_safety(self):
        self.init_git_repo(self.root)
        t = self.make_thread("t1", config_text=self.auto_cfg)
        (t / "pkg").mkdir()
        (t / "pkg" / "mod.py").write_text("v = 1\n", encoding="utf-8")
        (t / "core.py").write_text("core = 1\n", encoding="utf-8")
        self.set_state(t, next_step="Next step.")
        self.ok("done", "--home", str(t), "principle", "Committed baseline with pkg/mod.py.")

        outside = self.env_dir / "outside_secret.txt"
        outside.write_text("DO_NOT_TOUCH", encoding="utf-8")
        outside_dir = self.env_dir / "outside_dir"
        outside_dir.mkdir()

        # Replace core.py with symlink to outside file + add untracked symlink to outside file
        (t / "core.py").unlink()
        (t / "core.py").symlink_to(outside)
        (t / "evil_link.py").symlink_to(outside)

        self.ok("rollback", "--home", str(t), "1")
        self.assertFalse((t / "core.py").is_symlink())
        self.assertEqual((t / "core.py").read_text(encoding="utf-8"), "core = 1\n")
        self.assertFalse((t / "evil_link.py").exists() or (t / "evil_link.py").is_symlink())
        self.assertEqual(outside.read_text(encoding="utf-8"), "DO_NOT_TOUCH")

        # Symlink directory attack: replace pkg/ with symlink to outside_dir
        shutil.rmtree(t / "pkg")
        (t / "pkg").symlink_to(outside_dir)
        code, _out, err = self.run_loom("rollback", "--home", str(t), "1")
        self.assertEqual(code, 2)
        self.assertIn("symlink directory", err)
        self.assertFalse((outside_dir / "mod.py").exists())

    def test_rollback_restores_git_symlink_over_regular_file(self):
        """Regression for [P0-1]: restoring a tracked symlink over a regular file never raises FileExistsError."""
        self.init_git_repo(self.root)
        t = self.make_thread("t1", config_text=self.auto_cfg)
        (t / "real.py").write_text("val = 1\n", encoding="utf-8")
        (t / "alias.py").symlink_to("real.py")
        self.set_state(t, next_step="Replace alias with regular file.")
        self.ok("done", "--home", str(t), "principle", "Committed real.py and symlink alias.py.")

        (t / "alias.py").unlink()
        (t / "alias.py").write_text("val = 999\n", encoding="utf-8")
        (t / "extra.py").write_text("x = 1\n", encoding="utf-8")
        self.set_state(t, next_step="Next step.")
        self.ok("done", "--home", str(t), "detail", "Replaced symlink with regular file and extra.py.")

        self.ok("rollback", "--home", str(t), "1")
        self.assertTrue((t / "alias.py").is_symlink())
        self.assertEqual(os.readlink(t / "alias.py"), "real.py")
        self.assertFalse((t / "extra.py").exists())
        self.assertEqual(loom.Thread(str(t)).cycles()[-1]["kind"], "rollback")

    def test_rollback_empty_dir_succeeds_and_blocked_conflicts_prevent_partial_deletions(self):
        """Regression for [P0-2]: empty dirs at target file are cleared; non-empty/parent conflicts fail upfront."""
        self.init_git_repo(self.root)
        t = self.make_thread("t1", config_text=self.auto_cfg)
        (t / "mod").write_text("mod_v1\n", encoding="utf-8")
        (t / ".hidden").mkdir()
        (t / ".hidden" / "cfg.txt").write_text("cfg_v1\n", encoding="utf-8")
        self.set_state(t, next_step="Step 2.")
        self.ok("done", "--home", str(t), "principle", "Committed mod file and .hidden/cfg.txt.")

        # Case A: mod replaced by nested empty directory -> dry-run and execute both succeed
        (t / "mod").unlink()
        (t / "mod" / "empty_sub").mkdir(parents=True)
        (t / "extra.py").write_text("extra = 1\n", encoding="utf-8")
        self.ok("rollback", "--home", str(t), "1", "--dry-run")
        self.ok("rollback", "--home", str(t), "1")
        self.assertTrue((t / "mod").is_file() and not (t / "mod").is_symlink())
        self.assertEqual((t / "mod").read_text(encoding="utf-8"), "mod_v1\n")
        self.assertFalse((t / "extra.py").exists())

        # Case B: mod replaced by non-empty dir with protected .keep -> fails upfront, extra2.py untouched!
        (t / "mod").unlink()
        (t / "mod").mkdir()
        (t / "mod" / ".keep").write_text("protected\n", encoding="utf-8")
        (t / "extra2.py").write_text("keep_on_abort = True\n", encoding="utf-8")
        for extra_args in (("--dry-run",), ()):
            code, _out, err = self.run_loom("rollback", "--home", str(t), "1", *extra_args)
            self.assertEqual(code, 2)
            self.assertIn("non-empty directory", err)
            self.assertTrue((t / "extra2.py").is_file())
            self.assertTrue((t / "mod" / ".keep").is_file())
        shutil.rmtree(t / "mod")
        (t / "mod").write_text("mod_v1\n", encoding="utf-8")

        # Case C: parent directory .hidden replaced by protected regular file -> fails upfront, extra2.py untouched!
        shutil.rmtree(t / ".hidden")
        (t / ".hidden").write_text("blocking file\n", encoding="utf-8")
        for extra_args in (("--dry-run",), ()):
            code, _out, err = self.run_loom("rollback", "--home", str(t), "1", *extra_args)
            self.assertEqual(code, 2)
            self.assertIn("existing file blocks parent directory", err)
            self.assertTrue((t / "extra2.py").is_file())

    def test_rollback_preserves_state_md_when_absent_from_target_commit(self):
        """Regression for [P0-3]: rollback never deletes STATE.md if target commit omitted STATE.md."""
        self.init_git_repo(self.root)
        t = self.make_thread("t1", config_text=self.auto_cfg)
        (t / "exp.py").write_text("x = 1\n", encoding="utf-8")
        _git(self.root, "add", "t1/exp.py")
        _git(self.root, "commit", "-q", "-m", "manual c1 without STATE.md")
        c1_sha = _git(self.root, "rev-parse", "--short", "HEAD").stdout.strip()
        loom.append_jsonl(t / ".loom" / "cycles.jsonl", {
            "n": 1,
            "ts": "2026-12-12T00:00:00Z",
            "kind": "principle",
            "note": "Cycle 1 commit omitted STATE.md.",
            "disk": 40,
            "next": "aaaa1111bbbb",
            "commit": c1_sha,
        })

        # Cycle 2 auto-commits both exp.py and STATE.md
        (t / "exp.py").write_text("x = 2\n", encoding="utf-8")
        self.set_state(t, big="Preserved big picture.", next_step="Step 3.")
        self.ok("done", "--home", str(t), "detail", "Tracked STATE.md in cycle 2.")

        self.ok("rollback", "--home", str(t), "1")
        self.assertEqual((t / "exp.py").read_text(encoding="utf-8"), "x = 1\n")
        self.assertTrue((t / "STATE.md").is_file())
        self.assertIn("Preserved big picture.", (t / "STATE.md").read_text(encoding="utf-8"))
        self.ok("check", "--home", str(t))

    def test_rollback_refusals(self):
        # 1. Missing commit (auto_commit = false)
        t_nogit = self.make_thread("nogit", config_text=self.limits)
        (t_nogit / "a.py").write_text("x = 1\n", encoding="utf-8")
        self.set_state(t_nogit, next_step="Step 2.")
        self.ok("done", "--home", str(t_nogit), "principle", "Cycle without auto commit.")
        code, _out, err = self.run_loom("rollback", "--home", str(t_nogit), "1")
        self.assertEqual(code, 2)
        self.assertIn("no recorded git commit", err)

        # 2. Out of range cycle
        code, _out, err = self.run_loom("rollback", "--home", str(t_nogit), "9")
        self.assertEqual(code, 2)
        self.assertIn("out of range", err)

        # 3. Git thread refusals: running lock, dirty index, merge marker, zero-entry sha
        repo = self.root / "repo"
        self.init_git_repo(repo)
        (repo / "README.md").write_text("root\n", encoding="utf-8")
        _git(repo, "add", "README.md")
        _git(repo, "commit", "-q", "-m", "initial root commit")
        root_sha = _git(repo, "rev-parse", "--short", "HEAD").stdout.strip()

        t = self.make_thread("t1", parent=repo, config_text=self.auto_cfg)
        (t / "x.py").write_text("x = 1\n", encoding="utf-8")
        self.set_state(t, next_step="Step 2.")
        self.ok("done", "--home", str(t), "principle", "Cycle 1 in repo.")

        # 3a. Running thread refused
        lock = loom.ThreadLock(loom.Thread(str(t)))
        lock.acquire({"pid": os.getpid(), "agent": "test"})
        try:
            code, _out, err = self.run_loom("rollback", "--home", str(t), "1")
            self.assertEqual(code, 2)
            self.assertIn("already running", err)
        finally:
            lock.release()

        # 3b. Dirty git index refused
        (repo / "staged.txt").write_text("staged\n", encoding="utf-8")
        _git(repo, "add", "staged.txt")
        code, _out, err = self.run_loom("rollback", "--home", str(t), "1")
        self.assertEqual(code, 2)
        self.assertIn("staged changes", err)
        _git(repo, "reset", "-q", "--", "staged.txt")
        (repo / "staged.txt").unlink()

        # 3c. Merge marker in git_dir refused
        merge_head = repo / ".git" / "MERGE_HEAD"
        merge_head.write_text(root_sha + "\n", encoding="utf-8")
        try:
            code, _out, err = self.run_loom("rollback", "--home", str(t), "1")
            self.assertEqual(code, 2)
            self.assertIn("MERGE_HEAD", err)
        finally:
            merge_head.unlink()

        # 3d. Commit with zero entries under thread_prefix refused
        cycles_path = t / ".loom" / "cycles.jsonl"
        recs = [json.loads(line) for line in cycles_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        recs[0]["commit"] = root_sha
        cycles_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        code, _out, err = self.run_loom("rollback", "--home", str(t), "1")
        self.assertEqual(code, 2)
        self.assertIn("zero entries", err)
        self.assertTrue((t / "x.py").is_file())


# ---------------------------------------------------------------------------
# 3. loom report [FOLDERS...] [--json | --csv]
# ---------------------------------------------------------------------------

class TestReport(V05OpsBase):
    def test_report_verified_unverified_baseline_missing_and_formats(self):
        # Thread 1: finished with verify_cmd (verified)
        cfg_v = (
            '[cycle]\nverify_cmd = "true"\n'
            "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"
        )
        t1 = self.make_thread("t_verified", config_text=cfg_v)
        os.environ["LOOM_NOW"] = "2026-12-12T01:00:00Z"
        os.environ["LOOM_CYCLE_AGENT"] = "claude"
        (t1 / "a.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
        self.set_state(t1, next_step="Verify and finish.")
        self.ok("done", "--home", str(t1), "principle", "Implemented core algorithm.")
        os.environ["LOOM_NOW"] = "2026-12-12T01:05:00Z"
        self.ok("done", "--home", str(t1), "finished", "Verified all target metrics.")

        # Thread 2: finished without verify_cmd (unverified) + baseline_missing cycle
        t2 = self.make_thread("t_unverified", config_text=self.limits)
        (t2 / ".loom" / "snapshot.json").unlink()
        os.environ["LOOM_NOW"] = "2026-12-12T02:00:00Z"
        os.environ["LOOM_CYCLE_AGENT"] = "codex"
        (t2 / "b.py").write_text("x = 1\n", encoding="utf-8")
        self.set_state(t2, next_step="Finish unverified.")
        self.ok("done", "--home", str(t2), "detail", "Tweaked hyperparameters slightly.")
        os.environ["LOOM_NOW"] = "2026-12-12T02:02:00Z"
        self.ok("done", "--home", str(t2), "finished", "Done without verify gate.")

        # Performance guard: folder_size must NOT be called when thread_gb == 0
        orig_folder_size = loom.folder_size
        loom.folder_size = lambda _p: (_ for _ in ()).throw(AssertionError("folder_size must not be called"))
        try:
            table_out = self.ok("report", str(self.root))
            self.assertIn("t_verified", table_out)
            self.assertIn("t_unverified", table_out)
            self.assertIn("1 verified, 1 unverified", table_out)

            json_out = self.ok("report", str(self.root), "--json")
            data = json.loads(json_out)
            by_name = {r["thread"]: r for r in data["threads"]}
            self.assertTrue(by_name["t_verified"]["finished_verified"])
            self.assertFalse(by_name["t_verified"]["finished_unverified"])
            self.assertEqual(by_name["t_verified"]["elapsed_seconds"], 300)
            self.assertEqual(by_name["t_verified"]["net_loc_delta"], 2)
            self.assertEqual(by_name["t_verified"]["agents"], ["claude"])

            self.assertFalse(by_name["t_unverified"]["finished_verified"])
            self.assertTrue(by_name["t_unverified"]["finished_unverified"])
            self.assertEqual(by_name["t_unverified"]["baseline_missing_cycles"], 1)
            self.assertEqual(by_name["t_unverified"]["elapsed_seconds"], 120)

            summary = data["summary"]
            self.assertEqual(summary["threads_total"], 2)
            self.assertEqual(summary["threads_finished"], 2)
            self.assertEqual(summary["finished_verified"], 1)
            self.assertEqual(summary["finished_unverified"], 1)
            self.assertEqual(summary["baseline_missing_cycles_total"], 1)
            self.assertEqual(summary["completion_rate"], 1.0)
            self.assertEqual(summary["budget_compliance_rate"], 1.0)

            csv_out = self.ok("report", str(self.root), "--csv")
            rows = list(csv.DictReader(io.StringIO(csv_out)))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["thread"], "t_unverified")
            self.assertEqual(rows[1]["thread"], "t_verified")
            self.assertEqual(rows[1]["finished_verified"], "True")
            self.assertEqual(rows[0]["finished_unverified"], "True")
            self.assertEqual(rows[0]["baseline_missing_cycles"], "1")
        finally:
            loom.folder_size = orig_folder_size

    def test_report_corrupt_thread_isolation_and_mutually_exclusive_flags(self):
        t_good = self.make_thread("t_good")
        t_bad = self.make_thread("t_bad")
        (t_bad / "loom.toml").write_text("not valid [toml\n", encoding="utf-8")

        code, stdout, _err = self.run_loom("report", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        by_name = {r["thread"]: r for r in data["threads"]}
        self.assertEqual(by_name["t_good"]["status"], "idle")
        self.assertEqual(by_name["t_bad"]["status"], "error")
        self.assertTrue(by_name["t_bad"]["error"])
        self.assertEqual(data["summary"]["threads_error"], 1)

        code_csv, csv_out, _err = self.run_loom("report", str(self.root), "--csv")
        self.assertEqual(code_csv, 1)
        rows = list(csv.DictReader(io.StringIO(csv_out)))
        self.assertEqual(len(rows), 2)
        statuses = {r["thread"]: r["status"] for r in rows}
        self.assertEqual(statuses, {"t_bad": "error", "t_good": "idle"})

        # --json and --csv are mutually exclusive (argparse exits 2)
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stderr(io.StringIO()):
                loom.main(["report", str(self.root), "--json", "--csv"])
        self.assertEqual(cm.exception.code, 2)

    def test_report_handles_malformed_null_diff_fields_without_crashing(self):
        """Regression for [P1-2]: null/bool/non-numeric diff values do not crash loom report."""
        t = self.make_thread("t_weird")
        loom.append_jsonl(t / ".loom" / "cycles.jsonl", {
            "n": 1,
            "ts": "2026-12-12T01:00:00Z",
            "kind": "stepback",
            "note": "Weird diff types in historical ledger.",
            "disk": None,
            "next": "abc123",
            "diff": {
                "code_changed": True,
                "loc_delta": None,
                "bytes_delta": "not-an-int",
                "lines_added": None,
                "lines_deleted": False,
            },
        })
        data = json.loads(self.ok("report", str(self.root), "--json"))
        row = data["threads"][0]
        self.assertEqual(row["status"], "idle")
        self.assertEqual(row["stepback_code_edits"], 0)
        self.assertEqual(row["net_loc_delta"], 0)
        self.assertEqual(row["net_bytes_delta"], 0)
        self.assertEqual(row["lines_added"], 0)
        self.assertEqual(row["lines_deleted"], 0)
        self.ok("report", str(self.root), "--csv")


# ---------------------------------------------------------------------------
# 4. loom doctor [FOLDER] [--json]
# ---------------------------------------------------------------------------

class TestDoctor(V05OpsBase):
    def test_doctor_outside_thread_and_cpu_only_exits_zero(self):
        code, stdout, stderr = self.run_loom("doctor", "--json")
        self.assertEqual(code, 0, stderr)
        data = json.loads(stdout)
        self.assertTrue(data["ok"])
        self.assertIsNone(data["thread"])
        names = [c["name"] for c in data["checks"]]
        self.assertIn("python", names)
        self.assertIn("gpus", names)
        self.assertIn("clis", names)
        self.assertIn("apis", names)
        self.assertNotIn("thread_seal", names)

    def test_doctor_inside_thread_and_zero_secret_leaks(self):
        t = self.make_thread("t1")
        os.environ["OPENAI_API_KEY"] = "sk-super-secret-openai-99999"
        os.environ["DEEPSEEK_API_KEY"] = "ds-secret-deepseek-88888"
        agents_file = Path(os.environ["LOOM_AGENTS_FILE"])
        agents_file.write_text(
            '[custom]\napi_base = "https://example.invalid/v1"\n'
            'model = "m1"\napi_key = "sk-alias-secret-77777"\n',
            encoding="utf-8",
        )

        # Ensure external CLI binaries are NEVER executed, only probed via shutil.which
        with mock.patch("subprocess.run", side_effect=AssertionError("doctor must not spawn subprocesses")):
            jout = self.ok("doctor", str(t), "--json")
            tout = self.ok("doctor", str(t))

        for secret_frag in (
            "sk-super-secret-openai-99999", "sk-super",
            "ds-secret-deepseek-88888", "ds-secret",
            "sk-alias-secret-77777", "sk-alias",
        ):
            self.assertNotIn(secret_frag, jout)
            self.assertNotIn(secret_frag, tout)

        data = json.loads(jout)
        self.assertTrue(data["ok"])
        self.assertEqual(Path(data["thread"]).resolve(), t.resolve())
        by_name = {c["name"]: c for c in data["checks"]}
        self.assertEqual(by_name["apis"]["status"], "ok")
        self.assertTrue(by_name["apis"]["env"]["OPENAI_API_KEY"])
        self.assertTrue(by_name["apis"]["env"]["DEEPSEEK_API_KEY"])
        self.assertFalse(by_name["apis"]["env"]["ANTHROPIC_API_KEY"])
        self.assertEqual(by_name["user_aliases"]["status"], "ok")
        self.assertEqual(by_name["thread_seal"]["status"], "ok")
        self.assertEqual(by_name["thread_budget"]["status"], "ok")
        self.assertEqual(by_name["thread_lock"]["status"], "ok")

    def test_doctor_failures_corrupt_agents_tampered_seal_disk_and_pool(self):
        t = self.make_thread("t1")

        # 1. Corrupt agents.toml fails and leaks zero secrets
        agents_file = Path(os.environ["LOOM_AGENTS_FILE"])
        agents_file.write_text('api_key = "sk-broken-secret\n', encoding="utf-8")
        code, jout, _err = self.run_loom("doctor", str(t), "--json")
        self.assertEqual(code, 1)
        self.assertNotIn("sk-broken-secret", jout)
        data = json.loads(jout)
        self.assertFalse(data["ok"])
        by_name = {c["name"]: c for c in data["checks"]}
        self.assertEqual(by_name["user_aliases"]["status"], "fail")
        agents_file.unlink()

        # 2. Tampered CHARTER.md fails thread_seal
        (t / "CHARTER.md").write_text("tampered\n", encoding="utf-8")
        code, jout, _err = self.run_loom("doctor", str(t), "--json")
        self.assertEqual(code, 1)
        by_name = {c["name"]: c for c in json.loads(jout)["checks"]}
        self.assertEqual(by_name["thread_seal"]["status"], "fail")

        # 3. Disk >= stop_at fails thread_budget
        loom.disk = lambda _p: (101, 0)
        code, jout, _err = self.run_loom("doctor", str(t), "--json")
        self.assertEqual(code, 1)
        by_name = {c["name"]: c for c in json.loads(jout)["checks"]}
        self.assertEqual(by_name["thread_budget"]["status"], "fail")
        loom.disk = lambda _p: (40, 500 * 2 ** 30)

        # 4. Unwritable pool_dir (file in place of directory) fails gpus
        bad_pool = self.env_dir / "not_a_dir"
        bad_pool.write_text("x", encoding="utf-8")
        os.environ["LOOM_GPU_POOL_DIR"] = str(bad_pool)
        code, jout, _err = self.run_loom("doctor", "--json")
        self.assertEqual(code, 1)
        by_name = {c["name"]: c for c in json.loads(jout)["checks"]}
        self.assertEqual(by_name["gpus"]["status"], "fail")


# ---------------------------------------------------------------------------
# 5. Offline 4-thread x 2-GPU Portfolio Walkthrough (examples/portfolio/run.sh)
# ---------------------------------------------------------------------------

class TestPortfolioWalkthrough(unittest.TestCase):
    def test_portfolio_run_sh_end_to_end(self):
        self.assertTrue(PORTFOLIO_RUN_SH.is_file())
        self.assertTrue(os.access(PORTFOLIO_RUN_SH, os.X_OK))
        before_entries = set(os.listdir(PORTFOLIO_RUN_SH.parent))
        # Also verify [P1-1]: corrupt user ~/.loom/agents.toml does not break run.sh
        with tempfile.TemporaryDirectory() as fake_home:
            bad_agents = Path(fake_home) / ".loom" / "agents.toml"
            bad_agents.parent.mkdir(parents=True, exist_ok=True)
            bad_agents.write_text("invalid = [toml\n", encoding="utf-8")
            env = {**os.environ, "HOME": fake_home}
            res = subprocess.run(
                [str(PORTFOLIO_RUN_SH)],
                cwd=str(REPO_ROOT),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=90,
                env=env,
            )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertIn("Verified: 4/4 threads finished", res.stdout)
        self.assertIn("0 overlapping GPU intervals", res.stdout)
        self.assertIn("0 leftover locks", res.stdout)
        after_entries = set(os.listdir(PORTFOLIO_RUN_SH.parent))
        self.assertEqual(before_entries, after_entries)


if __name__ == "__main__":
    unittest.main()
