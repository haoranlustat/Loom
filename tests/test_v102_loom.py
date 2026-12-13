"""Regression tests for Loom v1.0.2 Track B loom.py fixes (P1/P2).

Standard library only (Python 3.11+):
    python3 -W default -m unittest tests/test_v102_loom.py -v

Covers:
  1. Version bump to 1.0.2 in loom.py and .claude-plugin/plugin.json
  2. P1 #3a: Named pipe (FIFO) never hangs `_file_fingerprint`, `take_snapshot`, or `loom done`
  3. P1 #4: `chmod 000` subdirectory inside thread or portfolio never crashes
     `check`, `done`, `report`, `watch`, `folder_size`, or `discover_threads`
  4. P1 #5b: Non-UTF-8 bytes in `.loom/last_run.json` safely return `None`
  5. P1 #6: UTF-8 BOM (`\\ufeff`) in `loom.toml`, `CHARTER.md`, `STATE.md`, and `sections()`
  6. P2 #1: Symlink directory loops (`loop_self -> .`, `sub/loop_parent -> ..`) never
     falsely register as child threads in `Thread._walk_tree()`
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"
LOOM_SCRIPT = SCRIPTS / "loom.py"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v102_loom_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")

STATE_TPL = (
    "# State\n\n## Big picture\n{big}\n\n## Next\n{next}\n\n"
    "## Waiting on the researcher\n{asks}\n"
)


class V102LoomBase(unittest.TestCase):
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
            "LOOM_CYCLE_STARTED", "LOOM_CYCLE_GPU", "LOOM_CYCLE_AGENT", "LOOM_IN_VERIFY",
            "LOOM_CYCLE_MODE", "LOOM_CYCLE_TOKENS_IN", "LOOM_CYCLE_TOKENS_OUT",
        ):
            os.environ.pop(key, None)
        os.environ["LOOM_COOLDOWN_FILE"] = str(self.env_dir / "cooldown.json")
        os.environ["LOOM_GPU_POOL_DIR"] = str(self.env_dir / "gpus")
        os.environ["LOOM_AGENTS_FILE"] = str(self.env_dir / "empty_agents.toml")
        self._probes = (loom.disk, loom.gpus)
        loom.disk = lambda path: (40, 500 * 2 ** 30)
        loom.gpus = lambda: []

    def tearDown(self):
        loom.disk, loom.gpus = self._probes
        os.chdir(self._cwd)
        os.environ.clear()
        os.environ.update(self._env_backup)
        self._env_tmp.cleanup()
        self._tmp.cleanup()

    def run_loom(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = loom.main(list(argv))
        return code, out.getvalue()

    def ok(self, *argv):
        code, output = self.run_loom(*argv)
        self.assertEqual(code, 0, output)
        return output

    def make_thread(
        self, folder: Path, *, config_text: str | None = None, seal: bool = True,
    ) -> Path:
        self.ok("init", str(folder))
        charter = re.sub(r"<[^>]+>", f"Research objective for {folder.name}.", loom.CHARTER_TEMPLATE)
        (folder / "CHARTER.md").write_text(charter, encoding="utf-8")
        (folder / "loom.toml").write_text(
            self.limits if config_text is None else config_text, encoding="utf-8",
        )
        if seal:
            self.ok("seal", "--home", str(folder))
        return folder


class TestVersionV102(V102LoomBase):
    def test_version_is_1_0_2_in_cli_and_plugin_manifest(self):
        self.assertEqual(loom.__version__, "1.0.2")
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), "loom 1.0.2")
        plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(plugin["version"], "1.0.2")


class TestFifoSnapshotSafety(V102LoomBase):
    def test_fifo_in_thread_never_hangs_snapshot_or_done(self):
        if not hasattr(os, "mkfifo"):
            self.skipTest("os.mkfifo unavailable")
        t = self.make_thread(self.root / "t_fifo")
        fifo_path = t / "ipc.fifo"
        os.mkfifo(fifo_path)
        (t / "STATE.md").write_text(
            STATE_TPL.format(big="Testing FIFO safety.", next="Step 2.", asks="Nothing."),
            encoding="utf-8",
        )
        t0 = time.monotonic()
        snap = loom.take_snapshot(loom.Thread(str(t)), cache_text=True)
        self.assertIn("ipc.fifo", snap["files"])
        self.assertIsNone(snap["files"]["ipc.fifo"]["lines"])
        self.ok("done", "--home", str(t), "principle", "Closed cycle cleanly with FIFO present.")
        self.assertLess(time.monotonic() - t0, 5.0)


class TestChmod000DirectorySafety(V102LoomBase):
    def test_unreadable_subdir_never_crashes_check_done_report_or_watch(self):
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root bypasses chmod 000")
        pf = self.root / "pf_perm"
        pf.mkdir()
        t = self.make_thread(
            pf / "t_perm",
            config_text=self.limits + "thread_gb = 1\n",
        )
        locked_inside = t / "locked_inside"
        locked_inside.mkdir()
        (locked_inside / "secret.py").write_text("x = 1\n", encoding="utf-8")

        locked_sibling = pf / "locked_sibling"
        locked_sibling.mkdir()
        (locked_sibling / "CHARTER.md").write_text("# Charter\n", encoding="utf-8")

        os.chmod(locked_inside, 0o000)
        os.chmod(locked_sibling, 0o000)
        try:
            self.ok("check", "--home", str(t))
            (t / "STATE.md").write_text(
                STATE_TPL.format(big="Locked dir test.", next="Step 2.", asks="Nothing."),
                encoding="utf-8",
            )
            self.ok("done", "--home", str(t), "principle", "Completed cycle despite unreadable subdir.")

            rc_rep, out_rep = self.run_loom("report", str(pf), "--json")
            self.assertEqual(rc_rep, 0, out_rep)
            rep = json.loads(out_rep)
            self.assertEqual([r["thread"] for r in rep["threads"]], ["t_perm"])

            rc_w, out_w = self.run_loom("watch", str(pf), "--once", "--json")
            self.assertEqual(rc_w, 0, out_w)
            w = json.loads(out_w)
            self.assertEqual([r["name"] for r in w["threads"]], ["t_perm"])
        finally:
            os.chmod(locked_inside, 0o755)
            os.chmod(locked_sibling, 0o755)


class TestLastRunCorruptUtf8(V102LoomBase):
    def test_corrupt_utf8_last_run_json_returns_none_and_never_crashes_report(self):
        t = self.make_thread(self.root / "t_lr_utf8")
        (t / ".loom" / "last_run.json").write_bytes(b"\xff\xfe\x00invalid")
        self.assertIsNone(loom.load_last_run(loom.Thread(str(t))))
        rc_rep, out_rep = self.run_loom("report", str(t), "--json")
        self.assertEqual(rc_rep, 0, out_rep)
        rep = json.loads(out_rep)
        self.assertEqual(rep["threads"][0]["status"], "idle")
        rc_w, out_w = self.run_loom("watch", str(t), "--once", "--json")
        self.assertEqual(rc_w, 0, out_w)


class TestUtf8BomSupport(V102LoomBase):
    def test_utf8_bom_in_toml_charter_state_and_sections(self):
        t = self.make_thread(self.root / "t_bom", seal=False)
        charter = re.sub(r"<[^>]+>", "BOM charter test.", loom.CHARTER_TEMPLATE)
        (t / "CHARTER.md").write_bytes(("\ufeff" + charter).encode("utf-8"))
        (t / "loom.toml").write_bytes(("\ufeff" + self.limits).encode("utf-8"))
        # Line 1 starts directly with BOM + "## Big picture".
        bom_state = "\ufeff## Big picture\nBOM state works.\n\n## Next\nRun step 1.\n\n## Waiting on the researcher\nNothing.\n"
        (t / "STATE.md").write_bytes(bom_state.encode("utf-8"))

        # Direct sections() call with leading BOM parses line-1 heading cleanly.
        sec = loom.sections(bom_state)
        self.assertEqual(sec.get("big picture"), "BOM state works.")
        self.assertEqual(sec.get("next"), "Run step 1.")

        self.ok("seal", "--home", str(t))
        self.ok("check", "--home", str(t))
        self.ok("done", "--home", str(t), "principle", "Verified UTF-8 BOM handling in config and state.")


class TestSymlinkDirLoopWalkTree(V102LoomBase):
    def test_symlink_dir_loops_never_register_as_child_threads(self):
        t = self.make_thread(self.root / "t_symloop")
        (t / "loop_self").symlink_to(".")
        (t / "sub").mkdir()
        (t / "sub" / "loop_parent").symlink_to("..")
        (t / "real_child").mkdir()
        (t / "real_child" / "CHARTER.md").write_text("# Child\n", encoding="utf-8")

        thread = loom.Thread(str(t))
        files, children = thread._walk_tree()
        self.assertEqual(children, ["real_child"])
        self.assertNotIn("loop_self", children)
        self.assertNotIn("sub/loop_parent", children)
        self.assertEqual(files, [])

        # `folder_size`, `check`, and `done` complete cleanly with symlink loops present.
        self.assertGreaterEqual(loom.folder_size(t), 0)
        self.ok("check", "--home", str(t))
        (t / "STATE.md").write_text(
            STATE_TPL.format(big="Symlink loop safe.", next="Step 2.", asks="Nothing."),
            encoding="utf-8",
        )
        self.ok("done", "--home", str(t), "principle", "Verified symlink loop pruning in walk tree.")


if __name__ == "__main__":
    unittest.main()
