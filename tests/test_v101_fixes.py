"""Regression tests for Loom v1.0.1 Track A bugfixes (P0/P1/P2).

Standard library only (Python 3.11+):
    python3 -W default -m unittest tests/test_v101_fixes.py -v

Covers:
  1. Version bump to 1.0.1 in loom.py and .claude-plugin/plugin.json
  2. P0: `cmd_stop --force` refuses unsafe/invalid PIDs (0, -1, 1, True, False, self)
  3. P1 #1: Corrupt-thread portfolio isolation (non-dict cycles.jsonl, non-UTF-8
     STATE.md / loom.toml, non-dict seal.json) across report/watch/threads/up/history/answer
  4. P1 #5: `gpus()` non-zero exit + `[N/A]`/`[Not Supported]`/`NaN` parsing & pool NaN guard
  5. P2 #2: `pool:²` Unicode superscript rejected cleanly as PoolError
  6. P2 #3: `format_diff()` defensive coercion on None/bool/non-int/NaN values
  7. P2 #4: `auto_commit_cycle()` `:(literal)` git pathspecs for bracketed paths (`t[1]` vs `t1`)
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"
LOOM_SCRIPT = SCRIPTS / "loom.py"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v101_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")
pool_mod = loom._pool


class V101Base(unittest.TestCase):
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


class TestVersionV101(V101Base):
    def test_version_is_1_0_1_in_cli_and_plugin_manifest(self):
        semver = tuple(int(p) for p in loom.__version__.split("."))
        self.assertGreaterEqual(semver, (1, 0, 1))
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), f"loom {loom.__version__}")
        plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        plugin_semver = tuple(int(p) for p in plugin["version"].split("."))
        self.assertGreaterEqual(plugin_semver, (1, 0, 1))


class TestStopForcePidSafety(V101Base):
    def test_stop_force_never_signals_unsafe_invalid_or_bool_pids(self):
        t = self.make_thread(self.root / "t_pid")
        for bad_pid in (0, -1, -42, 1, True, False, "123", None, os.getpid()):
            with mock.patch.object(loom, "running_info", return_value={"pid": bad_pid, "agent": "x"}), \
                    mock.patch.object(loom.os, "kill") as kill_spy:
                code, out = self.run_loom("stop", "--force", str(t))
            self.assertEqual(code, 0, f"bad_pid={bad_pid!r}: {out}")
            kill_spy.assert_not_called()
            self.assertTrue((t / ".loom" / "STOP").is_file())

        # Valid runner PID > 1 (and != self) IS signaled with SIGTERM.
        valid_pid = os.getpid() + 50000
        with mock.patch.object(loom, "running_info", return_value={"pid": valid_pid, "agent": "x"}), \
                mock.patch.object(loom.os, "kill") as kill_spy:
            code, out = self.run_loom("stop", "--force", str(t))
        self.assertEqual(code, 0, out)
        kill_spy.assert_called_once_with(valid_pid, signal.SIGTERM)


class TestCorruptThreadPortfolioIsolation(V101Base):
    def test_corrupt_siblings_never_crash_portfolio_commands_or_answer(self):
        pf = self.root / "portfolio"
        pf.mkdir()
        good = self.make_thread(pf / "t_good")
        bad_cycles = self.make_thread(pf / "t_bad_cycles")
        bad_state = self.make_thread(pf / "t_bad_state")
        bad_toml = self.make_thread(pf / "t_bad_toml")
        bad_seal = self.make_thread(pf / "t_bad_seal")

        (bad_cycles / ".loom" / "cycles.jsonl").write_text("[]\n", encoding="utf-8")
        (bad_state / "STATE.md").write_bytes(b"\xff\xfe\x00corrupt")
        (bad_toml / "loom.toml").write_bytes(b"\xff\xfe[budget]\n")
        (bad_seal / ".loom" / "seal.json").write_text("[]\n", encoding="utf-8")

        # 1. `loom report --json` isolates all 4 corrupt threads (exit 1 due to errors) and keeps `t_good` intact.
        rc_rep, out_rep = self.run_loom("report", str(pf), "--json")
        self.assertEqual(rc_rep, 1, out_rep)
        rep = json.loads(out_rep)
        by_name = {r["thread"]: r for r in rep["threads"]}
        self.assertEqual(by_name["t_good"]["status"], "idle")
        for bad_name in ("t_bad_cycles", "t_bad_state", "t_bad_toml", "t_bad_seal"):
            self.assertEqual(by_name[bad_name]["status"], "error", f"{bad_name}: {by_name[bad_name]}")
            self.assertTrue(by_name[bad_name]["error"])

        # 2. `loom watch --once --json` isolates all 4 corrupt threads cleanly.
        rc_w, out_w = self.run_loom("watch", str(pf), "--once", "--json")
        self.assertEqual(rc_w, 0, out_w)
        w = json.loads(out_w)
        w_by_name = {r["name"]: r for r in w["threads"]}
        self.assertNotEqual(w_by_name["t_good"]["state"], "ERROR")
        for bad_name in ("t_bad_cycles", "t_bad_state", "t_bad_toml", "t_bad_seal"):
            self.assertEqual(w_by_name[bad_name]["state"], "ERROR")

        # 3. `loom threads` isolates corrupt threads cleanly (exits 1 without traceback).
        rc_t, out_t = self.run_loom("threads", str(pf))
        self.assertEqual(rc_t, 1, out_t)
        self.assertIn("t_good:", out_t)
        self.assertNotIn("Traceback", out_t)

        # 4. `loom up --dry-run` isolates corrupt threads cleanly (never crashes with UnicodeDecodeError).
        rc_u, out_u = self.run_loom("up", str(pf), "--dry-run", "--", sys.executable, "-c", "pass")
        self.assertIn("t_good", out_u)
        self.assertNotIn("Traceback", out_u)

        # 5. `loom history` on non-dict cycles.jsonl & `loom answer` on non-UTF-8 STATE.md exit 2 cleanly.
        rc_h, out_h = self.run_loom("history", "--home", str(bad_cycles))
        self.assertEqual(rc_h, 2, out_h)
        self.assertIn("expected JSON object", out_h)

        rc_a, out_a = self.run_loom("answer", "--home", str(bad_state), "Proceed with step 2.")
        self.assertEqual(rc_a, 2, out_a)
        self.assertIn("STATE.md could not be read", out_a)
        self.assertNotIn("Traceback", out_a)


class TestGpuParsingAndPoolHardening(V101Base):
    def test_gpus_handles_na_not_supported_nan_and_nonzero_exit(self):
        real_gpus = self._probes[1]

        # [N/A], [Not Supported], and NaN preserve valid GPUs with finite 0/0.0 fallbacks.
        sample_out = (
            "0, [N/A], 1024, 24576\n"
            "1, [Not Supported], [N/A], 24576\n"
            "2, 10, NaN, 24576\n"
            "3, inf, -5, 24576\n"
            "not-a-csv-line\n"
        )
        ok_proc = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout=sample_out, stderr="")
        with mock.patch.object(loom.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(loom.subprocess, "run", return_value=ok_proc):
            found = real_gpus()
        self.assertEqual([g["index"] for g in found], ["0", "1", "2", "3"])
        self.assertEqual(found[0]["busy"], 0)
        self.assertEqual(found[0]["used"], 1024.0 * 2 ** 20)
        self.assertEqual(found[1]["used"], 0.0)
        self.assertEqual(found[2]["busy"], 10)
        self.assertTrue(math.isfinite(found[2]["used"]) and found[2]["used"] == 0.0)
        self.assertEqual(found[3]["busy"], 0)
        self.assertEqual(found[3]["used"], 0.0)

        # Non-zero nvidia-smi returncode MUST return [].
        bad_proc = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=9, stdout="0, 0, 0, 24576\n", stderr="NVML err")
        with mock.patch.object(loom.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(loom.subprocess, "run", return_value=bad_proc):
            self.assertEqual(real_gpus(), [])

    def test_pool_nan_guard_and_unicode_superscript_rejection(self):
        pool = pool_mod.GpuPool(["0", "1", "2"], self.env_dir / "nan_pool")
        gpus_info = [
            {"index": "0", "busy": float("nan"), "used": float("nan"), "total": 24e9},
            {"index": "1", "busy": 95, "used": 1e9, "total": 24e9},
            {"index": "2", "busy": 5, "used": float("inf"), "total": 24e9},
        ]
        ordered = pool._ordered_candidates(gpus_info)
        self.assertNotIn("1", ordered)
        self.assertEqual(set(ordered), {"0", "2"})

        # Unicode superscripts (`²`, `³`) MUST raise PoolError, never raw ValueError.
        with self.assertRaises(pool_mod.PoolError):
            pool_mod.parse_gpu_spec("pool:²")
        with self.assertRaises(pool_mod.PoolError):
            pool_mod.pool_request_count("pool:²")


class TestFormatDiffAndLiteralAutoCommit(V101Base):
    def test_format_diff_defensive_coercion_on_malformed_fields(self):
        self.assertEqual(
            loom.format_diff({"added": None, "removed": False, "modified": "bad", "loc_delta": float("nan")}),
            "",
        )
        self.assertEqual(
            loom.format_diff({"added": 2, "removed": None, "modified": True, "loc_delta": -15}),
            "+2/-0/~0 files, -15 LOC",
        )
        self.assertEqual(
            loom.format_diff({"added": 1, "removed": 0, "modified": 0, "loc_delta": float("inf")}),
            "+1/-0/~0 files, +0 LOC",
        )

    def test_auto_commit_uses_literal_pathspecs_for_bracketed_thread_names(self):
        repo = self.root / "monorepo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "Loom Test"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "test@loom.local"], cwd=repo, check=True)
        subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=repo, check=True)
        (repo / ".gitignore").write_text(".loom/\nscratch/\n", encoding="utf-8")

        cfg_auto = self.limits + "[cycle]\nauto_commit = true\n"
        t_brack = self.make_thread(repo / "t[1]", config_text=cfg_auto)
        t_plain = self.make_thread(repo / "t1", config_text=cfg_auto)
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "--no-verify", "-m", "initial monorepo"], cwd=repo, check=True)

        # Modify files in BOTH `t[1]` and `t1` simultaneously.
        (t_brack / "a.py").write_text("X = 1\n", encoding="utf-8")
        (t_plain / "a.py").write_text("Y = 2\n", encoding="utf-8")

        thread = loom.Thread(str(t_brack))
        sha, err = loom.auto_commit_cycle(thread, thread.config(), 1, "principle", "Literal pathspec commit.")
        self.assertIsNone(err, f"auto_commit failed: {err}")
        self.assertTrue(sha)

        # Commit MUST contain ONLY `t[1]/a.py`; `t1/a.py` MUST remain untouched in working tree!
        committed = subprocess.run(
            ["git", "show", "--name-only", "--pretty=format:", sha],
            cwd=repo, capture_output=True, text=True, check=True,
        ).stdout.splitlines()
        committed_files = [c for c in committed if c.strip()]
        self.assertEqual(committed_files, ["t[1]/a.py"])
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo, capture_output=True, text=True, check=True,
        ).stdout
        self.assertIn("?? t1/a.py", status)


if __name__ == "__main__":
    unittest.main()
