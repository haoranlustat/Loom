"""Unit and integration tests for Loom v0.5 Core Long-Horizon Hardening.

Standard library only (Python 3.11+): python3 -W default -m unittest tests/test_v05_core.py -v
Covers:
  1. Version bump (0.5.0), _self_module live proxy, and [resources] log_max_mb validation
  2. Constant-space .loom/run.log rotation (pre-launch & in-process dup2 across --bg cycles)
     and bounded 8 KiB early-exit tail reading with invalid UTF-8 safety
  3. .loom/ boundedness: 500-char note cap, zero snapshot_cache leaks on refused `done`
     (with exact live-file diff accuracy), thread-ID atomic write temp names,
     and 16-entry LRU-capped flocked .loom/hook_session.json
  4. Static --gpu vs pooled --gpu pool/auto LOCK_EX lease unification, multi-GPU rollback,
     SIGKILL reclamation, and status/watch reporting
  5. Minimal STATE.md structural guardrail (non-blank ## Big picture), unchanged next_step()
     hash formula, A -> B -> A Next oscillation stepback trigger, and rollback counter resets
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "loom" / "scripts"
LOOM_SCRIPT = SCRIPTS / "loom.py"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v05_core_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")
pool_mod = loom._pool
agents_mod = loom._agents
hooks_mod = loom._hooks

STATE_TPL = (
    "# State\n\n## Big picture\n{big}\n\n## Next\n{next}\n\n"
    "## Waiting on the researcher\n{asks}\n"
)


class V05CoreBase(unittest.TestCase):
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
        ):
            os.environ.pop(key, None)
        os.environ["LOOM_COOLDOWN_FILE"] = str(self.env_dir / "cooldown.json")
        os.environ["LOOM_GPU_POOL_DIR"] = str(self.env_dir / "gpus")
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
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = loom.main(list(argv))
        return code, out.getvalue()

    def ok(self, *argv):
        code, output = self.run_loom(*argv)
        self.assertEqual(code, 0, output)
        return output

    def make_thread(
        self, name: str | None = None, *, config_text: str | None = None, seal: bool = True,
    ) -> Path:
        folder = (self.root / name) if name else self.root
        self.ok("init", str(folder))
        charter = re.sub(r"<[^>]+>", f"Research objective for {folder.name}.", loom.CHARTER_TEMPLATE)
        (folder / "CHARTER.md").write_text(charter, encoding="utf-8")
        (folder / "loom.toml").write_text(
            self.limits if config_text is None else config_text, encoding="utf-8",
        )
        if seal:
            self.ok("seal", "--home", str(folder))
        return folder

    def set_state(
        self, folder: Path, *, big: str = "On track.", next_step: str | None = None, asks: str = "Nothing.",
    ) -> None:
        self.steps += 1
        nxt = f"Step {self.steps}." if next_step is None else next_step
        (folder / "STATE.md").write_text(
            STATE_TPL.format(big=big, next=nxt, asks=asks), encoding="utf-8",
        )


class TestVersionAndConfig(V05CoreBase):
    def test_version_is_0_5_0_and_self_module_proxy_tracks_monkeypatches(self):
        semver = tuple(int(p) for p in loom.__version__.split("."))
        self.assertGreaterEqual(semver, (0, 5, 0))
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), f"loom {loom.__version__}")

        # Loading loom.py WITHOUT registering in sys.modules (like test_loom.py) still gives
        # a live proxy whose attributes reflect subsequent monkeypatches.
        spec = importlib.util.spec_from_file_location("_unregistered_loom_probe", LOOM_SCRIPT)
        unreg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(unreg)
        self.assertNotIn("_unregistered_loom_probe", sys.modules)
        proxy = unreg._self_module()
        unreg.disk = lambda _p: (12, 345)
        self.assertEqual(proxy.disk(Path(".")), (12, 345))

    def test_log_max_mb_default_and_validation(self):
        t = self.make_thread("t_cfg")
        self.assertEqual(loom.Thread(str(t)).config()["resources"]["log_max_mb"], 5)
        self.assertEqual(loom._log_max_bytes(loom.Thread(str(t)).config()), 5 * 1024 * 1024)

        for good, expected_pos in (("0", False), ("0.001", True), ("10", True)):
            (t / "loom.toml").write_text(self.limits + f"log_max_mb = {good}\n", encoding="utf-8")
            cfg = loom.Thread(str(t)).config()
            mb = loom._log_max_bytes(cfg)
            self.assertEqual(mb > 0, expected_pos)

        for bad in ("-1", "false", "true", '"5"', "inf", "nan"):
            (t / "loom.toml").write_text(self.limits + f"log_max_mb = {bad}\n", encoding="utf-8")
            with self.assertRaises(loom.LoomError, msg=f"expected error for log_max_mb={bad}"):
                loom.Thread(str(t)).config()


class TestRunLogRotation(V05CoreBase):
    def test_in_process_dup2_rotation_across_bg_cycles(self):
        t = self.make_thread(
            "t_rot",
            config_text=self.limits + "log_max_mb = 0.001\n",  # ~1048 bytes
        )
        worker = self.env_dir / "noisy_worker.py"
        worker.write_text(
            textwrap.dedent("""\
                import pathlib, subprocess, sys
                loom_py = sys.argv[1]
                log = pathlib.Path(".loom/cycles.jsonl")
                n = len(log.read_text().splitlines()) + 1 if log.exists() else 1
                print(f"CYCLE_{n}_STDOUT_START " + ("X" * 1400), flush=True)
                print(f"CYCLE_{n}_STDERR_MARK", file=sys.stderr, flush=True)
                pathlib.Path("STATE.md").write_text(
                    f"# State\\n\\n## Big picture\\nFinished step {n}.\\n\\n"
                    f"## Next\\nStep {n + 1}.\\n\\n## Waiting on the researcher\\nNothing.\\n",
                    encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, loom_py, "done", "principle", f"Completed noisy cycle {n} cleanly."],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )

        self.ok(
            "run", "--home", str(t), "--bg", "--pause", "0", "--max-cycles", "3",
            "--", sys.executable, str(worker), str(LOOM_SCRIPT),
        )
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if len(loom.Thread(str(t)).cycles()) == 3 and loom.running_info(loom.Thread(str(t))) is None:
                break
            time.sleep(0.05)

        self.assertEqual(len(loom.Thread(str(t)).cycles()), 3)
        self.assertIsNone(loom.running_info(loom.Thread(str(t))))

        run_log = t / ".loom" / "run.log"
        backup_log = t / ".loom" / "run.log.1"
        self.assertTrue(run_log.is_file())
        self.assertTrue(backup_log.is_file())
        # Hard 1-backup cap: never creates run.log.2.
        self.assertFalse((t / ".loom" / "run.log.2").exists())

        cur_bytes = run_log.read_bytes()
        bak_bytes = backup_log.read_bytes()
        # No sparse null-byte holes from unsafe truncate(0).
        self.assertNotIn(b"\x00", cur_bytes)
        self.assertNotIn(b"\x00", bak_bytes)

        cur_text = cur_bytes.decode("utf-8")
        bak_text = bak_bytes.decode("utf-8")
        self.assertIn("[loom] rotated .loom/run.log (previous log saved to .loom/run.log.1)", cur_text)
        # Cycle 3 stdout AND stderr landed in the fresh rotated run.log via dup2.
        self.assertIn("CYCLE_3_STDOUT_START", cur_text)
        self.assertIn("CYCLE_3_STDERR_MARK", cur_text)
        self.assertNotIn("CYCLE_1_STDOUT_START", cur_text)
        # Backup holds cycle 2 (cycle 1 was overwritten on the second rotation).
        self.assertIn("CYCLE_2_STDOUT_START", bak_text)
        self.assertIn("CYCLE_2_STDERR_MARK", bak_text)

    def test_spawn_background_pre_rotates_and_zero_disables_rotation(self):
        # 1. Pre-launch rotation when existing run.log exceeds cap.
        t = self.make_thread("t_pre", config_text=self.limits + "log_max_mb = 0.001\n")
        (t / ".loom" / "run.log").write_text("OLD_LOG_ENTRY " + ("Z" * 1600) + "\n", encoding="utf-8")
        worker = self.env_dir / "quick_worker.py"
        worker.write_text(
            textwrap.dedent("""\
                import pathlib, subprocess, sys
                pathlib.Path("STATE.md").write_text(
                    "# State\\n\\n## Big picture\\nDone.\\n\\n## Next\\nStep 2.\\n\\n"
                    "## Waiting on the researcher\\nNothing.\\n", encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, sys.argv[1], "done", "principle", "Quick cycle finished cleanly."],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )
        self.ok(
            "run", "--home", str(t), "--bg", "--pause", "0", "--max-cycles", "1",
            "--", sys.executable, str(worker), str(LOOM_SCRIPT),
        )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if len(loom.Thread(str(t)).cycles()) == 1 and loom.running_info(loom.Thread(str(t))) is None:
                break
            time.sleep(0.05)
        self.assertIsNone(loom.running_info(loom.Thread(str(t))))
        self.assertTrue((t / ".loom" / "run.log.1").is_file())
        self.assertIn("OLD_LOG_ENTRY", (t / ".loom" / "run.log.1").read_text(encoding="utf-8"))
        self.assertNotIn("OLD_LOG_ENTRY", (t / ".loom" / "run.log").read_text(encoding="utf-8"))

        # 2. log_max_mb = 0 disables rotation completely.
        t_dis = self.make_thread("t_dis", config_text=self.limits + "log_max_mb = 0\n")
        (t_dis / ".loom" / "run.log").write_text("KEEP_ME " + ("A" * 4000) + "\n", encoding="utf-8")
        self.ok(
            "run", "--home", str(t_dis), "--bg", "--pause", "0", "--max-cycles", "1",
            "--", sys.executable, str(worker), str(LOOM_SCRIPT),
        )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if len(loom.Thread(str(t_dis)).cycles()) == 1 and loom.running_info(loom.Thread(str(t_dis))) is None:
                break
            time.sleep(0.05)
        self.assertIsNone(loom.running_info(loom.Thread(str(t_dis))))
        self.assertFalse((t_dis / ".loom" / "run.log.1").exists())
        self.assertIn("KEEP_ME", (t_dis / ".loom" / "run.log").read_text(encoding="utf-8"))

    def test_in_process_rotation_ignores_stringio_and_unrelated_stdout(self):
        t = self.make_thread("t_guard")
        thread = loom.Thread(str(t))
        run_log = thread.store / "run.log"
        run_log.write_text("X" * 4096 + "\n", encoding="utf-8")

        # Guard 1: sys.stdout is io.StringIO (no fileno).
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(loom._rotate_run_log(thread, 100, in_process=True))
        self.assertFalse((thread.store / "run.log.1").exists())

        # Guard 2: sys.stdout points to an unrelated real file (different inode).
        other = self.env_dir / "other.log"
        with other.open("w", encoding="utf-8") as handle:
            with contextlib.redirect_stdout(handle):
                self.assertFalse(loom._rotate_run_log(thread, 100, in_process=True))
                print("STILL_OTHER", flush=True)
        self.assertFalse((thread.store / "run.log.1").exists())
        self.assertIn("STILL_OTHER", other.read_text(encoding="utf-8"))

    def test_early_exit_tail_read_is_bounded_and_binary_safe(self):
        blob = self.env_dir / "huge_binary.log"
        blob.write_bytes(
            b"HEADER_LINE\n" + (b"\xff\xfe\x00binary_noise\n" * 4000) + b"TAIL_LINE_1\nTAIL_LINE_2\n"
        )
        lines = loom._read_log_tail(blob, max_bytes=8192, max_lines=5)
        self.assertEqual(lines[-2:], ["TAIL_LINE_1", "TAIL_LINE_2"])
        self.assertNotIn("HEADER_LINE", "\n".join(lines))

        # End-to-end _spawn_background early exit on a thread whose run.log has >8 KiB of
        # invalid UTF-8 bytes: must read only the tail cleanly without UnicodeDecodeError.
        t = self.make_thread("t_bin_exit", config_text=self.limits + "log_max_mb = 0\n")
        thread = loom.Thread(str(t))
        (thread.store / "run.log").write_bytes(b"\xff\xfe\x80invalid\n" * 1000)
        bad_args = loom.argparse.Namespace(
            home=str(t),
            max_cycles=0,  # child exits with code 2 before acquiring ThreadLock
            pause=0,
            hours=None,
            timeout=None,
            gpu=None,
            gpu_pool=None,
            gpu_wait=None,
            agent=None,
            stepback_agent=None,
            cleanup_agent=None,
            cmd=["--", "true"],
        )
        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(out_buf):
            rc = loom._spawn_background(thread, bad_args)
        self.assertEqual(rc, 2, out_buf.getvalue())
        self.assertIn("--max-cycles must be >= 1", out_buf.getvalue())


class TestStoreBoundedness(V05CoreBase):
    def test_done_note_capped_at_500_chars(self):
        t = self.make_thread("t_note")
        exact_500 = ("word " * 100).strip()
        # Ensure exact_500 is <= 500 chars and test exact boundary.
        exact_500 = exact_500 + ("a" * (500 - len(exact_500)))
        self.assertEqual(len(exact_500), 500)
        self.set_state(t, next_step="Plan 1.")
        self.ok("done", "--home", str(t), "principle", exact_500)
        self.assertEqual(loom.Thread(str(t)).cycles()[-1]["note"], exact_500)

        long_note = "Measured baseline improvement across seeds: " + ("detail " * 200)
        self.assertGreater(len(long_note), 1000)
        self.set_state(t, next_step="Plan 2.")
        self.ok("done", "--home", str(t), "principle", long_note)
        stored = loom.Thread(str(t)).cycles()[-1]["note"]
        self.assertEqual(len(stored), loom.MAX_NOTE_CHARS)
        self.assertTrue(stored.endswith("…"))

    def test_refused_done_writes_zero_snapshot_cache_blobs_and_preserves_diff_accuracy(self):
        t = self.make_thread("t_cache")
        model = t / "model.py"
        model.write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")
        self.ok("seal", "--home", str(t))

        cache_dir = t / ".loom" / "snapshot_cache"
        initial_blobs = {p.name for p in cache_dir.glob("*.txt")}
        self.assertEqual(len(initial_blobs), 1)

        # Repeatedly edit model.py and trigger refused `loom done` calls: ZERO new blobs!
        for idx in range(5):
            model.write_text(f"a = {idx + 10}\nb = 2\nc = 3\n", encoding="utf-8")
            self.set_state(t, next_step=f"Attempt {idx}.")
            code, _ = self.run_loom("done", "--home", str(t), "principle", "short")
            self.assertEqual(code, 1)
            self.assertEqual({p.name for p in cache_dir.glob("*.txt")}, initial_blobs)

        # Accepted `loom done` diffs accurately against the cached baseline via live file read
        # (1 line replaced + 1 line added -> lines_added=2, lines_deleted=1, loc_delta=+1).
        model.write_text("a = 1\nb = 999\nc = 3\nd = 4\n", encoding="utf-8")
        self.set_state(t, next_step="Evaluate updated model.")
        self.ok("done", "--home", str(t), "principle", "Updated b and added d cleanly.")

        diff = loom.Thread(str(t)).cycles()[-1]["diff"]
        self.assertEqual(diff["lines_added"], 2)
        self.assertEqual(diff["lines_deleted"], 1)
        self.assertEqual(diff["loc_delta"], 1)

        # Cache now holds ONLY the newly accepted blob (old blob pruned).
        final_blobs = {p.name for p in cache_dir.glob("*.txt")}
        self.assertEqual(len(final_blobs), 1)
        self.assertNotEqual(final_blobs, initial_blobs)

    def test_atomic_writes_safe_under_concurrent_threads(self):
        target_txt = self.env_dir / "concurrent.txt"
        target_json = self.env_dir / "concurrent.json"
        errors: list[BaseException] = []

        def worker(tid: int):
            try:
                for i in range(15):
                    loom.atomic_write(target_txt, f"thread={tid} iter={i}\n")
                    hooks_mod._atomic_write_json(target_json, {"thread": tid, "iter": i})
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        self.assertEqual(errors, [])
        self.assertTrue(target_txt.read_text(encoding="utf-8").startswith("thread="))
        parsed = json.loads(target_json.read_text(encoding="utf-8"))
        self.assertIn("thread", parsed)
        leftovers = list(self.env_dir.glob(".*.tmp.*"))
        self.assertEqual(leftovers, [])

    def test_hook_session_lru_cap_16_and_flock_concurrency(self):
        t = self.make_thread("t_hooks_lru")
        thread = loom.Thread(str(t))

        # Insert 20 distinct sessions via SessionStart -> capped at 16 (s04..s19 kept).
        for i in range(20):
            code, _ = hooks_mod.handle_session_start({"cwd": str(t), "session_id": f"s{i:02d}"})
            self.assertEqual(code, 0)

        sessions = hooks_mod._load_hook_sessions(thread.store)
        self.assertEqual(len(sessions), hooks_mod.MAX_HOOK_SESSIONS)
        self.assertEqual(list(sessions.keys()), [f"s{i:02d}" for i in range(4, 20)])
        self.assertTrue((thread.store / "hook_session.lock").is_file())

        # Touch oldest surviving session s04 via PreToolUse (moves s04 to MRU end).
        code, resp = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "session_id": "s04", "tool_name": "Write",
            "tool_input": {"file_path": "train.py"},
        })
        self.assertEqual(code, 0)
        self.assertEqual(resp, "")

        # Adding s20 evicts s05 (now oldest), while recently-touched s04 survives!
        hooks_mod.handle_session_start({"cwd": str(t), "session_id": "s20"})
        sessions_after = hooks_mod._load_hook_sessions(thread.store)
        self.assertEqual(len(sessions_after), hooks_mod.MAX_HOOK_SESSIONS)
        self.assertIn("s04", sessions_after)
        self.assertNotIn("s05", sessions_after)
        self.assertEqual(list(sessions_after.keys())[-2:], ["s04", "s20"])

        # Concurrent multi-threaded baseline updates remain valid JSON & bounded <= 16.
        errors: list[BaseException] = []

        def concurrent_touch(idx: int):
            try:
                for step in range(5):
                    hooks_mod._ensure_session_baseline(
                        loom, thread, f"thr_{idx}_{step}", overwrite=True,
                    )
            except BaseException as exc:
                errors.append(exc)

        workers = [threading.Thread(target=concurrent_touch, args=(i,)) for i in range(6)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()

        self.assertEqual(errors, [])
        final_sessions = hooks_mod._load_hook_sessions(thread.store)
        self.assertEqual(len(final_sessions), hooks_mod.MAX_HOOK_SESSIONS)


class TestStaticGpuLeaseUnification(V05CoreBase):
    def test_acquire_static_dedup_lock_ex_and_multi_gpu_rollback(self):
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])

        # Deduplicates repeated GPU IDs without self-blocking.
        lease = pool_mod.acquire_static(["0", "0"], pool_dir, {"thread": "alpha", "pid": 1001, "cycle": 1})
        self.addCleanup(lease.release)
        self.assertEqual(lease.gpus, ["0"])

        status = pool_mod.pool_status(pool_dir, ["0", "1"])
        self.assertIsNotNone(status["0"])
        self.assertEqual(status["0"]["mode"], "static")
        self.assertEqual(status["0"]["thread"], "alpha")
        self.assertIn("acquired", status["0"])
        self.assertIsNone(status["1"])

        # Conflicting static pin raises PoolError naming the holder.
        with self.assertRaises(pool_mod.PoolError) as ctx:
            pool_mod.acquire_static(["0"], pool_dir, {"thread": "beta", "pid": 2002})
        self.assertIn("GPU 0", str(ctx.exception))
        self.assertIn("alpha", str(ctx.exception))

        # Multi-GPU static acquire rolls back GPU 1 cleanly when GPU 0 is busy!
        with self.assertRaises(pool_mod.PoolError) as ctx2:
            pool_mod.acquire_static(["1", "0"], pool_dir, {"thread": "gamma", "pid": 3003})
        self.assertIn("GPU 0", str(ctx2.exception))
        self.assertIn("alpha", str(ctx2.exception))
        self.assertIsNone(pool_mod.pool_status(pool_dir, ["0", "1"])["1"])

        # Dynamic GpuPool skips statically leased GPU 0 and leases GPU 1 instead.
        pool = pool_mod.GpuPool(["0", "1"], pool_dir)
        pooled = pool.try_acquire(1, {"thread": "pooled_t", "pid": 4004, "cycle": 1})
        self.assertIsNotNone(pooled)
        self.addCleanup(pooled.release)
        self.assertEqual(pooled.gpus, ["1"])

        # Single-GPU pool over GPU 0 sees GPU 0 as busy until static lease releases.
        pool0 = pool_mod.GpuPool(["0"], pool_dir)
        self.assertIsNone(pool0.try_acquire(1, {"thread": "waiter"}))
        lease.release()
        reacquired = pool0.try_acquire(1, {"thread": "waiter"})
        self.assertIsNotNone(reacquired)
        reacquired.release()

    def test_cmd_run_static_gpu_blocks_conflicts_and_coordinates_with_pool(self):
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        t_static = self.make_thread("t_static")
        t_conflict = self.make_thread("t_conflict")
        t_pooled = self.make_thread("t_pooled")

        ready_flag = t_static / "scratch" / "holding.txt"
        release_flag = t_static / "scratch" / "release.txt"
        holder_agent = self.env_dir / "holder_agent.py"
        holder_agent.write_text(
            textwrap.dedent(f"""\
                import pathlib, subprocess, sys, time
                loom_py = sys.argv[1]
                log = pathlib.Path(".loom/cycles.jsonl")
                n = len(log.read_text().splitlines()) + 1 if log.exists() else 1
                pathlib.Path({str(ready_flag)!r}).write_text(str(n), encoding="utf-8")
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not pathlib.Path({str(release_flag)!r}).exists():
                    time.sleep(0.05)
                pathlib.Path("STATE.md").write_text(
                    f"# State\\n\\n## Big picture\\nCycle {{n}}.\\n\\n## Next\\nStep {{n + 1}}.\\n\\n"
                    f"## Waiting on the researcher\\nNothing.\\n", encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, loom_py, "done", "principle", f"Held static GPU for cycle {{n}}."],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )

        self.ok(
            "run", "--home", str(t_static), "--bg", "--pause", "0", "--max-cycles", "2", "--gpu", "0",
            "--", sys.executable, str(holder_agent), str(LOOM_SCRIPT),
        )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready_flag.exists():
            time.sleep(0.05)
        self.assertTrue(ready_flag.exists())

        try:
            # 1. pool_status, `loom status`, and `loom watch --once` show static lease on GPU 0.
            st = pool_mod.pool_status(pool_dir, ["0", "1"])
            self.assertIsNotNone(st["0"])
            self.assertEqual(st["0"]["thread"], "t_static")
            self.assertEqual(st["0"]["mode"], "static")
            self.assertEqual(st["0"]["cycle"], 1)

            status_out = self.ok("status", "--home", str(t_static))
            self.assertIn("0:t_static [static]", status_out)
            watch_out = self.ok("watch", "--once", str(self.root))
            self.assertIn("t_static (c1, static)", watch_out)

            # 2. Another thread pinning static `--gpu 0` (foreground or --bg) fails fast with exit 2.
            code_c, out_c = self.run_loom(
                "run", "--home", str(t_conflict), "--pause", "0", "--max-cycles", "1", "--gpu", "0",
                "--", sys.executable, "-c", "print('should never run')",
            )
            self.assertEqual(code_c, 2, out_c)
            self.assertIn("GPU 0 is already leased by t_static", out_c)
            self.assertIsNone(loom.running_info(loom.Thread(str(t_conflict))))

            code_bg, out_bg = self.run_loom(
                "run", "--home", str(t_conflict), "--bg", "--pause", "0", "--max-cycles", "1", "--gpu", "0",
                "--", sys.executable, "-c", "print('should never run')",
            )
            self.assertEqual(code_bg, 2, out_bg)
            self.assertIn("GPU 0 is already leased by t_static", out_bg)
            self.assertIsNone(loom.running_info(loom.Thread(str(t_conflict))))

            # 3. A pooled thread over pool [0,1] skips statically leased GPU 0 and gets GPU 1!
            seen_gpu_file = t_pooled / "scratch" / "gpu.txt"
            pooled_agent = self.env_dir / "pooled_agent.py"
            pooled_agent.write_text(
                textwrap.dedent(f"""\
                    import os, pathlib, subprocess, sys
                    pathlib.Path({str(seen_gpu_file)!r}).write_text(
                        os.environ.get("CUDA_VISIBLE_DEVICES", ""), encoding="utf-8"
                    )
                    pathlib.Path("STATE.md").write_text(
                        "# State\\n\\n## Big picture\\nRan on pool.\\n\\n## Next\\nNext.\\n\\n"
                        "## Waiting on the researcher\\nNothing.\\n", encoding="utf-8",
                    )
                    subprocess.run(
                        [sys.executable, sys.argv[1], "done", "principle", "Pooled cycle avoided static GPU."],
                        check=True, capture_output=True,
                    )
                """),
                encoding="utf-8",
            )
            self.ok(
                "run", "--home", str(t_pooled), "--pause", "0", "--max-cycles", "1",
                "--gpu", "pool", "--gpu-pool", "0,1",
                "--", sys.executable, str(pooled_agent), str(LOOM_SCRIPT),
            )
            self.assertEqual(seen_gpu_file.read_text(encoding="utf-8"), "1")
        finally:
            release_flag.write_text("go\n", encoding="utf-8")
            end_deadline = time.monotonic() + 10.0
            while time.monotonic() < end_deadline and loom.running_info(loom.Thread(str(t_static))) is not None:
                time.sleep(0.05)

        self.assertIsNone(loom.running_info(loom.Thread(str(t_static))))
        self.assertEqual(len(loom.Thread(str(t_static)).cycles()), 2)
        self.assertIsNone(pool_mod.pool_status(pool_dir, ["0", "1"])["0"])

        # After t_static exits, t_conflict can now acquire GPU 0 cleanly.
        quick = self.env_dir / "quick_ok.py"
        quick.write_text(
            textwrap.dedent("""\
                import pathlib, subprocess, sys
                pathlib.Path("STATE.md").write_text(
                    "# State\\n\\n## Big picture\\nAcquired GPU 0.\\n\\n## Next\\nStep 2.\\n\\n"
                    "## Waiting on the researcher\\nNothing.\\n", encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, sys.argv[1], "done", "principle", "Ran on GPU 0 after release."],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )
        self.ok(
            "run", "--home", str(t_conflict), "--pause", "0", "--max-cycles", "1", "--gpu", "0",
            "--", sys.executable, str(quick), str(LOOM_SCRIPT),
        )
        self.assertEqual(len(loom.Thread(str(t_conflict)).cycles()), 1)

    def test_static_gpu_sigkill_reclaims_lock_and_gpu_none_acquires_nothing(self):
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])

        # --gpu none and empty --gpu create zero gpu-*.lock files.
        t_cpu = self.make_thread("t_cpu")
        self.run_loom("run", "--home", str(t_cpu), "--pause", "0", "--max-cycles", "1", "--gpu", "none",
                      "--", sys.executable, "-c", "pass")
        self.assertEqual(list(pool_dir.glob("gpu-*.lock")) if pool_dir.is_dir() else [], [])

        # SIGKILL on a static --gpu 0 runner immediately frees gpu-0.lock (with zero orphan children).
        t_kill = self.make_thread("t_kill")
        sleeper = self.env_dir / "sleep_static.py"
        sleeper_pid_file = self.env_dir / "sleep_static.pid"
        sleeper.write_text(
            textwrap.dedent(f"""\
                import os, pathlib, time
                tmp = pathlib.Path({str(sleeper_pid_file) + ".tmp"!r})
                tmp.write_text(str(os.getpid()), encoding="utf-8")
                os.replace(tmp, {str(sleeper_pid_file)!r})
                time.sleep(30)
            """),
            encoding="utf-8",
        )
        runner_pid = None
        try:
            self.ok(
                "run", "--home", str(t_kill), "--bg", "--pause", "0", "--max-cycles", "1", "--gpu", "0",
                "--", sys.executable, str(sleeper),
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and (
                pool_mod.pool_status(pool_dir, ["0"])["0"] is None or not sleeper_pid_file.is_file()
            ):
                time.sleep(0.05)
            info = loom.running_info(loom.Thread(str(t_kill)))
            self.assertIsNotNone(info)
            runner_pid = int(info["pid"])
            runner_pgid = os.getpgid(runner_pid)
            self.assertNotEqual(runner_pgid, os.getpgid(os.getpid()))
            os.killpg(runner_pgid, signal.SIGKILL)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and pool_mod.pool_status(pool_dir, ["0"])["0"] is not None:
                time.sleep(0.05)
            self.assertIsNone(pool_mod.pool_status(pool_dir, ["0"])["0"])
            self.assertIsNone(loom.running_info(loom.Thread(str(t_kill))))
        finally:
            my_pgid = os.getpgid(os.getpid())
            if runner_pid is not None:
                try:
                    pg = os.getpgid(runner_pid)
                    if pg != my_pgid:
                        os.killpg(pg, signal.SIGKILL)
                except OSError:
                    pass
            if sleeper_pid_file.is_file():
                try:
                    spid = int(sleeper_pid_file.read_text(encoding="utf-8").strip())
                    try:
                        spg = os.getpgid(spid)
                        if spg != my_pgid:
                            os.killpg(spg, signal.SIGKILL)
                        else:
                            os.kill(spid, signal.SIGKILL)
                    except OSError:
                        os.kill(spid, signal.SIGKILL)
                except (OSError, ValueError):
                    pass


class TestStateAndOscillationGuardrails(V05CoreBase):
    def test_blank_or_missing_big_picture_blocked_but_minimal_finished_preserved(self):
        t = self.make_thread("t_state")

        for bad_state in (
            "# State\n\n## Next\nRun training.\n\n## Waiting on the researcher\nNothing.\n",
            "# State\n\n## Big picture\nNothing.\n\n## Next\nRun training.\n\n## Waiting on the researcher\nNothing.\n",
            "# State\n\n## Big picture\n<fill in>\n\n## Next\nRun training.\n",
        ):
            (t / "STATE.md").write_text(bad_state, encoding="utf-8")
            code_chk, out_chk = self.run_loom("check", "--home", str(t))
            self.assertEqual(code_chk, 1, out_chk)
            self.assertIn('## Big picture', out_chk)
            code_p, out_p = self.run_loom("done", "--home", str(t), "principle", "Tried with blank big picture.")
            self.assertEqual(code_p, 1, out_p)
            self.assertIn('## Big picture', out_p)
            code_f, out_f = self.run_loom("done", "--home", str(t), "finished", "Tried finishing with blank big picture.")
            self.assertEqual(code_f, 1, out_f)
            self.assertIn('## Big picture', out_f)

        # Preserves test_loom.py:862,870: `done finished` with ONLY non-blank `## Big picture` passes!
        (t / "STATE.md").write_text("# State\n\n## Big picture\nAll criteria verified cleanly.\n", encoding="utf-8")
        self.ok("done", "--home", str(t), "finished", "Verified Done when with minimal state.")
        self.assertIn("Within budget.", self.ok("check", "--home", str(t)))

    def test_next_step_hash_formula_unchanged(self):
        t = self.make_thread("t_hash")
        self.set_state(t, next_step="  Train   baseline   on seed 0.  ")
        expected = hashlib.sha256("Train baseline on seed 0.".encode()).hexdigest()[:12]
        self.assertEqual(loom.next_step(loom.Thread(str(t))), expected)

    def test_oscillation_triggers_stepback_ignores_non_work_and_resets_on_stepback_and_rollback(self):
        t = self.make_thread(
            "t_osc",
            config_text=self.limits + "[cycle]\nstep_back_every = 10\ndetail_streak = 5\n",
        )
        thread = loom.Thread(str(t))

        # Cycle 1: Next = A
        self.set_state(t, next_step="Try learning rate 1e-3.")
        self.ok("done", "--home", str(t), "principle", "Tested baseline setup before lr sweep.")
        self.assertIsNone(loom.step_back_due(thread))

        # Non-WORK interruptions (cleanup / waiting) keeping Next = A must NOT false-trigger oscillation.
        (t / "scratch" / "tmp.bin").write_bytes(b"12345")
        self.ok("seal", "--home", str(t))
        (t / "scratch" / "tmp.bin").unlink()
        self.set_state(t, next_step="Try learning rate 1e-3.", asks="Should we also try AdamW?")
        self.ok("done", "--home", str(t), "cleanup", "Removed temporary binary from scratch.")
        self.assertIsNone(loom.step_back_due(thread))
        self.ok("done", "--home", str(t), "waiting", "Asked researcher whether to include AdamW.")
        self.assertIsNone(loom.step_back_due(thread))

        # Cycle 4 (WORK #2): Next = B
        self.set_state(t, next_step="Try learning rate 3e-4.", asks="Nothing.")
        self.ok("done", "--home", str(t), "principle", "Switched plan to lower learning rate.")
        self.assertIsNone(loom.step_back_due(thread))

        # Cycle 5 (WORK #3): Next = A again -> A -> B -> A oscillation!
        self.set_state(t, next_step="Try learning rate 1e-3.")
        out_osc = self.ok("done", "--home", str(t), "principle", "Reverted plan back to lr 1e-3.")
        self.assertIn("oscillating 'Next' plan", out_osc)
        self.assertEqual(
            loom.step_back_due(thread),
            "oscillating 'Next' plan (repeated step since last step back)",
        )
        self.assertIn("This cycle: step back", self.ok("brief", "--home", str(t)))

        # Further WORK cycles are mechanically refused until stepback closes.
        self.set_state(t, next_step="Try learning rate 1e-4.")
        code_ref, out_ref = self.run_loom("done", "--home", str(t), "principle", "Ignored forced stepback.")
        self.assertEqual(code_ref, 1, out_ref)
        self.assertIn("oscillating 'Next' plan", out_ref)

        # Closing stepback clears the oscillation history cleanly.
        self.ok("done", "--home", str(t), "stepback", "Re-evaluated sweep and picked lr 1e-4.")
        self.assertIsNone(loom.step_back_due(thread))

        # Build up detail streak + oscillation, then verify a `rollback` record resets ALL counters.
        self.set_state(t, next_step="Plan X.")
        self.ok("done", "--home", str(t), "detail", "Minor logging adjustment for Plan X.")
        self.set_state(t, next_step="Plan Y.")
        self.ok("done", "--home", str(t), "detail", "Minor plotting adjustment for Plan Y.")
        self.set_state(t, next_step="Plan X.")
        self.ok("done", "--home", str(t), "detail", "Returned to Plan X tweaks.")
        self.assertIsNotNone(loom.step_back_due(thread))

        loom.append_jsonl(thread.store / "cycles.jsonl", {
            "n": len(thread.cycles()) + 1,
            "ts": loom.now(),
            "kind": "rollback",
            "rollback_to": 1,
            "note": "Rolled back to cycle 1.",
            "disk": 40,
            "next": loom.next_step(thread),
        })
        self.assertIsNone(loom.step_back_due(thread))

        # After rollback, revisiting Plan X once and doing 1 detail cycle stays cleanly below thresholds.
        self.set_state(t, next_step="Plan Z.")
        self.ok("done", "--home", str(t), "detail", "Post-rollback cleanup tweak for Plan Z.")
        self.assertIsNone(loom.step_back_due(thread))
        self.set_state(t, next_step="Plan X.")
        self.ok("done", "--home", str(t), "detail", "Post-rollback revisit of Plan X once.")
        self.assertIsNone(loom.step_back_due(thread))


class TestLiveCooldownAndElapsedVisibility(V05CoreBase):
    def _stop_and_wait(self, *threads: Path) -> None:
        for folder in threads:
            try:
                self.run_loom("stop", "--force", str(folder))
            except Exception:
                pass
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if all(loom.running_info(loom.Thread(str(f))) is None for f in threads):
                break
            time.sleep(0.05)

    def test_cooldown_wait_gpu_and_elapsed_formatting_in_watch_and_threads(self):
        t_run = self.make_thread("t_fmt_run")
        t_gpu = self.make_thread("t_fmt_gpu")
        t_cd = self.make_thread("t_fmt_cd")

        os.environ["LOOM_NOW"] = "2026-12-12T10:02:05Z"
        l_run = loom.ThreadLock(loom.Thread(str(t_run)))
        l_gpu = loom.ThreadLock(loom.Thread(str(t_gpu)))
        l_cd = loom.ThreadLock(loom.Thread(str(t_cd)))
        l_run.acquire({
            "pid": 1111, "agent": "claude", "started": "2026-12-12T10:00:00Z",
            "state": "running", "cycle_started": "2026-12-12T10:00:00Z",
            "cycle": 2, "gpu": "0", "gpu_mode": "pool",
        })
        l_gpu.acquire({
            "pid": 2222, "agent": "codex", "started": "2026-12-12T10:01:00Z",
            "state": "wait_gpu", "cycle": 1, "gpu": "", "gpu_mode": "pool:waiting",
        })
        l_cd.acquire({
            "pid": 3333, "agent": "deepseek", "started": "2026-12-12T10:01:30Z",
            "state": "cooldown", "cooldown_provider": "deepseek",
            "cooldown_until": time.time() + 25.0, "cycle": 3, "gpu": "", "gpu_mode": "pool",
        })
        self.addCleanup(l_run.release)
        self.addCleanup(l_gpu.release)
        self.addCleanup(l_cd.release)

        snap = loom.watch_snapshot([t_run, t_gpu, t_cd])
        self.assertEqual(snap["counts"]["running"], 1)
        self.assertEqual(snap["counts"]["waiting_gpu"], 1)
        self.assertEqual(snap["counts"]["cooldown"], 1)

        by_name = {item["name"]: item for item in snap["threads"]}
        self.assertEqual(by_name["t_fmt_run"]["state"], "RUNNING")
        self.assertEqual(by_name["t_fmt_run"]["cycle"], "c2 (2m05s)")
        self.assertEqual(by_name["t_fmt_run"]["cycle_elapsed_seconds"], 125)
        self.assertIsNone(by_name["t_fmt_run"]["cooldown_provider"])
        self.assertIsNone(by_name["t_fmt_run"]["cooldown_remaining_seconds"])

        self.assertEqual(by_name["t_fmt_gpu"]["state"], "WAIT-GPU")
        self.assertEqual(by_name["t_fmt_gpu"]["gpu"], "pool:wait")
        self.assertIsNone(by_name["t_fmt_gpu"]["cooldown_provider"])

        self.assertEqual(by_name["t_fmt_cd"]["state"], "COOLDOWN")
        self.assertEqual(by_name["t_fmt_cd"]["cooldown_provider"], "deepseek")
        self.assertGreater(by_name["t_fmt_cd"]["cooldown_remaining_seconds"], 0)
        self.assertTrue(by_name["t_fmt_cd"]["agent"].startswith("deepseek("))

        rendered = loom.render_watch([t_run, t_gpu, t_cd], snap=snap)
        self.assertIn("1 running, 1 waiting gpu, 1 cooldown", rendered)
        self.assertIn("COOLDOWN", rendered)
        self.assertIn("c2 (2m05s)", rendered)

        threads_out = self.ok("threads", str(t_run), str(t_gpu), str(t_cd))
        self.assertIn("t_fmt_run: RUNNING (claude, pid 1111, gpu 0 [pool], cycle 2 (2m05s))", threads_out)
        self.assertIn("t_fmt_gpu: WAIT-GPU (codex, pid 2222, waiting for gpu, cycle 1)", threads_out)
        self.assertIn("t_fmt_cd: COOLDOWN (deepseek, pid 3333, cooldown deepseek (", threads_out)

    def test_live_cmd_run_transitions_cooldown_to_wait_gpu_to_running_and_post_fallback_cooldown(self):
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        t1 = self.make_thread("t_cd_live1")
        t2 = self.make_thread("t_cd_live2")
        ready_flag = t1 / "scratch" / "running.txt"
        release_flag = t1 / "scratch" / "release.txt"

        worker = self.env_dir / "cd_live_worker.py"
        worker.write_text(
            textwrap.dedent(f"""\
                import pathlib, subprocess, sys, time
                pathlib.Path({str(ready_flag)!r}).write_text("running\\n", encoding="utf-8")
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not pathlib.Path({str(release_flag)!r}).exists():
                    time.sleep(0.05)
                pathlib.Path("STATE.md").write_text(
                    "# State\\n\\n## Big picture\\nCompleted after cooldown.\\n\\n"
                    "## Next\\nStep 2.\\n\\n## Waiting on the researcher\\nNothing.\\n",
                    encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, sys.argv[1], "done", "principle", "Closed cycle after cooldown and GPU wait."],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )
        agents_file = self.env_dir / "cd_live_agents.toml"
        agents_file.write_text(
            f'[solo]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(worker))}, {json.dumps(str(LOOM_SCRIPT))}]\n\n'
            f'[missing]\ncmd = ["/nonexistent/loom-missing-binary-for-test"]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)

        # Hold GPU 0 statically so after cooldown expires, t1 enters WAIT-GPU before RUNNING.
        blocker = pool_mod.acquire_static(["0"], pool_dir, {"thread": "blocker", "pid": 9999, "cycle": 1})
        self.addCleanup(blocker.release)

        # Path 1: pre-GPU all-providers cooldown sleep -> WAIT-GPU -> RUNNING.
        agents_mod.record_cooldown("alias:solo", seconds=0.9, reason="burst")
        try:
            self.ok(
                "run", "--home", str(t1), "--bg", "--agent", "solo",
                "--gpu", "pool", "--gpu-pool", "0", "--pause", "0", "--max-cycles", "1",
            )
            seen_cd = None
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                snap = loom.watch_snapshot([t1])
                if snap["threads"][0]["state"] == "COOLDOWN":
                    seen_cd = (snap, loom.running_info(loom.Thread(str(t1))))
                    break
                time.sleep(0.03)
            self.assertIsNotNone(seen_cd, "expected live COOLDOWN state in watch_snapshot")
            cd_snap, cd_lock = seen_cd
            self.assertEqual(cd_snap["counts"]["cooldown"], 1)
            self.assertEqual(cd_snap["threads"][0]["cooldown_provider"], "solo")
            self.assertGreaterEqual(cd_snap["threads"][0]["cooldown_remaining_seconds"], 0)
            self.assertEqual(cd_lock["state"], "cooldown")
            self.assertEqual(cd_lock["cooldown_provider"], "solo")
            self.assertIn("cooldown_until", cd_lock)

            # Once cooldown expires, t1 transitions cleanly to WAIT-GPU with cooldown fields cleared.
            seen_wait = None
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline:
                snap = loom.watch_snapshot([t1])
                if snap["threads"][0]["state"] == "WAIT-GPU":
                    seen_wait = (snap, loom.running_info(loom.Thread(str(t1))))
                    break
                time.sleep(0.04)
            self.assertIsNotNone(seen_wait, "expected transition from COOLDOWN to WAIT-GPU")
            wait_snap, wait_lock = seen_wait
            self.assertEqual(wait_snap["counts"]["waiting_gpu"], 1)
            self.assertEqual(wait_snap["counts"]["cooldown"], 0)
            self.assertEqual(wait_lock["state"], "wait_gpu")
            self.assertNotIn("cooldown_provider", wait_lock)
            self.assertNotIn("cooldown_until", wait_lock)

            # Release GPU 0 -> t1 transitions to RUNNING with cycle_started populated.
            blocker.release()
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline and not ready_flag.exists():
                time.sleep(0.04)
            self.assertTrue(ready_flag.exists())
            run_snap = loom.watch_snapshot([t1])
            run_lock = loom.running_info(loom.Thread(str(t1)))
            self.assertEqual(run_snap["threads"][0]["state"], "RUNNING")
            self.assertIsNotNone(run_snap["threads"][0]["cycle_elapsed_seconds"])
            self.assertGreaterEqual(run_snap["threads"][0]["cycle_elapsed_seconds"], 0)
            self.assertEqual(run_lock["state"], "running")
            self.assertIn("cycle_started", run_lock)
            self.assertNotIn("cooldown_provider", run_lock)
            self.assertNotIn("cooldown_until", run_lock)

            release_flag.write_text("go\n", encoding="utf-8")
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline and loom.running_info(loom.Thread(str(t1))) is not None:
                time.sleep(0.05)
            self.assertEqual(len(loom.Thread(str(t1)).cycles()), 1)

            # Path 2: post-fallback cooldown sleep (`solo` cooled + `missing` unavailable).
            agents_mod.record_cooldown("alias:solo", seconds=30.0, reason="quota")
            self.ok(
                "run", "--home", str(t2), "--bg", "--agent", "solo,missing",
                "--pause", "0", "--max-cycles", "1",
            )
            seen_cd2 = None
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                snap2 = loom.watch_snapshot([t2])
                if snap2["threads"][0]["state"] == "COOLDOWN":
                    seen_cd2 = (snap2, loom.running_info(loom.Thread(str(t2))))
                    break
                time.sleep(0.03)
            self.assertIsNotNone(seen_cd2, "expected post-fallback COOLDOWN state in watch_snapshot")
            self.assertEqual(seen_cd2[0]["counts"]["cooldown"], 1)
            self.assertEqual(seen_cd2[1]["state"], "cooldown")
            self.assertEqual(seen_cd2[1]["cooldown_provider"], "solo")
            self.assertIn("cooldown_until", seen_cd2[1])
        finally:
            release_flag.write_text("go\n", encoding="utf-8")
            self._stop_and_wait(t1, t2)


class TestTenThreadFourGpuPortfolioStress(V05CoreBase):
    def _git(self, cwd: Path, *args: str) -> subprocess.CompletedProcess:
        res = subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(res.returncode, 0, f"git {args} failed: {res.stderr}")
        return res

    def test_ten_threads_four_gpus_mixed_stepback_sigkill_429_burst_and_report(self):
        os.environ["LOOM_GPU_IGNORE_UTIL"] = "1"
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])

        repo = self.root / "portfolio10"
        repo.mkdir()
        self._git(repo, "init")
        self._git(repo, "config", "user.name", "Loom Stress")
        self._git(repo, "config", "user.email", "loom@stress.local")
        (repo / ".gitignore").write_text(".loom/\nscratch/\n", encoding="utf-8")
        (repo / "README.md").write_text("# Ten-Thread Portfolio Stress\n", encoding="utf-8")
        self._git(repo, "add", ".gitignore", "README.md")
        self._git(repo, "commit", "--no-verify", "-m", "initial commit")

        cfg = textwrap.dedent("""\
            [budget]
            files = 12
            depth = 2
            state_lines = 120

            [cycle]
            step_back_every = 3
            detail_streak = 3
            auto_commit = true

            [resources]
            disk_clean_at = 101
            disk_stop_at = 101
        """)
        threads = [self.make_thread(f"portfolio10/t{i:02d}", config_text=cfg) for i in range(10)]
        cd_probe = self.make_thread("cd_probe", config_text=self.limits)

        events_dir = self.env_dir / "events10"
        hits_dir = self.env_dir / "hits429"
        events_dir.mkdir()
        hits_dir.mkdir()

        primary_429 = self.env_dir / "primary_429.py"
        primary_429.write_text(
            textwrap.dedent(f"""\
                import os, pathlib, sys, time
                hits = pathlib.Path({str(hits_dir)!r})
                (hits / f"{{os.getpid()}}_{{time.time_ns()}}.hit").write_text(
                    os.environ.get("LOOM_THREAD", "?"), encoding="utf-8"
                )
                print("Error: HTTP 429 Too Many Requests - rate limit exceeded", file=sys.stderr, flush=True)
                sys.exit(1)
            """),
            encoding="utf-8",
        )

        worker = self.env_dir / "portfolio10_worker.py"
        worker.write_text(
            textwrap.dedent(f"""\
                import json, os, pathlib, subprocess, sys, time
                loom_py = sys.argv[1]
                events_dir = pathlib.Path({str(events_dir)!r})
                gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
                thread = os.environ.get("LOOM_THREAD", pathlib.Path.cwd().name)
                log = pathlib.Path(".loom/cycles.jsonl")
                done = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0
                cycle_n = done + 1

                if cycle_n == 3:
                    # Cycle 3 is a mechanical zero-GPU stepback (step_back_every = 3).
                    assert gpu == "", f"stepback unexpectedly received GPU {{gpu!r}}"
                    (events_dir / f"{{thread}}_c{{cycle_n}}_stepback.json").write_text(
                        json.dumps({{"thread": thread, "cycle": cycle_n, "mode": "stepback", "gpu": gpu}}),
                        encoding="utf-8",
                    )
                    pathlib.Path("STATE.md").write_text(
                        f"# State\\n\\n## Big picture\\nStepped back for {{thread}} after 2 work cycles.\\n\\n"
                        f"## Next\\nFinalize {{thread}} evaluation.\\n\\n"
                        f"## Waiting on the researcher\\nNothing.\\n",
                        encoding="utf-8",
                    )
                    subprocess.run(
                        [sys.executable, loom_py, "done", "stepback", f"Reviewed {{thread}} progress with zero code edits."],
                        check=True, capture_output=True,
                    )
                    sys.exit(0)

                # One-shot SIGKILL victim on t00 cycle 1 while actively holding its leased GPU.
                if thread == "t00" and cycle_n == 1:
                    armed = pathlib.Path("scratch/victim_armed.txt")
                    try:
                        fd = os.open(str(armed), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                        os.close(fd)
                        is_victim = True
                    except FileExistsError:
                        is_victim = False
                    if is_victim:
                        hold_start = time.monotonic()
                        ready = pathlib.Path("scratch/victim_ready.json")
                        tmp_ready = pathlib.Path("scratch/.victim_ready.tmp")
                        tmp_ready.write_text(
                            json.dumps({{"gpu": gpu, "hold_start": hold_start, "pid": os.getpid()}}),
                            encoding="utf-8",
                        )
                        os.replace(tmp_ready, ready)
                        time.sleep(20.0)
                        sys.exit(1)

                t0 = time.monotonic()
                time.sleep(0.08)
                t1 = time.monotonic()
                (events_dir / f"{{thread}}_c{{cycle_n}}_work.json").write_text(
                    json.dumps({{
                        "thread": thread, "cycle": cycle_n, "mode": "work",
                        "gpu": gpu, "start": t0, "end": t1, "pid": os.getpid(),
                    }}),
                    encoding="utf-8",
                )
                pathlib.Path("exp.py").write_text(
                    f"THREAD = {{thread!r}}\\nCYCLE = {{cycle_n}}\\nGPU = {{gpu!r}}\\n",
                    encoding="utf-8",
                )
                if cycle_n >= 4:
                    pathlib.Path("STATE.md").write_text(
                        f"# State\\n\\n## Big picture\\n{{thread}} met all criteria on cycle {{cycle_n}}.\\n\\n"
                        f"## Next\\nNone.\\n\\n## Waiting on the researcher\\nNothing.\\n",
                        encoding="utf-8",
                    )
                    kind = "finished"
                    note = f"Finished {{thread}} evaluation cleanly on GPU {{gpu}}."
                else:
                    pathlib.Path("STATE.md").write_text(
                        f"# State\\n\\n## Big picture\\n{{thread}} completed cycle {{cycle_n}} on GPU {{gpu}}.\\n\\n"
                        f"## Next\\nAdvance {{thread}} to cycle {{cycle_n + 1}}.\\n\\n"
                        f"## Waiting on the researcher\\nNothing.\\n",
                        encoding="utf-8",
                    )
                    kind = "principle"
                    note = f"Ran {{thread}} cycle {{cycle_n}} experiment on GPU {{gpu}}."
                subprocess.run(
                    [sys.executable, loom_py, "done", kind, note],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )

        agents_file = self.env_dir / "portfolio10_agents.toml"
        agents_file.write_text(
            f'[primary]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(primary_429))}]\n\n'
            f'[backup]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(worker))}, {json.dumps(str(LOOM_SCRIPT))}]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)
        os.environ["LOOM_COOLDOWN_SECONDS"] = "90"

        victim_worker_pid: int | None = None
        try:
            up_out = self.ok(
                "up", str(repo), "--agent", "primary,backup",
                "--gpu-pool", "0,1,2,3", "--pause", "0", "--max-cycles", "6",
            )
            self.assertIn("Portfolio: started 10, skipped 0, failed 0.", up_out)

            # Wait until victim t00 acquires a pooled GPU and signals ready, then SIGKILL it!
            t00 = threads[0]
            victim_ready = t00 / "scratch" / "victim_ready.json"
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and not victim_ready.is_file():
                time.sleep(0.03)
            self.assertTrue(victim_ready.is_file(), "victim t00 never reached GPU hold state")

            victim_info = json.loads(victim_ready.read_text(encoding="utf-8"))
            killed_gpu = str(victim_info["gpu"])
            hold_start = float(victim_info["hold_start"])
            victim_worker_pid = int(victim_info["pid"])
            self.assertIn(killed_gpu, ("0", "1", "2", "3"))

            live_t00 = loom.running_info(loom.Thread(str(t00)))
            self.assertIsNotNone(live_t00)
            victim_runner_pid = int(live_t00["pid"])
            victim_pgid = os.getpgid(victim_runner_pid)
            self.assertNotEqual(victim_pgid, os.getpgid(os.getpid()))

            kill_before_ts = time.monotonic()
            os.killpg(victim_pgid, signal.SIGKILL)
            # Reap the victim worker session too so zero orphan sleepers survive after SIGKILL.
            try:
                wpg = os.getpgid(victim_worker_pid)
                if wpg != os.getpgid(os.getpid()):
                    os.killpg(wpg, signal.SIGKILL)
                else:
                    os.kill(victim_worker_pid, signal.SIGKILL)
            except OSError:
                pass

            # Verify instant OS-kernel reclamation of t00's run.lock and GPU lease.
            reclaim_deadline = time.monotonic() + 5.0
            while time.monotonic() < reclaim_deadline:
                t00_live = loom.running_info(loom.Thread(str(t00)))
                gpu_holder = pool_mod.pool_status(pool_dir, ["0", "1", "2", "3"]).get(killed_gpu)
                if t00_live is None and (gpu_holder is None or gpu_holder.get("thread") != "t00"):
                    break
                time.sleep(0.03)
            self.assertIsNone(loom.running_info(loom.Thread(str(t00))))
            holder_after = pool_mod.pool_status(pool_dir, ["0", "1", "2", "3"]).get(killed_gpu)
            self.assertTrue(holder_after is None or holder_after.get("thread") != "t00")

            # Restart t00 via `loom up` (must cleanly skip already running/finished siblings).
            restart_out = self.ok(
                "up", str(repo), "--agent", "primary,backup",
                "--gpu-pool", "0,1,2,3", "--pause", "0", "--max-cycles", "6",
            )
            self.assertIn("Portfolio: started 1, skipped 9, failed 0.", restart_out)

            # Wait for all 10 threads to finish cleanly.
            done_deadline = time.monotonic() + 60.0
            while time.monotonic() < done_deadline:
                if all(
                    len(loom.Thread(str(t)).cycles()) == 4 and loom.running_info(loom.Thread(str(t))) is None
                    for t in threads
                ):
                    break
                time.sleep(0.05)

            for t in threads:
                cycles = loom.Thread(str(t)).cycles()
                log_tail = (t / ".loom" / "run.log").read_text(encoding="utf-8")[-800:]
                self.assertEqual(len(cycles), 4, f"{t.name} cycles={len(cycles)}\n{log_tail}")
                self.assertEqual([c["kind"] for c in cycles], ["principle", "principle", "stepback", "finished"])
                self.assertIsNone(loom.running_info(loom.Thread(str(t))))

            # Verify shared 429 cooldown burst protection (no thundering-herd escalation)
            # AND live COOLDOWN visibility in watch_snapshot against the shared cooldown file.
            hit_count = len(list(hits_dir.glob("*.hit")))
            self.assertGreaterEqual(hit_count, 1)
            self.assertLess(hit_count, 15, f"expected shared cooldown skipping, got {hit_count} primary hits")
            active_cd = agents_mod.active_cooldowns()
            self.assertIn("alias:primary", active_cd)
            self.assertEqual(active_cd["alias:primary"]["hits"], 1)

            self.ok(
                "run", "--home", str(cd_probe), "--bg", "--agent", "primary",
                "--pause", "0", "--max-cycles", "1",
            )
            cd_seen = None
            cd_deadline = time.monotonic() + 5.0
            while time.monotonic() < cd_deadline:
                snap_cd = loom.watch_snapshot([cd_probe])
                if snap_cd["threads"][0]["state"] == "COOLDOWN":
                    cd_seen = snap_cd
                    break
                time.sleep(0.03)
            self.assertIsNotNone(cd_seen, "expected COOLDOWN state in watch_snapshot from shared 429 burst")
            self.assertEqual(cd_seen["counts"]["cooldown"], 1)
            self.assertEqual(cd_seen["threads"][0]["cooldown_provider"], "primary")
            self.assertGreater(cd_seen["threads"][0]["cooldown_remaining_seconds"], 0)
            self.assertIn("1 cooldown", loom.render_watch([cd_probe], snap=cd_seen))
        finally:
            if victim_worker_pid is not None:
                try:
                    wpg = os.getpgid(victim_worker_pid)
                    if wpg != os.getpgid(os.getpid()):
                        os.killpg(wpg, signal.SIGKILL)
                    else:
                        os.kill(victim_worker_pid, signal.SIGKILL)
                except OSError:
                    pass
            for folder in (*threads, cd_probe):
                if loom.running_info(loom.Thread(str(folder))) is not None:
                    self.run_loom("stop", "--force", str(folder))
            clean_deadline = time.monotonic() + 8.0
            while time.monotonic() < clean_deadline:
                if all(loom.running_info(loom.Thread(str(f))) is None for f in (*threads, cd_probe)):
                    break
                time.sleep(0.05)

        # Mechanical GPU mutual-exclusion and 4-GPU utilization checks.
        work_events = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(events_dir.glob("*_work.json"))]
        sb_events = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(events_dir.glob("*_stepback.json"))]
        self.assertEqual(len(work_events), 30)
        self.assertEqual(len(sb_events), 10)
        for ev in sb_events:
            self.assertEqual(ev["gpu"], "")

        by_gpu: dict[str, list[tuple[float, float, str]]] = {str(i): [] for i in range(4)}
        by_gpu[killed_gpu].append((hold_start, kill_before_ts, "t00_pre_sigkill"))
        for ev in work_events:
            gid = str(ev["gpu"])
            self.assertIn(gid, by_gpu)
            by_gpu[gid].append((float(ev["start"]), float(ev["end"]), f"{ev['thread']}_c{ev['cycle']}"))

        for gid, intervals in by_gpu.items():
            self.assertGreaterEqual(len(intervals), 1, f"GPU {gid} was never utilized")
            intervals.sort()
            for (_, end_a, label_a), (start_b, _, label_b) in zip(intervals, intervals[1:]):
                self.assertLessEqual(
                    end_a, start_b,
                    f"GPU {gid} overlap between {label_a} (end={end_a}) and {label_b} (start={start_b})",
                )

        # Zero leftover GPU pool locks.
        self.assertEqual(
            pool_mod.pool_status(pool_dir, ["0", "1", "2", "3"]),
            {"0": None, "1": None, "2": None, "3": None},
        )

        # Mechanical shared-git-repo integrity checks (0 index corruption, 40 valid cycle commits).
        self.assertEqual(self._git(repo, "status", "--porcelain").stdout.strip(), "")
        self.assertEqual(self._git(repo, "diff", "--cached", "--name-only").stdout.strip(), "")
        commit_count = int(self._git(repo, "rev-list", "--count", "HEAD").stdout.strip())
        self.assertGreaterEqual(commit_count, 41)
        for t in threads:
            for c in loom.Thread(str(t)).cycles():
                sha = c.get("commit")
                self.assertTrue(sha, f"missing commit SHA in {t.name} cycle {c['n']}")
                self._git(repo, "cat-file", "-e", f"{sha}^{{commit}}")

        # Mechanical `loom report --json` portfolio verification.
        report_data = json.loads(self.ok("report", str(repo), "--json"))
        summary = report_data["summary"]
        self.assertEqual(summary["threads_total"], 10)
        self.assertEqual(summary["threads_finished"], 10)
        self.assertEqual(summary["completion_rate"], 1.0)
        self.assertEqual(summary["budget_compliance_rate"], 1.0)
        self.assertEqual(summary["gpu_conflicts"], 0)
        self.assertEqual(summary["stepback_code_edits_total"], 0)
        self.assertEqual(summary["cycles_total"], 40)


if __name__ == "__main__":
    unittest.main()
