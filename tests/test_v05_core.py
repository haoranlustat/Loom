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
        self.assertEqual(loom.__version__, "0.5.0")
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), "loom 0.5.0")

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

        # SIGKILL on a static --gpu 0 runner immediately frees gpu-0.lock.
        t_kill = self.make_thread("t_kill")
        sleeper = self.env_dir / "sleep_static.py"
        sleeper.write_text("import time; time.sleep(30)\n", encoding="utf-8")
        self.ok(
            "run", "--home", str(t_kill), "--bg", "--pause", "0", "--max-cycles", "1", "--gpu", "0",
            "--", sys.executable, str(sleeper),
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and pool_mod.pool_status(pool_dir, ["0"])["0"] is None:
            time.sleep(0.05)
        info = loom.running_info(loom.Thread(str(t_kill)))
        self.assertIsNotNone(info)
        pid = int(info["pid"])
        os.killpg(os.getpgid(pid), signal.SIGKILL)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and pool_mod.pool_status(pool_dir, ["0"])["0"] is not None:
            time.sleep(0.05)
        self.assertIsNone(pool_mod.pool_status(pool_dir, ["0"])["0"])
        self.assertIsNone(loom.running_info(loom.Thread(str(t_kill))))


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


if __name__ == "__main__":
    unittest.main()
