"""Tests for Loom's GPU pool (`pool.py`), portfolio ops (`ops.py`), `install.sh`, and docs/CI parity.

Standard library only (Python 3.11+):
  PYTHONDONTWRITEBYTECODE=1 python3 -W default -m unittest tests/test_pool_ops.py -v

Covers dynamic & static GPU `flock` leases, `up`/`stop`/`status`/`report`/`watch`/
`history`/`doctor`/`rollback`/`answer`, `install.sh` safety, manifest/README/
ARCHITECTURE/SKILL invariants, and CI workflow structure.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import io
import json
import math
import os
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from _helpers import (
    INSTALL_SCRIPT as INSTALL_SH,
    LOOM_SCRIPT,
    LoomOpsTestBase,
    LoomTestBase,
    PORTFOLIO_RUN_SH,
    REPO_ROOT,
    SCRIPTS,
    STATE_TPL,
    agents_mod,
    git_cmd as _git,
    hooks_mod,
    loom,
    pool_mod,
)


POOL_WORKER_AGENT = textwrap.dedent("""\
    import json, os, pathlib, subprocess, sys, time
    loom_py, events_dir, hold_s = sys.argv[1], pathlib.Path(sys.argv[2]), float(sys.argv[3])
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    thread = os.environ.get("LOOM_THREAD", pathlib.Path.cwd().name)
    log = pathlib.Path(".loom/cycles.jsonl")
    done = len(log.read_text().splitlines()) if log.exists() else 0
    t0 = time.monotonic()
    time.sleep(hold_s)
    t1 = time.monotonic()
    events_dir.mkdir(parents=True, exist_ok=True)
    (events_dir / f"{thread}_c{done + 1}.json").write_text(json.dumps({
        "thread": thread, "cycle": done + 1, "gpu": gpu, "start": t0, "end": t1,
    }))
    pathlib.Path("STATE.md").write_text(
        f"# State\\n\\n## Big picture\\nRan cycle {done + 1} on gpu {gpu}.\\n\\n"
        f"## Next\\nRun cycle {done + 2}.\\n\\n## Waiting on the researcher\\nNothing.\\n"
    )
    subprocess.run(
        [sys.executable, loom_py, "done", "principle", f"Completed cycle {done + 1} on GPU {gpu}."],
        check=True, capture_output=True,
    )
""")


class TestDynamicGpuPoolAndPortfolio(LoomTestBase):
    def test_gpu_spec_and_pool_validation_and_zero_gpu_auto_fallback(self):
        self.assertEqual(pool_mod.parse_gpu_spec("pool"), "pool:1")
        self.assertEqual(pool_mod.parse_gpu_spec("pool:2"), "pool:2")
        self.assertEqual(pool_mod.parse_gpu_spec("auto"), "auto")
        self.assertEqual(pool_mod.parse_gpu_spec("auto:0, 1"), "auto:0,1")
        for bad in ("pool:0", "pool:-1", "pool:abc", "../0", "0/1", "0,pool", "auto:../1"):
            with self.assertRaises(pool_mod.PoolError):
                pool_mod.parse_gpu_spec(bad)

        t = self.make_thread("t_val")
        # pool:3 on 2-GPU pool fails fast with exit code 2
        code, out = self.run_loom("run", "--home", str(t), "--gpu", "pool:3", "--gpu-pool", "0,1", "--", "true")
        self.assertEqual(code, 2, out)
        self.assertIn("only has 2", out)

        # auto:2,3 on host with GPUs 0,1 fails fast
        loom.gpus = lambda: [
            {"index": "0", "busy": 0, "used": 0, "total": 24 * 2 ** 30},
            {"index": "1", "busy": 0, "used": 0, "total": 24 * 2 ** 30},
        ]
        code2, out2 = self.run_loom("run", "--home", str(t), "--gpu", "auto:2,3", "--", "true")
        self.assertEqual(code2, 2, out2)
        self.assertIn("matched no detected GPUs", out2)

        # 0-GPU host under `auto` falls back cleanly to CPU (`CUDA_VISIBLE_DEVICES=""`) without hanging
        loom.gpus = lambda: []
        marker = t / "scratch" / "gpu_seen.txt"
        code3, out3 = self.run_loom(
            "run", "--home", str(t), "--pause", "0", "--max-cycles", "1", "--gpu", "auto", "--",
            sys.executable, "-c",
            f"import os, pathlib; pathlib.Path({str(marker)!r}).write_text(repr(os.environ.get('CUDA_VISIBLE_DEVICES')))",
        )
        self.assertEqual(code3, 1, out3)  # inline script did not close cycle, but DID run on CPU
        self.assertEqual(marker.read_text(), "''")

    def test_four_parallel_threads_share_two_pooled_gpus_zero_collision(self):
        ws = self.root / "portfolio"
        ws.mkdir()
        threads = [self.make_thread(f"portfolio/t{i}") for i in range(4)]
        events_dir = self.env_dir / "events"
        agent = self.env_dir / "pool_agent.py"
        agent.write_text(POOL_WORKER_AGENT, encoding="utf-8")

        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        pool_dir.mkdir(parents=True, exist_ok=True)
        for gid in ("0", "1"):
            (pool_dir / f"gpu-{gid}.lock").touch()
        inodes_before = {gid: (pool_dir / f"gpu-{gid}.lock").stat().st_ino for gid in ("0", "1")}

        out = self.ok(
            "up", str(ws), "--gpu-pool", "0,1", "--pause", "0", "--max-cycles", "2",
            "--", sys.executable, str(agent), str(LOOM_SCRIPT), str(events_dir), "0.18",
        )
        self.assertIn("Portfolio: started 4, skipped 0, failed 0.", out)

        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if all(
                len(loom.Thread(str(t)).cycles()) == 2 and loom.running_info(loom.Thread(str(t))) is None
                for t in threads
            ):
                break
            time.sleep(0.1)

        for t in threads:
            self.assertEqual(len(loom.Thread(str(t)).cycles()), 2, (t / ".loom/run.log").read_text())
            self.assertIsNone(loom.running_info(loom.Thread(str(t))))

        events = [json.loads(p.read_text()) for p in sorted(events_dir.glob("*.json"))]
        self.assertEqual(len(events), 8)
        by_gpu: dict[str, list[tuple[float, float, str]]] = {"0": [], "1": []}
        for ev in events:
            self.assertIn(ev["gpu"], ("0", "1"))
            by_gpu[ev["gpu"]].append((ev["start"], ev["end"], f"{ev['thread']}_c{ev['cycle']}"))

        # Verify strict mutual exclusion on every GPU (zero overlapping intervals).
        for gid, intervals in by_gpu.items():
            intervals.sort()
            for (_, end_a, a), (start_b, _, b) in zip(intervals, intervals[1:]):
                self.assertLessEqual(end_a, start_b, f"GPU {gid} collision: {a} vs {b}")

        # Verify lockfiles were never unlinked (stable inodes).
        inodes_after = {gid: (pool_dir / f"gpu-{gid}.lock").stat().st_ino for gid in ("0", "1")}
        self.assertEqual(inodes_before, inodes_after)
        self.assertEqual(pool_mod.pool_status(pool_dir, ["0", "1"]), {"0": None, "1": None})

    def test_sigkill_reclaims_gpu_lease_and_multi_gpu_avoids_partial_lock_deadlock(self):
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        pool = pool_mod.GpuPool(["0", "1"], pool_dir)

        # Hold GPU 1 in another process and verify requesting 2 GPUs releases GPU 0 immediately.
        with subprocess.Popen(
            [
                sys.executable, "-c",
                "import fcntl, pathlib, sys, time; "
                "p = pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True); "
                "h = p.open('a+'); fcntl.flock(h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); "
                "h.write('{\"thread\":\"ext\",\"pid\":1}\\n'); h.flush(); print('HELD', flush=True); time.sleep(30)",
                str(pool_dir / "gpu-1.lock"),
            ],
            stdout=subprocess.PIPE, text=True,
        ) as holder:
            try:
                self.assertEqual(holder.stdout.readline().strip(), "HELD")
                # Requesting 2 GPUs from [0,1] fails cleanly without leaking a lock on GPU 0.
                self.assertIsNone(pool.try_acquire(2, {"thread": "t_multi"}))
                self.assertIsNone(pool_mod.pool_status(pool_dir, ["0", "1"])["0"])
                self.assertIsNotNone(pool_mod.pool_status(pool_dir, ["0", "1"])["1"])

                # SIGKILL releases GPU 1 immediately -> acquiring 2 GPUs now succeeds.
                os.kill(holder.pid, signal.SIGKILL)
                holder.wait(timeout=5)
            finally:
                if holder.poll() is None:
                    holder.kill()
                    holder.wait(timeout=5)

        lease = pool.try_acquire(2, {"thread": "t_multi"})
        self.assertIsNotNone(lease)
        self.assertEqual(sorted(lease.gpus), ["0", "1"])
        lease.release()
        self.assertEqual(pool_mod.pool_status(pool_dir, ["0", "1"]), {"0": None, "1": None})

    def test_stepback_skips_gpu_lease_and_gpu_wait_timeout_and_stop_wakeup(self):
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        pool = pool_mod.GpuPool(["0"], pool_dir)
        t = self.make_thread("t_sb")
        for _ in range(4):
            self.set_state(t)
            self.ok("done", "--home", str(t), "principle", "Completed work cycle toward goal.")

        # Hold the ONLY GPU in the pool while cycle 5 (stepback) runs: stepback MUST NOT block!
        held = pool.try_acquire(1, {"thread": "other_worker", "cycle": 1})
        self.assertIsNotNone(held)
        try:
            sb_agent = self.env_dir / "sb_agent.py"
            sb_agent.write_text(textwrap.dedent("""\
                import os, pathlib, subprocess, sys
                assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", repr(os.environ.get("CUDA_VISIBLE_DEVICES"))
                pathlib.Path("STATE.md").write_text(
                    "# State\\n\\n## Big picture\\nStepped back.\\n\\n## Next\\nStep 6.\\n\\n"
                    "## Waiting on the researcher\\nNothing.\\n"
                )
                subprocess.run([sys.executable, sys.argv[1], "done", "stepback", "Re-read charter without GPU."],
                               check=True, capture_output=True)
            """), encoding="utf-8")
            out = self.ok(
                "run", "--home", str(t), "--gpu", "pool", "--gpu-pool", "0", "--gpu-wait", "0.3",
                "--pause", "0", "--max-cycles", "1", "--", sys.executable, str(sb_agent), str(LOOM_SCRIPT),
            )
            self.assertIn("cycle 5 closed (stepback)", out)

            # Now cycle 6 is a `work` cycle -> with GPU 0 still held and --gpu-wait 0.25, times out cleanly.
            code_to, out_to = self.run_loom(
                "run", "--home", str(t), "--gpu", "pool", "--gpu-pool", "0", "--gpu-wait", "0.25",
                "--pause", "0", "--max-cycles", "1", "--", "true",
            )
            self.assertEqual(code_to, 2, out_to)
            self.assertIn("timed out", out_to)

            # And `loom stop` wakes a waiting thread cleanly within ~1s.
            def write_stop_soon():
                time.sleep(0.2)
                self.ok("stop", str(t))

            stopper = threading.Thread(target=write_stop_soon)
            stopper.start()
            t0 = time.monotonic()
            code_stop, out_stop = self.run_loom(
                "run", "--home", str(t), "--gpu", "pool", "--gpu-pool", "0",
                "--pause", "0", "--max-cycles", "1", "--", "true",
            )
            elapsed = time.monotonic() - t0
            stopper.join(timeout=3)
            self.assertEqual(code_stop, 0, out_stop)
            self.assertIn(".loom/STOP is present", out_stop)
            self.assertLess(elapsed, 3.0)
        finally:
            held.release()

    def test_portfolio_up_skips_max_parallel_dry_run_watch_json_and_status_pool(self):
        ws = self.root / "ws"
        ws.mkdir()
        t_run1 = self.make_thread("ws/a_run1")
        t_run2 = self.make_thread("ws/b_run2")
        t_unsealed = self.make_thread("ws/c_unsealed", seal=False)
        t_finished = self.make_thread("ws/d_finished")
        self.set_state(t_finished, next_step="None.")
        self.ok("done", "--home", str(t_finished), "finished", "Met all charter Done when criteria.")
        t_waiting = self.make_thread("ws/e_waiting")
        self.set_state(t_waiting, asks="Need dataset path?")
        self.ok("done", "--home", str(t_waiting), "waiting", "Blocked on dataset path question.")

        # Dry-run with --max-parallel 1 launches at most 1 and reports exact skip reasons.
        dry = self.ok(
            "up", str(ws), "--dry-run", "--max-parallel", "1", "--gpu-pool", "0,1",
            "--", sys.executable, "-c", "pass",
        )
        self.assertIn("a_run1: would start", dry)
        self.assertIn("b_run2: skipped (max-parallel 1 reached)", dry)
        self.assertIn("c_unsealed: skipped (CHARTER.md is not sealed)", dry)
        self.assertIn("d_finished: skipped (already finished)", dry)
        self.assertIn("e_waiting: skipped (waiting on researcher)", dry)
        self.assertIn("Portfolio: would start 1, skipped 4, failed 0.", dry)

        # Hold a GPU lease and inspect via `loom status` and `loom watch --once` / `--json`.
        pool = pool_mod.GpuPool(["0", "1"], Path(os.environ["LOOM_GPU_POOL_DIR"]))
        lease = pool.try_acquire(1, {"thread": "a_run1", "cycle": 3})
        self.assertIsNotNone(lease)
        try:
            os.environ["LOOM_GPU_POOL"] = "0,1"
            status_out = self.ok("status", "--home", str(t_run1))
            self.assertIn("Pool   0:a_run1, 1:free", status_out)

            watch_txt = self.ok("watch", "--once", str(ws))
            self.assertIn("Loom watch", watch_txt)
            self.assertIn("a_run1", watch_txt)
            self.assertIn("FINISHED", watch_txt)
            self.assertIn("WAITING", watch_txt)
            self.assertIn("GPU pool: GPU 0: a_run1 (c3) | GPU 1: free", watch_txt)

            watch_json = json.loads(self.ok("watch", "--once", "--json", str(ws)))
            self.assertEqual(len(watch_json["threads"]), 5)
            self.assertEqual(watch_json["gpu_pool"]["0"]["thread"], "a_run1")
            self.assertIsNone(watch_json["gpu_pool"]["1"])
        finally:
            lease.release()

    def test_gpu_id_rejects_dot_and_watch_continuous_exits_and_handles_sigterm(self):
        self.assertFalse(pool_mod._valid_gpu_id("."))
        with self.assertRaises(pool_mod.PoolError):
            pool_mod.parse_gpu_spec("auto:.")

        # `loom watch` without --once on an idle thread prints snapshot and exits 0 cleanly.
        t = self.make_thread("t_watch_idle")
        res_idle = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "watch", "--interval", "0.1", str(t)],
            capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(res_idle.returncode, 0, res_idle.stdout + res_idle.stderr)
        self.assertIn("t_watch_idle", res_idle.stdout)

        # While a thread lock is held, continuous `loom watch` stays alive and exits 0 on SIGTERM.
        lock = loom.ThreadLock(loom.Thread(str(t)))
        lock.acquire({"pid": os.getpid(), "agent": "claude", "cycle": 1, "gpu": ""})
        try:
            proc = subprocess.Popen(
                [sys.executable, str(LOOM_SCRIPT), "watch", "--interval", "0.2", str(t)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                assert proc.stdout is not None
                ready, _, _ = select.select([proc.stdout], [], [], 10.0)
                self.assertTrue(ready, "watch did not emit its first frame within 10s")
                first_line = proc.stdout.readline()
                self.assertIn("Loom watch", first_line)
                self.assertIsNone(proc.poll(), "watch should stay alive while thread is running")
                proc.terminate()
                rc = proc.wait(timeout=5)
                self.assertEqual(rc, 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        stream.close()
        finally:
            lock.release()


class TestGpuPoolLockHardening(LoomTestBase):

    def _pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def test_c3_gpu_dedup_pool_lock_non_inheritable_fds_torn_reads_and_cache(self):
        # 1. Deduplicate explicit GPU IDs preserving order.
        self.assertEqual(pool_mod.parse_gpu_spec("0,0"), "0")
        self.assertEqual(pool_mod.parse_gpu_spec("1,0,1"), "1,0")
        self.assertEqual(pool_mod.parse_gpu_spec(["2", 0, "2"]), "2,0")

        # 2. pool.lock prevents multi-GPU pool:2 livelock on 3 GPUs across concurrent contenders.
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        pool = pool_mod.GpuPool(["0", "1", "2"], pool_dir)
        for _ in range(12):
            barrier = threading.Barrier(2)
            leases: list = [None, None]

            def contender(slot: int):
                barrier.wait()
                leases[slot] = pool.try_acquire(2, {"thread": f"t{slot}"})

            th0 = threading.Thread(target=contender, args=(0,))
            th1 = threading.Thread(target=contender, args=(1,))
            th0.start()
            th1.start()
            th0.join(timeout=5)
            th1.join(timeout=5)
            try:
                winners = [l for l in leases if l is not None]
                self.assertEqual(len(winners), 1, f"expected exactly 1 winner without livelock, got {leases}")
                self.assertEqual(len(winners[0].gpus), 2)
            finally:
                for l in leases:
                    if l is not None:
                        l.release()
        self.assertTrue((pool_dir / "pool.lock").is_file())

        # 3. Lockfile FDs are non-inheritable and updates avoid torn empty reads.
        t = self.make_thread("t_lock_fd")
        tlock = loom.ThreadLock(loom.Thread(str(t)))
        tlock.acquire({"pid": os.getpid(), "agent": "long-agent-name-" + "x" * 120, "cycle": 1})
        lease = pool.try_acquire(1, {"thread": "t_lock_fd", "cycle": 1, "extra": "y" * 120})
        self.assertIsNotNone(lease)
        try:
            self.assertFalse(os.get_inheritable(tlock._handle.fileno()))
            self.assertFalse(os.get_inheritable(lease._handles[0].fileno()))
            with agents_mod._open_lockfile(self.env_dir / "cd.lock") as h_cd:
                self.assertFalse(os.get_inheritable(h_cd.fileno()))

            stop_reading = threading.Event()
            torn_reads: list[str] = []

            def reader():
                while not stop_reading.is_set():
                    d1 = loom._read_lock_json(tlock.path)
                    if not d1 or "cycle" not in d1:
                        torn_reads.append(f"run.lock:{d1!r}")
                    d2 = pool_mod._read_json(pool_dir / f"gpu-{lease.gpus[0]}.lock")
                    if not d2 or "gpu" not in d2:
                        torn_reads.append(f"gpu.lock:{d2!r}")

            rth = threading.Thread(target=reader)
            rth.start()
            try:
                for i in range(60):
                    pad = "z" * 160 if i % 2 == 0 else "a"
                    tlock.update({"pid": os.getpid(), "agent": pad, "cycle": i})
                    lease.update({"thread": pad, "cycle": i})
            finally:
                stop_reading.set()
                rth.join(timeout=5)
            self.assertEqual(torn_reads, [], f"saw torn lockfile reads: {torn_reads[:5]}")
        finally:
            lease.release()
            tlock.release()

        # 4. GpuPool.acquire caches gpus_info_fn() during wait loops instead of storming nvidia-smi.
        held = pool.try_acquire(3, {"thread": "busy"})
        self.assertIsNotNone(held)
        probes = {"count": 0}

        def count_gpus():
            probes["count"] += 1
            return [{"index": str(i), "busy": 0, "used": 0, "total": 24 * 2 ** 30} for i in range(3)]

        try:
            with self.assertRaises(pool_mod.PoolError):
                pool.acquire(1, {"thread": "waiter"}, gpus_info_fn=count_gpus, wait_timeout=0.45, poll_interval=0.06)
            self.assertEqual(probes["count"], 1, f"expected cached GPU probe, got {probes['count']} calls")
        finally:
            held.release()


class TestStaticGpuLeaseUnification(LoomTestBase):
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


class TestLiveCooldownAndElapsedVisibility(LoomTestBase):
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


class TestHistory(LoomOpsTestBase):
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

        code5, _out5, err5 = self.run_loom("history", "--home", str(t), "--last", "-5")
        self.assertEqual(code5, 2)
        self.assertIn("--last must be >= 0", err5)

        with self.assertRaises(loom._ops.OpsError):
            loom._ops.cmd_history(argparse.Namespace(home=str(t), last=True, json=False), loom)
        with self.assertRaises(loom._ops.OpsError):
            loom._ops.cmd_rollback(argparse.Namespace(home=str(t), cycle=True, dry_run=True), loom)

        for bad_float in ("inf", "-inf", "nan", float("inf"), float("-inf"), float("nan"), -1.5, True, False):
            self.assertIsNone(loom._ops._as_float(bad_float), f"expected None for {bad_float!r}")
        self.assertEqual(loom._ops._as_float("2.5"), 2.5)
        self.assertEqual(loom._ops._as_float(0), 0.0)
        # Malformed string "inf" / "nan" duration_s in cycles.jsonl is ignored cleanly by history & report.
        cyc_file = t / ".loom" / "cycles.jsonl"
        recs = [json.loads(ln) for ln in cyc_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        recs[0]["duration_s"] = "inf"
        recs[1]["duration_s"] = "nan"
        cyc_file.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        hist_inf = self.ok("history", "--home", str(t), "--last", "0")
        self.assertNotIn("[inf", hist_inf)
        self.assertNotIn("[nan", hist_inf)
        rep_inf = json.loads(self.ok("report", str(t), "--json"))
        self.assertEqual(rep_inf["threads"][0]["total_cycle_seconds"], 0.0)


class TestRollback(LoomOpsTestBase):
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

        # Symlink directory attack: replace pkg/ with symlink to outside_dir; must refuse upfront
        # on both --dry-run and execute without deleting post-N files.
        shutil.rmtree(t / "pkg")
        (t / "pkg").symlink_to(outside_dir)
        (t / "keep_on_abort.py").write_text("x = 1\n", encoding="utf-8")
        for extra_args in (("--dry-run",), ()):
            code, _out, err = self.run_loom("rollback", "--home", str(t), "1", *extra_args)
            self.assertEqual(code, 2)
            self.assertIn("symlink directory", err)
            self.assertTrue((t / "keep_on_abort.py").is_file())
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

        # 3d. Symbolic ref (non-hex SHA) refused before git cat-file
        cycles_path = t / ".loom" / "cycles.jsonl"
        recs = [json.loads(line) for line in cycles_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        recs[0]["commit"] = "HEAD"
        cycles_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        code, _out, err = self.run_loom("rollback", "--home", str(t), "1")
        self.assertEqual(code, 2)
        self.assertIn("invalid commit SHA", err)

        # 3e. Commit with zero entries under thread_prefix refused
        recs[0]["commit"] = root_sha
        cycles_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        code, _out, err = self.run_loom("rollback", "--home", str(t), "1")
        self.assertEqual(code, 2)
        self.assertIn("zero entries", err)
        self.assertTrue((t / "x.py").is_file())


class TestReport(LoomOpsTestBase):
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


class TestDoctor(LoomOpsTestBase):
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


class TestPortfolioWalkthrough(LoomOpsTestBase):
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


class TestGpuBusyAndStopLockParity(LoomTestBase):

    def test_gpu_pool_skips_externally_busy_and_high_vram_gpus(self):
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        pool = loom._pool.GpuPool(["0", "1", "2"], pool_dir)
        gpus_info = [
            {"index": "0", "busy": 92, "used": 4 * 2 ** 30, "total": 24 * 2 ** 30},   # high util
            {"index": "1", "busy": 5, "used": 22 * 2 ** 30, "total": 24 * 2 ** 30},   # >85% VRAM
            {"index": "2", "busy": 3, "used": 1 * 2 ** 30, "total": 24 * 2 ** 30},    # idle
        ]
        # Only GPU 2 is eligible when external util/VRAM checks are active.
        lease = pool.try_acquire(1, {"thread": "t_ext"}, gpus_info=gpus_info)
        self.assertIsNotNone(lease)
        self.assertEqual(lease.gpus, ["2"])
        # Requesting a 2nd GPU fails while GPUs 0 and 1 are externally saturated.
        self.assertIsNone(pool.try_acquire(1, {"thread": "t_ext2"}, gpus_info=gpus_info))
        lease.release()

        # LOOM_GPU_IGNORE_UTIL=1 overrides external utilization filtering when needed.
        os.environ["LOOM_GPU_IGNORE_UTIL"] = "1"
        lease_all = pool.try_acquire(3, {"thread": "t_override"}, gpus_info=gpus_info)
        self.assertIsNotNone(lease_all)
        self.assertEqual(sorted(lease_all.gpus), ["0", "1", "2"])
        lease_all.release()

    def test_concurrent_stop_after_lock_acquire_is_never_swallowed(self):
        t = self.make_thread("t_stop_race")
        thread = loom.Thread(str(t))
        stop_file = thread.store / "STOP"

        # 1. A pre-existing stale STOP written BEFORE run starts IS cleared cleanly.
        loom.atomic_write(stop_file, "stale stop\n")
        ran_marker = t / "scratch" / "ran.txt"
        code_stale, _ = self.run_loom(
            "run", "--home", str(t), "--pause", "0", "--max-cycles", "1", "--",
            sys.executable, "-c",
            f"import pathlib; pathlib.Path({str(ran_marker)!r}).write_text('ran', encoding='utf-8')",
        )
        self.assertEqual(code_stale, 1)  # script ran (did not close cycle)
        self.assertTrue(ran_marker.is_file())
        self.assertFalse(stop_file.exists())

        # 2. A fresh `loom stop` written right AFTER ThreadLock.acquire() MUST NOT be deleted!
        ran_marker.unlink()
        real_acquire = loom.ThreadLock.acquire

        def acquire_then_concurrent_stop(lock_self, meta):
            real_acquire(lock_self, meta)
            # Simulate `loom stop` firing immediately after lock acquisition!
            loom.atomic_write(stop_file, "fresh concurrent stop\n")

        with mock.patch.object(loom.ThreadLock, "acquire", acquire_then_concurrent_stop):
            code_fresh, out_fresh = self.run_loom(
                "run", "--home", str(t), "--pause", "0", "--max-cycles", "5", "--",
                sys.executable, "-c",
                f"import pathlib; pathlib.Path({str(ran_marker)!r}).write_text('should-not-run', encoding='utf-8')",
            )
        self.assertEqual(code_fresh, 0, out_fresh)
        self.assertIn(".loom/STOP is present", out_fresh)
        self.assertFalse(ran_marker.exists())
        self.assertTrue(stop_file.exists())


class TestAnswer(LoomOpsTestBase):
    def test_answer_unblocks_waiting_thread_for_loom_up_and_preserves_custom_sections(self):
        os.environ["LOOM_NOW"] = "2026-12-13T10:00:00Z"
        t = self.make_thread("t_wait")
        custom_state = (
            "# State\n\n"
            "Custom preamble line.\n\n"
            "## Big picture\n"
            "Baseline reaches 81.2%.\n\n"
            "## Experiment Notes\n"
            "- Seed 0: 81.2%\n\n"
            "## Next\n"
            "Sweep learning rate on dev split.\n\n"
            "## Waiting on the researcher\n"
            "Should we prefer lr=1e-4 or lr=3e-4?\n"
        )
        (t / "STATE.md").write_text(custom_state, encoding="utf-8")
        self.ok("done", "--home", str(t), "waiting", "Blocked on researcher lr choice.")

        # Verify loom up, watch, and report show WAITING BEFORE answer
        dry_before = self.ok("up", str(t), "--dry-run", "--", "true")
        self.assertIn("skipped (waiting on researcher)", dry_before)
        watch_before = json.loads(self.ok("watch", "--once", "--json", str(t)))
        self.assertEqual(watch_before["threads"][0]["state"], "WAITING")
        rep_before = json.loads(self.ok("report", str(t), "--json"))
        self.assertEqual(rep_before["threads"][0]["status"], "waiting")
        self.assertEqual(rep_before["summary"]["threads_waiting"], 1)

        # Record hashes of files that answer MUST NOT modify
        charter_before = (t / "CHARTER.md").read_bytes()
        toml_before = (t / "loom.toml").read_bytes()
        snap_before = (t / ".loom" / "snapshot.json").read_bytes()
        cycles_before = (t / ".loom" / "cycles.jsonl").read_bytes()
        prev_next = loom.next_step(loom.Thread(str(t)))

        # Seed a stale failed last_run.json to confirm answer clears it
        (t / ".loom" / "last_run.json").write_text(
            json.dumps({
                "ts": "2026-12-13T10:01:00Z",
                "exit_code": 1,
                "reason": "previous failure",
                "cycles_closed": 0,
                "attempts": 1,
                "last_cycle_n": 1,
                "agent": "claude",
                "elapsed_seconds": 1.0,
            }) + "\n",
            encoding="utf-8",
        )

        out = self.ok("answer", "--home", str(t), "Use lr=1e-4 with cosine warmup.")
        self.assertIn("Answered t_wait", out)

        # Sealed files, snapshot, and cycles ledger untouched
        self.assertEqual((t / "CHARTER.md").read_bytes(), charter_before)
        self.assertEqual((t / "loom.toml").read_bytes(), toml_before)
        self.assertEqual((t / ".loom" / "snapshot.json").read_bytes(), snap_before)
        self.assertEqual((t / ".loom" / "cycles.jsonl").read_bytes(), cycles_before)
        self.assertEqual(loom.Thread(str(t)).seal(), "sealed")
        self.assertFalse((t / ".loom" / "last_run.json").exists())

        # STATE.md updated cleanly, custom section & preamble preserved
        new_state = (t / "STATE.md").read_text(encoding="utf-8")
        self.assertIn("Custom preamble line.", new_state)
        self.assertIn("## Experiment Notes", new_state)
        self.assertIn("- Seed 0: 81.2%", new_state)
        secs = loom.sections(new_state)
        self.assertIn("Baseline reaches 81.2%.", secs["big picture"])
        self.assertIn("- Researcher decision (2026-12-13): Use lr=1e-4 with cosine warmup.", secs["big picture"])
        self.assertEqual(secs["waiting on the researcher"], "Nothing.")
        self.assertNotEqual(loom.next_step(loom.Thread(str(t))), prev_next)

        # loom up, watch, and report now immediately show the thread unblocked (IDLE)!
        dry_after = self.ok("up", str(t), "--dry-run", "--", "true")
        self.assertIn("would start", dry_after)
        watch_after = json.loads(self.ok("watch", "--once", "--json", str(t)))
        self.assertEqual(watch_after["threads"][0]["state"], "IDLE")
        self.assertEqual(watch_after["counts"]["waiting"], 0)
        rep_after = json.loads(self.ok("report", str(t), "--json"))
        self.assertEqual(rep_after["threads"][0]["status"], "idle")
        self.assertEqual(rep_after["summary"]["threads_waiting"], 0)

        # Updating only ## Next (even while keeping a non-blank note under Waiting) also unblocks WAITING.
        t_next = self.make_thread("t_wait_next_only")
        self.set_state(t_next, big="Waiting.", next_step="Old blocked step.", asks="Pending question?")
        self.ok("done", "--home", str(t_next), "waiting", "Blocked pending question.")
        self.assertEqual(json.loads(self.ok("report", str(t_next), "--json"))["threads"][0]["status"], "waiting")
        self.set_state(t_next, big="Waiting.", next_step="New unblocked step.", asks="Pending question?")
        self.assertEqual(json.loads(self.ok("report", str(t_next), "--json"))["threads"][0]["status"], "idle")
        self.assertEqual(json.loads(self.ok("watch", "--once", "--json", str(t_next)))["threads"][0]["state"], "IDLE")

    def test_answer_explicit_next_collision_and_heading_injection_defense(self):
        os.environ["LOOM_NOW"] = "2026-12-13T11:00:00Z"
        t = self.make_thread("t_inj")
        self.set_state(t, big="Initial.", next_step="Run ablation A.", asks="Approve?")
        self.ok("done", "--home", str(t), "waiting", "Waiting for approval on ablation A.")
        prev_hash = loom.next_step(loom.Thread(str(t)))

        # Passing identical --next still strictly advances next_step hash via ` (answered)`
        self.ok(
            "answer", "--home", str(t),
            "--next", "Run ablation A.",
            "Approved.\n## Next\nInjected heading\n## Evil\nBad",
        )
        secs = loom.sections((t / "STATE.md").read_text(encoding="utf-8"))
        self.assertNotIn("evil", secs)
        self.assertEqual(secs["next"], "Run ablation A. (answered)")
        self.assertNotEqual(loom.next_step(loom.Thread(str(t))), prev_hash)
        self.assertIn("Approved. ## Next Injected heading ## Evil Bad", secs["big picture"])

        # Passing --next starting with `## ` cannot inject a bogus heading
        self.ok("answer", "--home", str(t), "--next", "## Fake Section\nDo real work", "Use option B.")
        secs2 = loom.sections((t / "STATE.md").read_text(encoding="utf-8"))
        self.assertNotIn("fake section", secs2)
        self.assertTrue(secs2["next"].startswith("- ## Fake Section"))

    def test_answer_warns_when_over_state_lines_budget_and_refusals(self):
        cfg = "[budget]\nstate_lines = 10\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"
        t = self.make_thread("t_guard", config_text=cfg)
        long_big = "\n".join(f"- fact {i}" for i in range(10))
        self.set_state(t, big=long_big, next_step="Next step.", asks="Question?")

        # Over-budget STATE.md still records decision and prints warning
        out = self.ok("answer", "--home", str(t), "Keep running with seed 7.")
        self.assertIn("Warning: STATE.md is", out)
        self.assertIn("Keep running with seed 7.", (t / "STATE.md").read_text(encoding="utf-8"))

        # Blank message refused
        for bad_msg in ("", "   ", "Nothing."):
            code, _out, err = self.run_loom("answer", "--home", str(t), bad_msg)
            self.assertEqual(code, 2)
            self.assertIn("must not be blank", err)

        # Blank --next refused
        code, _out, err = self.run_loom("answer", "--home", str(t), "--next", "  ", "Valid decision.")
        self.assertEqual(code, 2)
        self.assertIn("--next must not be blank", err)

        # Running thread refused
        lock = loom.ThreadLock(loom.Thread(str(t)))
        lock.acquire({"pid": os.getpid(), "agent": "claude"})
        try:
            code, _out, err = self.run_loom("answer", "--home", str(t), "Decision while running.")
            self.assertEqual(code, 2)
            self.assertIn("already running", err)
        finally:
            lock.release()

        # Symlinked STATE.md refused
        outside = self.env_dir / "outside_state.md"
        outside.write_text("DO_NOT_OVERWRITE\n", encoding="utf-8")
        (t / "STATE.md").unlink()
        (t / "STATE.md").symlink_to(outside)
        code, _out, err = self.run_loom("answer", "--home", str(t), "Should not write through symlink.")
        self.assertEqual(code, 2)
        self.assertIn("symlink", err)
        self.assertEqual(outside.read_text(encoding="utf-8"), "DO_NOT_OVERWRITE\n")
        (t / "STATE.md").unlink()

        # Missing STATE.md refused
        code, _out, err = self.run_loom("answer", "--home", str(t), "Decision with missing STATE.")
        self.assertEqual(code, 2)
        self.assertIn("missing or empty", err)

        # Unsealed & changed seal refused
        t_unsealed = self.make_thread("t_unsealed", seal=False)
        code, _out, err = self.run_loom("answer", "--home", str(t_unsealed), "Cannot answer unsealed.")
        self.assertEqual(code, 2)
        self.assertIn("unsealed", err)

        (t / "STATE.md").write_text(STATE_TPL.format(big="Ok.", next="Next.", asks="Nothing."), encoding="utf-8")
        (t / "CHARTER.md").write_text("tampered\n", encoding="utf-8")
        code, _out, err = self.run_loom("answer", "--home", str(t), "Cannot answer tampered seal.")
        self.assertEqual(code, 2)
        self.assertIn("changed", err)


class TestEnrichedReportAndHistory(LoomOpsTestBase):
    def test_report_timing_multi_gpu_seconds_failed_status_and_csv_order(self):
        # Thread 1: multi-GPU + single-GPU + CPU cycles + invalid duration tolerance
        t1 = self.make_thread("t_timed")
        for rec in (
            {
                "n": 1, "ts": "2026-12-13T01:00:00Z", "kind": "principle",
                "note": "Single GPU cycle.", "disk": 40, "next": "n1",
                "agent": "claude", "duration_s": 10.0, "gpu": "0",
            },
            {
                "n": 2, "ts": "2026-12-13T01:01:00Z", "kind": "principle",
                "note": "Dual GPU cycle.", "disk": 40, "next": "n2",
                "agent": "claude", "duration_s": 20.0, "gpu": "0,1",
            },
            {
                "n": 3, "ts": "2026-12-13T01:02:00Z", "kind": "stepback",
                "note": "Zero GPU stepback.", "disk": 40, "next": "n3",
                "agent": "codex", "duration_s": 30.0,
            },
            {
                "n": 4, "ts": "2026-12-13T01:03:00Z", "kind": "detail",
                "note": "Malformed telemetry.", "disk": 40, "next": "n4",
                "duration_s": "nan", "gpu": "pool:1",
            },
        ):
            loom.append_jsonl(t1 / ".loom" / "cycles.jsonl", rec)

        # Thread 2: failed last_run.json (no cycles closed after failure)
        t2 = self.make_thread("t_failed")
        (t2 / ".loom" / "last_run.json").write_text(
            json.dumps({
                "ts": "2026-12-13T01:05:00Z",
                "exit_code": 1,
                "reason": "agent ended three times without closing a cycle",
                "cycles_closed": 0,
                "attempts": 3,
                "last_cycle_n": 0,
                "agent": "claude",
                "elapsed_seconds": 12.4,
            }) + "\n",
            encoding="utf-8",
        )

        # Verify loom report --json
        jdata = json.loads(self.ok("report", str(self.root), "--json"))
        by_name = {r["thread"]: r for r in jdata["threads"]}

        r1 = by_name["t_timed"]
        self.assertEqual(r1["status"], "idle")
        self.assertIsNone(r1["last_exit_code"])
        self.assertEqual(r1["last_stop_reason"], "")
        self.assertEqual(r1["total_cycle_seconds"], 60.0)
        self.assertEqual(r1["median_cycle_seconds"], 20.0)
        self.assertEqual(r1["total_gpu_seconds"], 50.0)  # 10*1 + 20*2

        r2 = by_name["t_failed"]
        self.assertEqual(r2["status"], "failed")
        self.assertEqual(r2["last_exit_code"], 1)
        self.assertIn("ended three times", r2["last_stop_reason"])
        self.assertEqual(r2["total_cycle_seconds"], 0.0)
        self.assertIsNone(r2["median_cycle_seconds"])
        self.assertEqual(r2["total_gpu_seconds"], 0.0)

        summary = jdata["summary"]
        self.assertEqual(summary["threads_failed"], 1)
        self.assertEqual(summary["total_gpu_seconds"], 50.0)

        # Verify CSV appends v0.6 columns strictly after "error" (no existing column shift)
        csv_text = self.ok("report", str(self.root), "--csv")
        reader = csv.DictReader(io.StringIO(csv_text))
        err_idx = reader.fieldnames.index("error")
        self.assertEqual(
            reader.fieldnames[err_idx + 1 : err_idx + 6],
            [
                "last_exit_code",
                "last_stop_reason",
                "total_cycle_seconds",
                "median_cycle_seconds",
                "total_gpu_seconds",
            ],
        )
        self.assertEqual(reader.fieldnames[0], "thread")
        csv_by_name = {row["thread"]: row for row in reader}
        self.assertEqual(csv_by_name["t_failed"]["status"], "failed")
        self.assertEqual(csv_by_name["t_failed"]["last_exit_code"], "1")
        self.assertEqual(csv_by_name["t_failed"]["median_cycle_seconds"], "")
        self.assertEqual(csv_by_name["t_timed"]["total_gpu_seconds"], "50.0")

        # Verify table footer includes failed count and GPU-s
        table_text = self.ok("report", str(self.root))
        self.assertIn("1 failed", table_text)
        self.assertIn("50.0 GPU-s", table_text)

        # Verify history renders [duration] and gpu:<id> cleanly
        hist_out = self.ok("history", "--home", str(t1), "--last", "0")
        lines = [ln for ln in hist_out.splitlines() if ln.strip()]
        self.assertIn("[10s]", lines[0])
        self.assertIn("gpu:0", lines[0])
        self.assertIn("[20s]", lines[1])
        self.assertIn("gpu:0,1", lines[1])
        self.assertIn("[30s]", lines[2])
        self.assertNotIn("gpu:", lines[2])
        self.assertNotIn("nan", lines[3])

        # Verify fractional duration formatting (e.g. 12.5s)
        loom.append_jsonl(t1 / ".loom" / "cycles.jsonl", {
            "n": 5, "ts": "2026-12-13T01:04:00Z", "kind": "principle",
            "note": "Fractional timing.", "disk": 40, "next": "n5",
            "duration_s": 12.5, "gpu": "1",
        })
        last_line = self.ok("log", "--home", str(t1), "--last", "1")
        self.assertIn("[12.5s]", last_line)
        self.assertIn("gpu:1", last_line)

    def test_live_run_failure_answer_clear_and_live_gpu_duration_telemetry(self):
        t = self.make_thread("t_live")
        # 1. Failing loom run writes real .loom/last_run.json -> loom report flags status="failed"
        rc, _out, _err = self.run_loom(
            "run", "--home", str(t), "--max-cycles", "1", "--pause", "0", "--",
            sys.executable, "-c", "import sys; sys.exit(1)",
        )
        self.assertEqual(rc, 1)
        rep1 = json.loads(self.ok("report", str(t), "--json"))
        self.assertEqual(rep1["threads"][0]["status"], "failed")
        self.assertEqual(rep1["threads"][0]["last_exit_code"], 1)
        self.assertEqual(rep1["summary"]["threads_failed"], 1)

        # 2. loom answer clears failed last_run.json and returns thread to idle
        self.ok("answer", "--home", str(t), "Retry with fixed script.")
        rep2 = json.loads(self.ok("report", str(t), "--json"))
        self.assertEqual(rep2["threads"][0]["status"], "idle")
        self.assertIsNone(rep2["threads"][0]["last_exit_code"])
        self.assertEqual(rep2["summary"]["threads_failed"], 0)

        # 3. Live loom run on 2 static GPUs records real duration_s + gpu="0,1" into cycles.jsonl
        agent = self.env_dir / "live_agent.py"
        agent.write_text(
            "import pathlib, subprocess, sys, time\n"
            "loom_py = sys.argv[1]\n"
            "time.sleep(0.05)\n"
            "pathlib.Path('exp.py').write_text('x = 1\\n', encoding='utf-8')\n"
            "pathlib.Path('STATE.md').write_text(\n"
            "    '# State\\n\\n## Big picture\\nRan live.\\n\\n## Next\\nNext live step.\\n\\n"
            "## Waiting on the researcher\\nNothing.\\n', encoding='utf-8')\n"
            "res = subprocess.run([sys.executable, loom_py, 'done', 'principle', 'Completed live timed cycle.'])\n"
            "sys.exit(res.returncode)\n",
            encoding="utf-8",
        )
        self.ok(
            "run", "--home", str(t), "--gpu", "0,1", "--max-cycles", "1", "--pause", "0", "--",
            sys.executable, str(agent), str(SCRIPTS / "loom.py"),
        )
        cycles = loom.Thread(str(t)).cycles()
        self.assertEqual(len(cycles), 1)
        dur = cycles[0]["duration_s"]
        self.assertGreater(dur, 0.0)
        self.assertEqual(cycles[0]["gpu"], "0,1")

        rep3 = json.loads(self.ok("report", str(t), "--json"))
        row3 = rep3["threads"][0]
        self.assertAlmostEqual(row3["total_cycle_seconds"], round(dur, 3), places=3)
        self.assertAlmostEqual(row3["median_cycle_seconds"], round(dur, 3), places=3)
        self.assertAlmostEqual(row3["total_gpu_seconds"], round(2.0 * dur, 3), places=3)
        self.assertAlmostEqual(rep3["summary"]["total_gpu_seconds"], round(2.0 * dur, 3), places=3)

        hist3 = self.ok("history", "--home", str(t))
        self.assertIn("gpu:0,1", hist3)
        self.assertRegex(hist3, r"\[\d+(?:\.\d)?s\]")


class TestDoctorDualHooksAndDocs(LoomOpsTestBase):
    def test_doctor_reports_both_claude_and_antigravity_hooks(self):
        t = self.make_thread("t_doc")
        code, stdout, stderr = self.run_loom("doctor", str(t), "--json")
        self.assertEqual(code, 0, stderr)
        data = json.loads(stdout)
        self.assertTrue(data["ok"])
        by_name = {c["name"]: c for c in data["checks"]}
        self.assertIn("claude_hooks", by_name)
        self.assertIn("antigravity_hooks", by_name)
        self.assertEqual(by_name["claude_hooks"]["status"], "warn")
        self.assertEqual(by_name["antigravity_hooks"]["status"], "warn")

        # Install Antigravity & Claude project hooks via real CLI and verify doctor flips both to ok
        self.ok("hooks", "install", "--client", "antigravity", "--scope", "project", "--home", str(t))
        agy_path = t / ".agents" / "hooks.json"
        self.assertTrue(agy_path.is_file())
        data2 = json.loads(self.ok("doctor", str(t), "--json"))
        by_name2 = {c["name"]: c for c in data2["checks"]}
        self.assertEqual(by_name2["antigravity_hooks"]["status"], "ok")
        self.assertEqual(by_name2["antigravity_hooks"]["project"], ["PreToolUse", "Stop"])
        self.assertEqual(by_name2["claude_hooks"]["status"], "warn")

        self.ok("hooks", "install", "--client", "claude", "--scope", "project", "--home", str(t))
        data3 = json.loads(self.ok("doctor", str(t), "--json"))
        by_name3 = {c["name"]: c for c in data3["checks"]}
        self.assertEqual(by_name3["claude_hooks"]["status"], "ok")
        self.assertEqual(by_name3["antigravity_hooks"]["status"], "ok")

        # Respect "enabled": false in Antigravity hooks.json -> back to warn
        cfg = json.loads(agy_path.read_text(encoding="utf-8"))
        cfg["loom"]["enabled"] = False
        agy_path.write_text(json.dumps(cfg) + "\n", encoding="utf-8")
        data4 = json.loads(self.ok("doctor", str(t), "--json"))
        by_name4 = {c["name"]: c for c in data4["checks"]}
        self.assertEqual(by_name4["antigravity_hooks"]["status"], "warn")

    def test_plugin_manifest_version_and_readme_invariants(self):
        plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        parts = tuple(int(p) for p in plugin["version"].split("."))
        self.assertGreaterEqual(parts, (0, 6, 0))

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("# Loom: One Researcher, Ten Agent Research Threads\n", readme)
        for fig in (
            "assets/loom-hero.png",
            "assets/fig-problem.png",
            "assets/fig-goal.png",
            "assets/fig-budget.png",
            "assets/fig-resources.png",
            "assets/fig-loop.png",
        ):
            self.assertIn(fig, readme)


class TestUpRestartVisibility(LoomTestBase):

    def test_loom_up_surfaces_restarting_after_exit_note_on_dry_run_and_launch(self):
        ws = self.root / "ws_restart"
        ws.mkdir()
        t_failed = self.make_thread("ws_restart/t_failed")
        t_clean = self.make_thread("ws_restart/t_clean")

        # Cause a real exit-1 failure on t_failed so last_run.json records exit_code = 1.
        code, _ = self.run_loom(
            "run", "--home", str(t_failed), "--pause", "0", "--max-cycles", "1",
            "--", sys.executable, "-c", "pass",
        )
        self.assertEqual(code, 1)

        closer = self.env_dir / "up_restart_closer.py"
        closer.write_text(
            textwrap.dedent("""\
                import pathlib, subprocess, sys
                pathlib.Path("STATE.md").write_text(
                    "# State\\n\\n## Big picture\\nRecovered.\\n\\n## Next\\nNone.\\n\\n"
                    "## Waiting on the researcher\\nNothing.\\n", encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, sys.argv[1], "done", "finished", "Recovered and finished cleanly."],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )

        dry_out = self.ok(
            "up", str(ws), "--dry-run", "--pause", "0", "--max-cycles", "1",
            "--", sys.executable, str(closer), str(LOOM_SCRIPT),
        )
        self.assertIn("t_failed: would start", dry_out)
        self.assertIn("(restarting after exit 1)", dry_out)
        for line in dry_out.splitlines():
            if line.startswith("t_clean:"):
                self.assertNotIn("restarting after exit", line)

        up_out = self.ok(
            "up", str(ws), "--pause", "0", "--max-cycles", "1",
            "--", sys.executable, str(closer), str(LOOM_SCRIPT),
        )
        self.assertIn("(restarting after exit 1)", up_out)
        self.assertIn("Portfolio: started 2, skipped 0, failed 0.", up_out)

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if all(
                len(loom.Thread(str(f)).cycles()) == 1 and loom.running_info(loom.Thread(str(f))) is None
                for f in (t_failed, t_clean)
            ):
                break
            time.sleep(0.05)
        for f in (t_failed, t_clean):
            self.assertEqual(len(loom.Thread(str(f)).cycles()), 1)
            self.assertIsNone(loom.running_info(loom.Thread(str(f))))


class TestTokenTelemetryReportAndHistory(LoomOpsTestBase):
    def test_report_token_columns_csv_order_coercion_and_summary_footer(self):
        t1 = self.make_thread("t_tok")
        for rec in (
            {
                "n": 1, "ts": "2026-12-13T01:00:00Z", "kind": "principle",
                "note": "API cycle 1.", "disk": 40, "next": "n1",
                "agent": "deepseek", "duration_s": 5.0, "gpu": "0",
                "tokens_in": 1200, "tokens_out": 350,
            },
            {
                "n": 2, "ts": "2026-12-13T01:01:00Z", "kind": "detail",
                "note": "API cycle 2 with string int and zero.", "disk": 40, "next": "n2",
                "agent": "anthropic", "tokens_in": "800", "tokens_out": 0,
            },
            {
                "n": 3, "ts": "2026-12-13T01:02:00Z", "kind": "stepback",
                "note": "Malformed token values ignored.", "disk": 40, "next": "n3",
                "tokens_in": True, "tokens_out": -50,
            },
            {
                "n": 4, "ts": "2026-12-13T01:03:00Z", "kind": "detail",
                "note": "More malformed values ignored.", "disk": 40, "next": "n4",
                "tokens_in": 12.5, "tokens_out": "not-int",
            },
        ):
            loom.append_jsonl(t1 / ".loom" / "cycles.jsonl", rec)

        t2 = self.make_thread("t_notok")
        loom.append_jsonl(t2 / ".loom" / "cycles.jsonl", {
            "n": 1, "ts": "2026-12-13T01:00:00Z", "kind": "principle",
            "note": "Legacy CLI cycle without tokens.", "disk": 40, "next": "m1",
        })

        # JSON report
        jdata = json.loads(self.ok("report", str(self.root), "--json"))
        by_name = {r["thread"]: r for r in jdata["threads"]}
        self.assertEqual(by_name["t_tok"]["total_tokens_in"], 2000)
        self.assertEqual(by_name["t_tok"]["total_tokens_out"], 350)
        self.assertEqual(by_name["t_notok"]["total_tokens_in"], 0)
        self.assertEqual(by_name["t_notok"]["total_tokens_out"], 0)
        self.assertEqual(jdata["summary"]["total_tokens_in"], 2000)
        self.assertEqual(jdata["summary"]["total_tokens_out"], 350)

        # CSV column order: total_tokens_in, total_tokens_out appended strictly at end
        csv_text = self.ok("report", str(self.root), "--csv")
        reader = csv.DictReader(io.StringIO(csv_text))
        self.assertEqual(reader.fieldnames[-2:], ["total_tokens_in", "total_tokens_out"])
        self.assertEqual(reader.fieldnames[-3], "total_gpu_seconds")
        self.assertEqual(reader.fieldnames[0], "thread")
        csv_by_name = {r["thread"]: r for r in reader}
        self.assertEqual(csv_by_name["t_tok"]["total_tokens_in"], "2000")
        self.assertEqual(csv_by_name["t_tok"]["total_tokens_out"], "350")
        self.assertEqual(csv_by_name["t_notok"]["total_tokens_in"], "0")
        self.assertEqual(csv_by_name["t_notok"]["total_tokens_out"], "0")

        # Text footer prints token totals when > 0, and omits cleanly when 0
        table_with = self.ok("report", str(self.root))
        self.assertIn("2000/350 tokens (in/out)", table_with)
        table_zero = self.ok("report", str(t2))
        self.assertNotIn("tokens (in/out)", table_zero)

    def test_report_corrupt_thread_includes_zero_token_columns(self):
        t_bad = self.make_thread("t_corrupt")
        (t_bad / "loom.toml").write_text("bad = [toml\n", encoding="utf-8")
        code, stdout, _err = self.run_loom("report", str(t_bad), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertEqual(data["threads"][0]["status"], "error")
        self.assertEqual(data["threads"][0]["total_tokens_in"], 0)
        self.assertEqual(data["threads"][0]["total_tokens_out"], 0)
        self.assertEqual(data["summary"]["total_tokens_in"], 0)
        self.assertEqual(data["summary"]["total_tokens_out"], 0)

    def test_history_and_log_format_tok_tag_cleanly(self):
        t = self.make_thread("t_hist")
        for rec in (
            {
                "n": 1, "ts": "2026-12-13T02:00:00Z", "kind": "principle",
                "note": "Both tokens present.", "disk": 40, "next": "a1",
                "agent": "deepseek", "duration_s": 4.2, "gpu": "0",
                "tokens_in": 1500, "tokens_out": 420,
            },
            {
                "n": 2, "ts": "2026-12-13T02:01:00Z", "kind": "detail",
                "note": "Only tokens_in present.", "disk": 40, "next": "a2",
                "tokens_in": 500,
            },
            {
                "n": 3, "ts": "2026-12-13T02:02:00Z", "kind": "detail",
                "note": "Only tokens_out present.", "disk": 40, "next": "a3",
                "tokens_out": 77,
            },
            {
                "n": 4, "ts": "2026-12-13T02:03:00Z", "kind": "stepback",
                "note": "Invalid or missing tokens.", "disk": 40, "next": "a4",
                "tokens_in": False, "tokens_out": -1,
            },
        ):
            loom.append_jsonl(t / ".loom" / "cycles.jsonl", rec)

        out = self.ok("history", "--home", str(t), "--last", "0")
        log_out = self.ok("log", "--home", str(t), "--last", "0")
        self.assertEqual(out, log_out)
        lines = [ln for ln in out.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 4)
        self.assertIn("tok:1500/420", lines[0])
        self.assertIn("[4.2s]", lines[0])
        self.assertIn("gpu:0", lines[0])
        self.assertIn("tok:500/0", lines[1])
        self.assertIn("tok:0/77", lines[2])
        self.assertNotIn("tok:", lines[3])


class TestDoctorUserAliasesAndDocsSync(LoomOpsTestBase):
    def test_doctor_user_aliases_lists_sorted_names_without_leaking_secrets(self):
        t = self.make_thread("t_doc")

        # Absent agents.toml -> aliases == []
        data_missing = json.loads(self.ok("doctor", str(t), "--json"))
        ua_missing = {c["name"]: c for c in data_missing["checks"]}["user_aliases"]
        self.assertEqual(ua_missing["status"], "ok")
        self.assertEqual(ua_missing["aliases"], [])

        # Valid agents.toml with secret api_key -> sorted aliases listed, zero secret leaks
        agents_file = Path(os.environ["LOOM_AGENTS_FILE"])
        agents_file.write_text(
            '[zeta]\napi_base = "https://example.invalid/v1"\n'
            'model = "m-z"\napi_key = "sk-zeta-secret-99999"\n\n'
            '[alpha]\ncmd = "echo alpha"\n',
            encoding="utf-8",
        )
        jout = self.ok("doctor", str(t), "--json")
        tout = self.ok("doctor", str(t))
        for secret_frag in ("sk-zeta-secret-99999", "sk-zeta"):
            self.assertNotIn(secret_frag, jout)
            self.assertNotIn(secret_frag, tout)
        ua_ok = {c["name"]: c for c in json.loads(jout)["checks"]}["user_aliases"]
        self.assertEqual(ua_ok["status"], "ok")
        self.assertEqual(ua_ok["aliases"], ["alpha", "zeta"])
        self.assertIn("alpha, zeta", ua_ok["detail"])

        # Corrupt agents.toml -> fail and aliases == []
        agents_file.write_text('api_key = "sk-broken-42\n', encoding="utf-8")
        code, jerr, _stderr = self.run_loom("doctor", str(t), "--json")
        self.assertEqual(code, 1)
        self.assertNotIn("sk-broken-42", jerr)
        ua_bad = {c["name"]: c for c in json.loads(jerr)["checks"]}["user_aliases"]
        self.assertEqual(ua_bad["status"], "fail")
        self.assertEqual(ua_bad["aliases"], [])

    def test_plugin_manifest_070_and_readme_invariants(self):
        plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        parts = tuple(int(p) for p in plugin["version"].split("."))
        self.assertGreaterEqual(parts, (0, 7, 0))

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("# Loom: One Researcher, Ten Agent Research Threads\n", readme)
        for fig in (
            "assets/loom-hero.png",
            "assets/fig-problem.png",
            "assets/fig-goal.png",
            "assets/fig-budget.png",
            "assets/fig-resources.png",
            "assets/fig-loop.png",
        ):
            self.assertIn(fig, readme)
        self.assertIn("loom run --dry-run", readme)
        self.assertIn("--mode accept-edits", readme)


class TestDoctorStaleHookWarnings(LoomOpsTestBase):
    def test_doctor_warns_on_stale_claude_and_antigravity_hooks(self):
        t = self.make_thread("t_stale")

        # 1. Healthy installs -> both ok with stale == []
        self.ok("hooks", "install", "--client", "claude", "--scope", "project", "--home", str(t))
        self.ok("hooks", "install", "--client", "antigravity", "--scope", "project", "--home", str(t))
        with mock.patch("subprocess.run", side_effect=AssertionError("doctor must not spawn subprocesses")):
            j_ok = json.loads(self.ok("doctor", str(t), "--json"))
        by_ok = {c["name"]: c for c in j_ok["checks"]}
        self.assertEqual(by_ok["claude_hooks"]["status"], "ok")
        self.assertEqual(by_ok["claude_hooks"]["stale"], [])
        self.assertEqual(by_ok["antigravity_hooks"]["status"], "ok")
        self.assertEqual(by_ok["antigravity_hooks"]["stale"], [])

        # 2. Point Claude project hook at missing script -> status == "warn", stale populated
        missing_claude = str(self.env_dir / "gone_claude" / "skills" / "loom" / "scripts" / "hooks.py")
        hooks_mod.install_claude_hooks(t / ".claude" / "settings.json", script_path=Path(missing_claude))

        # 3. Point Antigravity user hook at missing script while project hook is healthy -> STILL warns!
        missing_agy = str(self.env_dir / "gone_agy" / "skills" / "loom" / "scripts" / "hooks.py")
        user_agy = Path(os.environ["HOME"]) / ".gemini" / "config" / "hooks.json"
        hooks_mod.install_antigravity_hooks(user_agy, script_path=Path(missing_agy))

        with mock.patch("subprocess.run", side_effect=AssertionError("doctor must not spawn subprocesses")):
            code, jout, stderr = self.run_loom("doctor", str(t), "--json")
            text_out = self.ok("doctor", str(t))
        self.assertEqual(code, 0, stderr)  # warn, never fail
        data = json.loads(jout)
        self.assertTrue(data["ok"])
        by_name = {c["name"]: c for c in data["checks"]}

        ch = by_name["claude_hooks"]
        self.assertEqual(ch["status"], "warn")
        self.assertEqual(ch["stale"], [missing_claude])
        self.assertIn("stale hook script missing on disk", ch["detail"])
        self.assertIn("loom hooks install", ch["detail"])

        ah = by_name["antigravity_hooks"]
        self.assertEqual(ah["status"], "warn")
        self.assertEqual(ah["stale"], [missing_agy])
        self.assertIn("stale hook script missing on disk", ah["detail"])
        self.assertIn("loom hooks install --client antigravity", ah["detail"])

        self.assertIn("stale hook script missing on disk", text_out)

        # 4. Relative Antigravity script path (resolved from hooks.json parent dir) is healthy,
        # while an unclosed-quote malformed Loom hook command MUST be flagged as stale (never ok).
        rel_dir = self.env_dir / "rel_agy" / ".agents"
        (rel_dir / "scripts").mkdir(parents=True)
        (rel_dir / "scripts" / "hooks.py").write_text("# stub\n", encoding="utf-8")
        rel_hooks = rel_dir / "hooks.json"
        rel_hooks.write_text(json.dumps({
            "loom": {
                "PreToolUse": [{"matcher": "Write", "hooks": [{"type": "command", "command": "python3 ./scripts/hooks.py --client antigravity pre-tool-use"}]}],
                "Stop": [{"type": "command", "command": "python3 ./scripts/hooks.py --client antigravity stop"}],
            }
        }), encoding="utf-8")
        self.assertEqual(
            hooks_mod.hooks_health(rel_hooks, client="antigravity"),
            {"events": ["PreToolUse", "Stop"], "missing_scripts": []},
        )

        bad_quote_hooks = self.env_dir / "bad_quote_hooks.json"
        bad_quote_hooks.write_text(json.dumps({
            "loom": {
                "PreToolUse": [{"matcher": "Write", "hooks": [{"type": "command", "command": "python3 '/nonexistent/hooks.py pre-tool-use"}]}],
                "Stop": [{"type": "command", "command": "python3 '/nonexistent/hooks.py stop"}],
            }
        }), encoding="utf-8")
        bad_res = hooks_mod.hooks_health(bad_quote_hooks, client="antigravity")
        self.assertEqual(bad_res["events"], ["PreToolUse", "Stop"])
        self.assertTrue(len(bad_res["missing_scripts"]) >= 1)


class TestV08ManifestAndDocs(LoomOpsTestBase):
    def test_plugin_manifest_080_and_readme_invariants(self):
        plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        parts = tuple(int(p) for p in plugin["version"].split("."))
        self.assertGreaterEqual(parts, (0, 8, 0))

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("# Loom: One Researcher, Ten Agent Research Threads\n", readme)
        for fig in (
            "assets/loom-hero.png",
            "assets/fig-problem.png",
            "assets/fig-goal.png",
            "assets/fig-budget.png",
            "assets/fig-resources.png",
            "assets/fig-loop.png",
        ):
            self.assertIn(fig, readme)
        self.assertIn("loom check --verify", readme)

        arch = (REPO_ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
        self.assertIn("hooks_health", arch)
        self.assertIn("loom check --verify", arch)
        self.assertIn("edit_file", arch)

        skill = (REPO_ROOT / "skills" / "loom" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("loom check --verify", skill)


class TestStatusJson(LoomTestBase):
    def test_status_json_outside_and_inside_thread(self):
        # 1. Outside any thread (plain directory).
        plain = self.root / "plain_dir"
        plain.mkdir()
        (plain / "scratch").mkdir()
        (plain / "scratch" / "blob.bin").write_bytes(b"0" * 2048)
        code_out, out_out = self.run_loom("status", "--home", str(plain), "--json")
        self.assertEqual(code_out, 0, out_out)
        d_out = json.loads(out_out)
        self.assertEqual(
            set(d_out.keys()),
            {"root", "has_thread", "disk", "thread", "gpus", "pool", "cpu", "agents", "cooldowns", "largest_folders"},
        )
        self.assertEqual(Path(d_out["root"]).resolve(), plain.resolve())
        self.assertFalse(d_out["has_thread"])
        self.assertIsNone(d_out["thread"])
        self.assertEqual(d_out["disk"]["used_pct"], 40)
        self.assertEqual(d_out["disk"]["free_bytes"], 500 * 2 ** 30)
        self.assertEqual(d_out["disk"]["status"], "fine")
        self.assertIsInstance(d_out["agents"], list)
        self.assertIn("cores", d_out["cpu"])
        self.assertTrue(any(f["name"] == "scratch" and f["scratch"] is True for f in d_out["largest_folders"]))

        # 2. Inside a thread with thread_gb > 0, mocked GPUs, active pool lease, and cooldown.
        cfg = (
            "[resources]\ndisk_clean_at = 35\ndisk_stop_at = 90\n"
            "thread_gb = 1\ngpu_pool = \"0,1\"\n"
        )
        t = self.make_thread("t_stat", config_text=cfg)
        (t / "scratch" / "tmp.bin").write_bytes(b"x" * 4096)
        (t / "data").mkdir(exist_ok=True)
        (t / "data" / "ds.bin").write_bytes(b"y" * 1024)

        loom.gpus = lambda: [{"index": "0", "busy": 15, "used": 1024 * 2 ** 20, "total": 24576 * 2 ** 20}]
        pool_dir = pool_mod.default_pool_dir(t)
        lease = pool_mod.acquire_static(["0"], pool_dir, {"thread": "t_stat", "pid": os.getpid(), "cycle": 1})
        try:
            agents_mod.record_cooldown("openai", seconds=120.0, reason="HTTP 429")
            code_in, out_in = self.run_loom("status", "--home", str(t), "--json")
        finally:
            lease.release()

        self.assertEqual(code_in, 0, out_in)
        d_in = json.loads(out_in)
        self.assertTrue(d_in["has_thread"])
        self.assertEqual(d_in["disk"]["status"], "clean up first")
        self.assertEqual(d_in["disk"]["clean_at"], 35)
        self.assertEqual(d_in["disk"]["stop_at"], 90)
        self.assertIsNotNone(d_in["thread"])
        self.assertEqual(d_in["thread"]["limit_gb"], 1.0)
        self.assertEqual(d_in["thread"]["status"], "fine")
        self.assertGreater(d_in["thread"]["bytes"], 4096)
        self.assertEqual(len(d_in["gpus"]), 1)
        self.assertEqual(d_in["gpus"][0]["index"], "0")
        self.assertIn("0", d_in["pool"])
        self.assertEqual(d_in["pool"]["0"]["mode"], "static")
        self.assertIsNone(d_in["pool"]["1"])
        self.assertIn("openai", d_in["cooldowns"])
        names = {f["name"]: f for f in d_in["largest_folders"]}
        self.assertIn("scratch", names)
        self.assertTrue(names["scratch"]["scratch"])
        self.assertIn("data", names)
        self.assertFalse(names["data"]["scratch"])

        # 3. Inside a thread with thread_gb = 0 -> thread is None (zero quota overhead).
        t0 = self.make_thread("t_stat0", config_text=self.limits + "thread_gb = 0\n")
        code_0, out_0 = self.run_loom("status", "--home", str(t0), "--json")
        self.assertEqual(code_0, 0, out_0)
        self.assertIsNone(json.loads(out_0)["thread"])

        # 4. Nonexistent --home raises clean LoomError (exit 2), never raw FileNotFoundError traceback.
        missing = self.root / "does_not_exist_status"
        res_missing = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "status", "--home", str(missing), "--json"],
            capture_output=True, text=True,
        )
        self.assertEqual(res_missing.returncode, 2)
        self.assertIn("folder not found", res_missing.stderr)


class TestDoctorCodexHooks(LoomOpsTestBase):
    def test_doctor_codex_hooks_uninstalled_healthy_and_stale(self):
        t = self.make_thread("t_codex")

        # 1. Uninstalled -> warn with actionable install hint, exit 0
        with mock.patch("subprocess.run", side_effect=AssertionError("doctor must not spawn subprocesses")):
            j0 = json.loads(self.ok("doctor", str(t), "--json"))
        self.assertTrue(j0["ok"])
        by0 = {c["name"]: c for c in j0["checks"]}
        self.assertIn("claude_hooks", by0)
        self.assertIn("codex_hooks", by0)
        self.assertIn("antigravity_hooks", by0)
        cx0 = by0["codex_hooks"]
        self.assertEqual(cx0["status"], "warn")
        self.assertEqual(cx0["project"], [])
        self.assertEqual(cx0["user"], [])
        self.assertEqual(cx0["stale"], [])
        self.assertIn("loom hooks install --client codex", cx0["detail"])

        # 2. Healthy project install via real CLI -> ok, stale == []
        self.ok("hooks", "install", "--client", "codex", "--scope", "project", "--home", str(t))
        proj_codex = t / ".codex" / "hooks.json"
        self.assertTrue(proj_codex.is_file())
        with mock.patch("subprocess.run", side_effect=AssertionError("doctor must not spawn subprocesses")):
            j1 = json.loads(self.ok("doctor", str(t), "--json"))
        cx1 = {c["name"]: c for c in j1["checks"]}["codex_hooks"]
        self.assertEqual(cx1["status"], "ok")
        self.assertEqual(cx1["project"], ["PreToolUse", "Stop", "SessionStart"])
        self.assertEqual(cx1["stale"], [])

        # 3. Stale script via CODEX_HOME user hooks -> warn + stale populated (even while project hook is healthy!)
        custom_codex_home = self.env_dir / "codex_home"
        os.environ["CODEX_HOME"] = str(custom_codex_home)
        missing_script = str(self.env_dir / "deleted_codex" / "skills" / "loom" / "scripts" / "hooks.py")
        hooks_mod.install_codex_hooks(custom_codex_home / "hooks.json", script_path=Path(missing_script))

        with mock.patch("subprocess.run", side_effect=AssertionError("doctor must not spawn subprocesses")):
            code, j2_raw, stderr = self.run_loom("doctor", str(t), "--json")
            text_out = self.ok("doctor", str(t))
        self.assertEqual(code, 0, stderr)
        j2 = json.loads(j2_raw)
        self.assertTrue(j2["ok"])
        cx2 = {c["name"]: c for c in j2["checks"]}["codex_hooks"]
        self.assertEqual(cx2["status"], "warn")
        self.assertEqual(cx2["stale"], [missing_script])
        self.assertIn("stale hook script missing on disk", cx2["detail"])
        self.assertIn("loom hooks install --client codex", cx2["detail"])
        self.assertIn("codex_hooks", text_out)


class TestV09ManifestAndDocs(LoomOpsTestBase):
    def test_plugin_manifest_090_and_readme_invariants(self):
        plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        parts = tuple(int(p) for p in plugin["version"].split("."))
        self.assertGreaterEqual(parts, (0, 9, 0))

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("# Loom: One Researcher, Ten Agent Research Threads\n", readme)
        for fig in (
            "assets/loom-hero.png",
            "assets/fig-problem.png",
            "assets/fig-goal.png",
            "assets/fig-budget.png",
            "assets/fig-resources.png",
            "assets/fig-loop.png",
        ):
            self.assertIn(fig, readme)
        self.assertIn("--client codex", readme)
        self.assertIn("loom check --verify --json", readme)
        self.assertIn("loom status --json", readme)

        arch = (REPO_ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
        self.assertIn("Triple-Client", arch)
        self.assertIn("apply_patch", arch)
        self.assertIn("loom check --json", arch)
        self.assertIn("loom status --json", arch)
        self.assertIn("line-range `read_file`", arch)

        skill = (REPO_ROOT / "skills" / "loom" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("--client codex", skill)


class TestCiWorkflow(LoomTestBase):
    def test_ci_workflow_has_linux_macos_matrix_and_hygiene_job(self):
        ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_path.is_file())
        text = ci_path.read_text(encoding="utf-8")
        for needle in (
            "hygiene:",
            "test:",
            "ubuntu-latest",
            "macos-latest",
            '"3.11"',
            '"3.12"',
            '"3.13"',
            "py_compile",
            "feature_version=(3, 11)",
            "stdlib_module_names",
            "bash -n install.sh examples/*/run.sh",
            "# Loom: One Researcher, Ten Agent Research Threads",
            "./examples/thread/run.sh",
            "./examples/portfolio/run.sh",
        ):
            self.assertIn(needle, text, f"missing expected CI check: {needle}")
        self.assertNotIn("examples/claims", text)
        # Ensure zero tabs in YAML and zero trailing whitespace.
        self.assertNotIn("\t", text)
        for lineno, line in enumerate(text.splitlines(), 1):
            self.assertEqual(line, line.rstrip(" "), f"ci.yml:{lineno} has trailing spaces")


class TestV10ManifestAndDocs(unittest.TestCase):
    def test_plugin_manifest_is_1_0_0(self):
        plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        semver = tuple(int(p) for p in plugin["version"].split("."))
        self.assertGreaterEqual(semver, (1, 0, 0))

    def test_readme_exact_title_all_six_figures_and_v10_highlights(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("# Loom: One Researcher, Ten Agent Research Threads\n", readme)
        for fig in (
            "assets/loom-hero.png",
            "assets/fig-problem.png",
            "assets/fig-goal.png",
            "assets/fig-budget.png",
            "assets/fig-resources.png",
            "assets/fig-loop.png",
        ):
            self.assertIn(fig, readme)
            self.assertTrue((REPO_ROOT / fig).is_file(), f"missing figure asset: {fig}")
        self.assertIn("validates `loom.toml`", readme)
        self.assertIn("Linux or macOS", readme)
        # Keep README principle-first and free of internal implementation jargon (documented in ARCHITECTURE.md).
        for jargon in ("hooks.check_shell_command", "max_completion_tokens", "total_tokens_in", "line-range read_file"):
            self.assertNotIn(jargon, readme)

    def test_architecture_and_skill_sync_v10(self):
        arch = (REPO_ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
        self.assertIn("typo", arch)
        self.assertIn("max_completion_tokens", arch)
        self.assertIn("reset --hard", arch)
        self.assertIn("hooks.check_shell_command", arch)
        self.assertIn("total_tokens_in", arch)

        skill = (REPO_ROOT / "skills" / "loom" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("typos", skill)
        self.assertIn("destructive `git`", skill)


class TestStopForcePidSafety(LoomTestBase):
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


class TestCorruptThreadPortfolioIsolation(LoomTestBase):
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


class TestGpuParsingAndPoolHardening(LoomTestBase):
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

        # Reserved keywords and spec prefixes MUST be rejected in parse_gpu_pool_list.
        for bad_id in ("auto", "none", "pool", "pool:2", "auto:0"):
            with self.assertRaises(pool_mod.PoolError, msg=f"gpu_pool must reject {bad_id!r}"):
                pool_mod.parse_gpu_pool_list(bad_id)


class TestOpsAndPoolHardening(LoomOpsTestBase):

    def test_rollback_hardening_dry_run_parity_and_literal_pathspec(self):
        repo = self.root / "rb_repo"
        repo.mkdir()
        self.init_git_repo(repo)
        auto_cfg = "[cycle]\nauto_commit = true\n" + self.limits
        t = self.make_thread("t_rb", parent=repo, config_text=auto_cfg)

        # 1. File with glob metacharacters (`[a].py`) commits & rolls back cleanly with :(literal).
        (t / "[a].py").write_text("v = 1\n", encoding="utf-8")
        (t / "STATE.md").write_text(STATE_TPL.format(big="v1", next="Step 2.", asks="Nothing."), encoding="utf-8")
        self.ok("done", "--home", str(t), "principle", "Added literal bracket filename.")

        (t / "[a].py").write_text("v = 2\n", encoding="utf-8")
        (t / "STATE.md").write_text(STATE_TPL.format(big="v2", next="Step 3.", asks="Nothing."), encoding="utf-8")
        self.ok("done", "--home", str(t), "detail", "Modified bracket filename.")

        # 2. Dry-run parity: dirty git index refuses BOTH --dry-run and real rollback.
        (repo / "staged_other.txt").write_text("staged\n", encoding="utf-8")
        _git(repo, "add", "staged_other.txt")
        rc_dry, _, err_dry = self.run_loom("rollback", "--home", str(t), "1", "--dry-run")
        self.assertEqual(rc_dry, 2)
        self.assertIn("staged changes", err_dry)
        _git(repo, "reset", "-q", "--", "staged_other.txt")
        (repo / "staged_other.txt").unlink()

        self.ok("rollback", "--home", str(t), "1")
        self.assertEqual((t / "[a].py").read_text(encoding="utf-8"), "v = 1\n")

        # 3. Git commit containing symlink pointing to CHARTER.md or lexical parent escape is refused.
        (t / "bad_link").symlink_to(f"../{t.name}/[a].py")
        _git(repo, "add", f"{t.name}/bad_link")
        _git(repo, "commit", "-m", "add lexical escape symlink")
        bad_sha = _git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
        loom.append_jsonl(t / ".loom" / "cycles.jsonl", {
            "n": len(loom.Thread(str(t)).cycles()) + 1,
            "ts": loom.now(), "kind": "detail", "note": "Crafted bad symlink.",
            "disk": 40, "next": "abc", "commit": bad_sha,
        })
        bad_n = len(loom.Thread(str(t)).cycles())
        rc_sym, _, err_sym = self.run_loom("rollback", "--home", str(t), str(bad_n), "--dry-run")
        self.assertEqual(rc_sym, 2)
        self.assertIn("escaping symlink", err_sym)

        (t / "bad_link").unlink()
        (t / "prot_link").symlink_to("CHARTER.md")
        _git(repo, "add", f"{t.name}/bad_link", f"{t.name}/prot_link")
        _git(repo, "commit", "-m", "add protected target symlink")
        prot_sha = _git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
        loom.append_jsonl(t / ".loom" / "cycles.jsonl", {
            "n": len(loom.Thread(str(t)).cycles()) + 1,
            "ts": loom.now(), "kind": "detail", "note": "Crafted protected symlink.",
            "disk": 40, "next": "def", "commit": prot_sha,
        })
        prot_n = len(loom.Thread(str(t)).cycles())
        rc_prot, _, err_prot = self.run_loom("rollback", "--home", str(t), str(prot_n), "--dry-run")
        self.assertEqual(rc_prot, 2)
        self.assertIn("protected file", err_prot)

        # 4. Absolute symlink and ../../ escaping symlink in git commit are both refused,
        # while child-thread entries inside a commit are skipped safely.
        (t / "prot_link").unlink()
        (t / "abs_link").symlink_to("/etc/passwd")
        _git(repo, "add", f"{t.name}/prot_link", f"{t.name}/abs_link")
        _git(repo, "commit", "-m", "add absolute symlink")
        abs_sha = _git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
        loom.append_jsonl(t / ".loom" / "cycles.jsonl", {
            "n": len(loom.Thread(str(t)).cycles()) + 1,
            "ts": loom.now(), "kind": "detail", "note": "Absolute symlink commit.",
            "disk": 40, "next": "abs", "commit": abs_sha,
        })
        rc_abs, _, err_abs = self.run_loom("rollback", "--home", str(t), str(len(loom.Thread(str(t)).cycles())), "--dry-run")
        self.assertEqual(rc_abs, 2)
        self.assertIn("absolute symlink", err_abs)

        (t / "abs_link").unlink()
        (t / "esc_link").symlink_to("../../../outside_escape.txt")
        _git(repo, "add", f"{t.name}/abs_link", f"{t.name}/esc_link")
        _git(repo, "commit", "-m", "add escaping relative symlink")
        esc_sha = _git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
        loom.append_jsonl(t / ".loom" / "cycles.jsonl", {
            "n": len(loom.Thread(str(t)).cycles()) + 1,
            "ts": loom.now(), "kind": "detail", "note": "Escaping symlink commit.",
            "disk": 40, "next": "esc", "commit": esc_sha,
        })
        rc_esc, _, err_esc = self.run_loom("rollback", "--home", str(t), str(len(loom.Thread(str(t)).cycles())), "--dry-run")
        self.assertEqual(rc_esc, 2)
        self.assertIn("escaping symlink", err_esc)

        # 5. Lexically in-thread relative symlink chaining through an existing in-thread symlink
        # pointing outside MUST still be refused by the resolved containment check.
        (t / "esc_link").unlink()
        outside_dir = self.env_dir / "outside_rb_escape"
        outside_dir.mkdir()
        (outside_dir / "secret.txt").write_text("top-secret\n", encoding="utf-8")
        (t / "sub_link").symlink_to(outside_dir)
        (t / "escape_via_link").symlink_to("sub_link/secret.txt")
        _git(repo, "add", f"{t.name}/esc_link", f"{t.name}/escape_via_link")
        _git(repo, "commit", "-m", "add chained symlink escape")
        chain_sha = _git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
        loom.append_jsonl(t / ".loom" / "cycles.jsonl", {
            "n": len(loom.Thread(str(t)).cycles()) + 1,
            "ts": loom.now(), "kind": "detail", "note": "Chained symlink escape commit.",
            "disk": 40, "next": "chn", "commit": chain_sha,
        })
        rc_chain, _, err_chain = self.run_loom("rollback", "--home", str(t), str(len(loom.Thread(str(t)).cycles())), "--dry-run")
        self.assertEqual(rc_chain, 2, err_chain)
        self.assertIn("escaping symlink", err_chain)
        (t / "sub_link").unlink()
        (t / "escape_via_link").unlink()

        # Child-thread files committed in target tree are preserved/skipped during rollback.
        child = self.make_thread("nested_child", parent=t)
        (child / "sub.py").write_text("c = 1\n", encoding="utf-8")
        _git(repo, "add", f"{t.name}/escape_via_link", f"{t.name}/nested_child/CHARTER.md", f"{t.name}/nested_child/sub.py")
        _git(repo, "commit", "-m", "commit nested child thread")
        child_sha = _git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
        (child / "sub.py").write_text("c = 2\n", encoding="utf-8")
        loom.append_jsonl(t / ".loom" / "cycles.jsonl", {
            "n": len(loom.Thread(str(t)).cycles()) + 1,
            "ts": loom.now(), "kind": "detail", "note": "Child thread commit.",
            "disk": 40, "next": "cld", "commit": child_sha,
        })
        self.ok("rollback", "--home", str(t), str(len(loom.Thread(str(t)).cycles())))
        self.assertEqual((child / "sub.py").read_text(encoding="utf-8"), "c = 2\n")

    def test_answer_handles_utf8_bom_and_doctor_handles_unreadable_paths(self):
        t = self.make_thread("t_bom_ans")
        bom_state = "\ufeff## Big picture\nInitial BOM state.\n\n## Next\nWait.\n\n## Waiting on the researcher\nLr?\n"
        (t / "STATE.md").write_bytes(bom_state.encode("utf-8"))
        self.ok("answer", "--home", str(t), "Use lr=1e-4.")
        updated = (t / "STATE.md").read_text(encoding="utf-8")
        self.assertEqual(updated.count("## Big picture"), 1, updated)
        self.assertIn("Use lr=1e-4.", updated)

        # Doctor with unreadable explicit dir or agents file exits cleanly without traceback.
        if os.geteuid() != 0:
            locked = self.root / "locked_dir"
            locked.mkdir()
            bad_agents = locked / "agents.toml"
            bad_agents.write_text("", encoding="utf-8")
            os.chmod(locked, 0o000)
            try:
                os.environ["LOOM_AGENTS_FILE"] = str(bad_agents)
                rc, out, err = self.run_loom("doctor", str(locked), "--json")
                self.assertEqual(rc, 1, err)
                data = json.loads(out)
                by_name = {c["name"]: c for c in data["checks"]}
                self.assertEqual(by_name["user_aliases"]["status"], "fail")
            finally:
                os.chmod(locked, 0o700)

    def test_pool_corrupt_utf8_nofollow_and_invalid_args(self):
        pdir = self.env_dir / "pool_edge"
        pdir.mkdir()
        (pdir / "gpu-0.lock").write_bytes(b"\xff\xfe\xfd")
        self.assertEqual(pool_mod._read_json(pdir / "gpu-0.lock"), {})
        status = pool_mod.pool_status(pdir, ["0", "../escape"])
        self.assertEqual(list(status), ["0"])
        self.assertIsNone(status["0"])

        # Symlinked lockfile is refused by _open_lockfile (O_NOFOLLOW) and ignored by pool_status.
        outside = self.env_dir / "lock_target.txt"
        outside.write_text("KEEP", encoding="utf-8")
        (pdir / "gpu-1.lock").symlink_to(outside)
        if hasattr(os, "O_NOFOLLOW"):
            with self.assertRaises(OSError):
                pool_mod._open_lockfile(pdir / "gpu-1.lock")
        self.assertEqual(outside.read_text(encoding="utf-8"), "KEEP")
        self.assertIsNone(pool_mod.pool_status(pdir, ["1"])["1"])

        # Invalid GPU IDs, count < 1, NaN/Inf wait_timeout, and util/VRAM thresholds.
        self.assertFalse(pool_mod._valid_gpu_id(".."))
        self.assertFalse(pool_mod._valid_gpu_id("a..b"))
        pool = pool_mod.GpuPool(["0", "1", "2"], pdir)
        with self.assertRaises(pool_mod.PoolError):
            pool.try_acquire(0, {})
        with self.assertRaises(pool_mod.PoolError):
            pool.acquire(0, {})
        for bad_wait in (float("nan"), float("inf"), -1.0):
            with self.assertRaises(pool_mod.PoolError):
                pool.acquire(1, {}, wait_timeout=bad_wait)
        ordered = pool._ordered_candidates([
            {"index": "0", "busy": 80, "used": 0, "total": 100},    # excluded: busy >= 80
            {"index": "1", "busy": 5, "used": 86, "total": 100},    # excluded: VRAM > 85%
            {"index": "2", "busy": 5, "used": 50, "total": 100},    # eligible
        ])
        self.assertEqual(ordered, ["2"])


class TestInstallShContainment(LoomOpsTestBase):
    def _run_install(self, *args: str, env_override: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["HOME"] = str(self.fake_home)
        if env_override:
            env.update(env_override)
        return subprocess.run(
            ["bash", str(INSTALL_SH), *args],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
        )

    def test_install_sh_clean_install_dedup_and_refuses_self_destruction(self):
        # 1. Standard install + `all` at non-zero position + custom path + idempotent re-run.
        custom = self.env_dir / "custom_skills"
        proc = self._run_install("claude", "all", str(custom))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for expected in (
            self.fake_home / ".claude" / "skills" / "loom" / "scripts" / "loom.py",
            self.fake_home / ".agents" / "skills" / "loom" / "scripts" / "loom.py",
            self.fake_home / ".gemini" / "config" / "skills" / "loom" / "scripts" / "loom.py",
            self.fake_home / ".grok" / "skills" / "loom" / "scripts" / "loom.py",
            custom / "loom" / "scripts" / "loom.py",
        ):
            self.assertTrue(expected.is_file(), f"missing installed file: {expected}")
        # Ensure claude was installed once (deduplicated) and zero __pycache__ copied.
        self.assertEqual(proc.stdout.count("Loom installed for claude:"), 1, proc.stdout)
        self.assertEqual(list((custom / "loom").rglob("__pycache__")), [])

        # Idempotent re-install with --hooks creates zero __pycache__ in installed copy.
        proc2 = self._run_install("claude", "--hooks")
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        self.assertEqual(list((self.fake_home / ".claude" / "skills" / "loom").rglob("__pycache__")), [])

        # 2. Refuses self-destructive targets with exact guard messages (HOME="", HOME="/",
        #    symlink-to-/, skills == src_real, inside src_real, and ancestor of src_real).
        for bad_home in ("", "/"):
            res_bad_home = self._run_install("claude", env_override={"HOME": bad_home})
            self.assertNotEqual(res_bad_home.returncode, 0)
            self.assertIn("HOME must be set", res_bad_home.stderr)

        root_link = self.env_dir / "link_to_root"
        root_link.symlink_to("/")
        res_root_link = self._run_install(str(root_link))
        self.assertNotEqual(res_root_link.returncode, 0)
        self.assertIn("directly under /", res_root_link.stderr)

        res_slash = self._run_install("/")
        self.assertNotEqual(res_slash.returncode, 0)
        self.assertIn("unsafe install directory", res_slash.stderr)

        res_same = self._run_install(str(REPO_ROOT / "skills"))
        self.assertNotEqual(res_same.returncode, 0)
        self.assertIn("unsafe install target", res_same.stderr)

        res_inside = self._run_install(str(REPO_ROOT / "skills" / "loom" / "scripts"))
        self.assertNotEqual(res_inside.returncode, 0)
        self.assertIn("inside source directory", res_inside.stderr)

        # Ancestor check: temp repo rooted at `<env_dir>/loom` so `<env_dir>/loom` is an ancestor of `src_real`.
        anc_parent = self.env_dir / "anc_test"
        anc_repo = anc_parent / "loom"
        (anc_repo / "skills" / "loom" / "scripts").mkdir(parents=True)
        shutil.copy2(INSTALL_SH, anc_repo / "install.sh")
        (anc_repo / "skills" / "loom" / "scripts" / "loom.py").write_text("# stub\n", encoding="utf-8")
        res_anc = subprocess.run(
            ["bash", str(anc_repo / "install.sh"), str(anc_parent)],
            cwd=str(anc_parent), env={**os.environ, "HOME": str(self.fake_home)},
            capture_output=True, text=True,
        )
        self.assertNotEqual(res_anc.returncode, 0)
        self.assertIn("overwrite ancestor", res_anc.stderr)

        # Source files remain 100% intact!
        self.assertTrue((REPO_ROOT / "skills" / "loom" / "scripts" / "loom.py").is_file())


class TestRealWorldTorturePortfolioAndGitOps(LoomOpsTestBase):
    def _run_sub(self, *args: str, cwd: Path, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), *args],
            cwd=str(cwd), env=env, capture_output=True, text=True,
        )

    def _git(self, cwd: Path, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)

    def test_subdir_history_answer_and_rollback_deleting_cwd(self):
        repo = self.root / "sub_ops_repo"
        repo.mkdir()
        for gargs in (("init", "-q"), ("config", "user.name", "T"), ("config", "user.email", "t@local")):
            self.assertEqual(self._git(repo, *gargs).returncode, 0)
        t = self.make_thread(
            "t_sub_ops",
            parent=repo,
            config_text="[budget]\nfiles = 12\ndepth = 3\nstate_lines = 120\n"
                        "[cycle]\nauto_commit = true\n"
                        "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t / "base.py").write_text("v = 1\n", encoding="utf-8")
        self.set_state(t, next_step="Cycle 1 step.")
        self.assertEqual(self._run_sub("done", "principle", "Base commit before subdir exists.", cwd=t).returncode, 0)

        sub = t / "sub" / "deep"
        sub.mkdir(parents=True)
        (sub / "leaf.py").write_text("leaf = 1\n", encoding="utf-8")
        (t / "STATE.md").write_text(
            "# State\n\n## Big picture\nWaiting.\n\n## Next\nWait on decision.\n\n"
            "## Waiting on the researcher\nApprove leaf?\n",
            encoding="utf-8",
        )
        self.assertEqual(self._run_sub("done", "waiting", "Paused on leaf question from subdir.", cwd=sub).returncode, 0)

        # history & answer from nested sub/deep
        h_root = self._run_sub("history", "--json", cwd=t)
        h_sub = self._run_sub("history", "--json", cwd=sub)
        self.assertEqual(h_sub.returncode, 0, h_sub.stderr)
        self.assertEqual(h_sub.stdout, h_root.stdout)

        r_ans = self._run_sub("answer", "Approved from subdir.", cwd=sub)
        self.assertEqual(r_ans.returncode, 0, r_ans.stderr)
        self.assertIn("Approved from subdir.", (t / "STATE.md").read_text(encoding="utf-8"))

        # Rollback to cycle 1 WHILE cwd is sub/deep (which gets deleted by rollback + forward-committed!).
        r_rb = self._run_sub("rollback", "1", cwd=sub)
        self.assertEqual(r_rb.returncode, 0, r_rb.stderr)
        self.assertFalse(sub.exists())
        self.assertIn("Rolled back t_sub_ops to cycle 1", r_rb.stdout)

    def test_answer_preserves_fenced_headings_under_crlf_bom_and_no_eof_newline(self):
        t = self.make_thread("t_ans_fence")
        raw = (
            "\ufeff# State\r\n\r\n"
            "## Big picture   \r\n"
            "Summary before.\r\n"
            "```markdown\r\n"
            "## Next\r\n"
            "FAKE NEXT\r\n"
            "## Waiting on the researcher\r\n"
            "FAKE ASK\r\n"
            "```\r\n"
            "Summary after.\r\n\r\n"
            "## Next  \r\n"
            "Real step.\r\n\r\n"
            "## Waiting on the researcher  \r\n"
            "Which lr?\r\n\r\n"
            "## Notes\r\n"
            "~~~markdown\r\n"
            "## Next\r\n"
            "TILDE FAKE\r\n"
            "~~~"
        )
        (t / "STATE.md").write_bytes(raw.encode("utf-8"))
        rc, out, err = self.run_loom("answer", "--home", str(t), "Use lr=3e-4.")
        self.assertEqual(rc, 0, err)
        rewritten = (t / "STATE.md").read_text(encoding="utf-8")
        sec = loom.sections(rewritten)
        self.assertIn("Summary after.", sec["big picture"])
        self.assertIn("Use lr=3e-4.", sec["big picture"])
        self.assertIn("Real step.", sec["next"])
        self.assertIn("Use lr=3e-4.", sec["next"])
        self.assertEqual(sec["waiting on the researcher"], "Nothing.")
        self.assertIn("```markdown\n## Next\nFAKE NEXT\n## Waiting on the researcher\nFAKE ASK\n```", rewritten)
        self.assertIn("~~~markdown\n## Next\nTILDE FAKE\n~~~", rewritten)

    def test_monorepo_unborn_detached_staged_dirty_sibling_special_names_and_gitignore(self):
        repo = self.root / "mono_torture"
        repo.mkdir()
        for gargs in (("init", "-q"), ("config", "user.name", "T"), ("config", "user.email", "t@local")):
            self.assertEqual(self._git(repo, *gargs).returncode, 0)
        (repo / ".gitignore").write_text("build/\n*.cache\n", encoding="utf-8")

        cfg = "[budget]\nfiles = 12\ndepth = 3\nstate_lines = 120\n[cycle]\nauto_commit = true\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"
        ta = self.make_thread("thread [a]", parent=repo, config_text=cfg)
        tb = self.make_thread("thread a", parent=repo, config_text=cfg)

        # 1. 0-commit repo (unborn HEAD) with pre-existing staged sibling -> skips auto_commit, preserves index!
        (tb / "sib_staged.py").write_text("s = 1\n", encoding="utf-8")
        self.assertEqual(self._git(repo, "add", "thread a/sib_staged.py").returncode, 0)
        (ta / "init.py").write_text("i = 0\n", encoding="utf-8")
        self.set_state(ta, next_step="Unborn staged skip.")
        rc0, out0, _ = self.run_loom("done", "--home", str(ta), "principle", "Unborn HEAD with sibling staged.")
        self.assertEqual(rc0, 0, out0)
        self.assertIn("auto_commit skipped", out0)
        self.assertIn("thread a/sib_staged.py", self._git(repo, "ls-files", "--stage").stdout)
        self.assertEqual(self._git(repo, "rm", "--cached", "-q", "thread a/sib_staged.py").returncode, 0)

        # 2. 0-commit repo clean auto_commit with dirty sibling, special filenames, and .gitignore'd files.
        special_files = (
            "-leading-dash.py",
            "has [brackets] and spaces.py",
            'has "double" and \'single\'.py',
            "has:colon.py",
        )
        for name in special_files:
            (ta / name).write_text(f"# {name}\n", encoding="utf-8")
        (ta / "build").mkdir()
        (ta / "build" / "art.o").write_text("keep-ignored-dir\n", encoding="utf-8")
        (ta / "temp.cache").write_text("keep-ignored-pattern\n", encoding="utf-8")
        self.set_state(ta, next_step="Cycle 2 step.")
        self.ok("done", "--home", str(ta), "principle", "Committed special filenames on unborn HEAD.")
        committed = self._git(repo, "show", "--name-only", "--format=", "HEAD").stdout
        self.assertNotIn("thread a/", committed)
        self.assertNotIn("art.o", committed)
        self.assertNotIn("temp.cache", committed)

        # 3. Detached HEAD: modify/delete special files, add untracked file, rollback to cycle 2.
        self.assertEqual(self._git(repo, "checkout", "--detach", "-q", "HEAD").returncode, 0)
        (ta / "-leading-dash.py").unlink()
        (ta / "has:colon.py").write_text("# modified\n", encoding="utf-8")
        (ta / "extra_c3.py").write_text("e = 3\n", encoding="utf-8")
        self.set_state(ta, next_step="Cycle 3 detached.")
        self.ok("done", "--home", str(ta), "principle", "Committed cycle 3 on detached HEAD.")
        (ta / "untracked_rogue.py").write_text("r = 1\n", encoding="utf-8")

        # Pre-existing staged sibling blocks rollback cleanly without modifying sibling index!
        self.assertEqual(self._git(repo, "add", "thread a/sib_staged.py").returncode, 0)
        rc_blk, _, err_blk = self.run_loom("rollback", "--home", str(ta), "2")
        self.assertEqual(rc_blk, 2, err_blk)
        self.assertIn("pre-existing staged changes", err_blk)
        self.assertEqual(self._git(repo, "diff", "--cached", "--name-only").stdout.strip(), "thread a/sib_staged.py")
        self.assertEqual(self._git(repo, "reset", "-q").returncode, 0)

        # Now rollback succeeds on detached HEAD: special files restored, rogue/c3 removed,
        # .gitignore'd files AND dirty sibling thread completely preserved!
        self.ok("rollback", "--home", str(ta), "2")
        self.assertTrue((ta / "-leading-dash.py").is_file())
        self.assertEqual((ta / "has:colon.py").read_text(encoding="utf-8"), "# has:colon.py\n")
        self.assertFalse((ta / "extra_c3.py").exists())
        self.assertFalse((ta / "untracked_rogue.py").exists())
        self.assertTrue((ta / "build" / "art.o").is_file())
        self.assertTrue((ta / "temp.cache").is_file())
        self.assertEqual((tb / "sib_staged.py").read_text(encoding="utf-8"), "s = 1\n")

    def test_ten_thread_mixed_healthy_and_corrupt_portfolio_resilience(self):
        pf = self.root / "pf10"
        pf.mkdir()

        # 1. finished
        t1 = self.make_thread("01_finished", parent=pf)
        self.set_state(t1, next_step="None.")
        self.ok("done", "--home", str(t1), "finished", "All goals met and finished.")

        # 2. waiting-with-ask
        t2 = self.make_thread("02_waiting", parent=pf)
        (t2 / "STATE.md").write_text(
            "# State\n\n## Big picture\nBlocked.\n\n## Next\nNeed decision.\n\n"
            "## Waiting on the researcher\nUse split A or B?\n",
            encoding="utf-8",
        )
        self.ok("done", "--home", str(t2), "waiting", "Waiting on researcher split choice.")

        # 3. active-running & 4. GPU-waiting (live OS flock holders)
        t3 = self.make_thread("03_running", parent=pf)
        t4 = self.make_thread("04_gpu_wait", parent=pf)

        # 5. over-file-budget
        t5 = self.make_thread(
            "05_over_files", parent=pf,
            config_text="[budget]\nfiles = 1\ndepth = 2\nstate_lines = 120\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t5 / "a.py").write_text("a=1\n", encoding="utf-8")
        (t5 / "b.py").write_text("b=2\n", encoding="utf-8")

        # 6. over-depth-budget
        t6 = self.make_thread(
            "06_over_depth", parent=pf,
            config_text="[budget]\nfiles = 12\ndepth = 1\nstate_lines = 120\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t6 / "x" / "y").mkdir(parents=True)
        (t6 / "x" / "y" / "deep.py").write_text("d=1\n", encoding="utf-8")

        # 7. broken-seal
        t7 = self.make_thread("07_broken_seal", parent=pf)
        (t7 / "CHARTER.md").write_text((t7 / "CHARTER.md").read_text(encoding="utf-8") + "\nTampered.\n", encoding="utf-8")

        # 8. stale-dead-PID-lock (unlocked file with dead PID)
        t8 = self.make_thread("08_stale_lock", parent=pf)
        (t8 / ".loom" / "run.lock").write_text(json.dumps({"pid": 999999, "agent": "claude", "state": "running"}) + "\n", encoding="utf-8")

        # 9. corrupt-loom.toml
        t9 = self.make_thread("09_corrupt_toml", parent=pf)
        (t9 / "loom.toml").write_text("[budget\nbad = ===\n", encoding="utf-8")

        # 10. corrupt-cycles.jsonl
        t10 = self.make_thread("10_corrupt_cycles", parent=pf)
        (t10 / ".loom" / "cycles.jsonl").write_text('{"n": 1, "kind": "principle"}\n{BROKEN\n', encoding="utf-8")

        holder = (
            "import fcntl, json, os, sys, time\n"
            "p, m = sys.argv[1], json.loads(sys.argv[2])\n"
            "m['pid'] = os.getpid()\n"
            "f = open(p, 'w')\n"
            "fcntl.flock(f.fileno(), fcntl.LOCK_EX)\n"
            "f.write(json.dumps(m) + '\\n'); f.flush()\n"
            "print('READY', flush=True)\n"
            "time.sleep(30)\n"
        )
        p_run = subprocess.Popen(
            [sys.executable, "-c", holder, str(t3 / ".loom" / "run.lock"),
             json.dumps({"agent": "claude", "state": "running", "cycle": 1, "gpu": "0", "gpu_mode": "pool"})],
            stdout=subprocess.PIPE, text=True,
        )
        p_gpu = subprocess.Popen(
            [sys.executable, "-c", holder, str(t4 / ".loom" / "run.lock"),
             json.dumps({"agent": "codex", "state": "wait_gpu", "cycle": 1, "gpu": "", "gpu_mode": "pool:waiting"})],
            stdout=subprocess.PIPE, text=True,
        )
        try:
            self.assertEqual(p_run.stdout.readline().strip(), "READY")
            self.assertEqual(p_gpu.stdout.readline().strip(), "READY")

            r_thr = self._run_sub("threads", str(pf), cwd=pf)
            self.assertEqual(r_thr.returncode, 1)
            self.assertNotIn("Traceback", r_thr.stderr)
            self.assertIn("03_running: RUNNING", r_thr.stdout)
            self.assertIn("04_gpu_wait: WAIT-GPU", r_thr.stdout)
            self.assertIn("09_corrupt_toml: ERROR", r_thr.stdout)
            self.assertIn("10_corrupt_cycles: ERROR", r_thr.stdout)

            r_stat = self._run_sub("status", "--json", cwd=pf)
            self.assertEqual(r_stat.returncode, 0, r_stat.stderr)
            self.assertEqual(Path(json.loads(r_stat.stdout)["root"]).resolve(), pf.resolve())

            r_watch = self._run_sub("watch", str(pf), "--once", "--json", cwd=pf)
            self.assertEqual(r_watch.returncode, 0, r_watch.stderr)
            w = json.loads(r_watch.stdout)
            w_states = {item["name"]: item["state"] for item in w["threads"]}
            self.assertEqual(len(w_states), 10)
            self.assertEqual(w_states["01_finished"], "FINISHED")
            self.assertEqual(w_states["02_waiting"], "WAITING")
            self.assertEqual(w_states["03_running"], "RUNNING")
            self.assertEqual(w_states["04_gpu_wait"], "WAIT-GPU")
            self.assertEqual(w_states["08_stale_lock"], "IDLE")
            self.assertEqual(w_states["09_corrupt_toml"], "ERROR")
            self.assertEqual(w_states["10_corrupt_cycles"], "ERROR")

            r_rep_j = self._run_sub("report", str(pf), "--json", cwd=pf)
            self.assertEqual(r_rep_j.returncode, 1)
            self.assertNotIn("Traceback", r_rep_j.stderr)
            rep_j = json.loads(r_rep_j.stdout)
            self.assertEqual(len(rep_j["threads"]), 10)
            self.assertEqual(rep_j["summary"]["threads_error"], 2)

            r_rep_c = self._run_sub("report", str(pf), "--csv", cwd=pf)
            self.assertEqual(r_rep_c.returncode, 1)
            self.assertNotIn("Traceback", r_rep_c.stderr)
            csv_rows = list(csv.DictReader(io.StringIO(r_rep_c.stdout)))
            self.assertEqual(len(csv_rows), 10)

            for doc_args, exp_ok in (
                (["doctor", "--json"], True),
                (["doctor", str(t9), "--json"], False),
                (["doctor", str(t10), "--json"], False),
                (["doctor", str(t7), "--json"], False),
                (["doctor", str(t8), "--json"], True),
            ):
                r_doc = self._run_sub(*doc_args, cwd=pf)
                self.assertNotIn("Traceback", r_doc.stderr)
                doc_data = json.loads(r_doc.stdout)
                self.assertEqual(doc_data["ok"], exp_ok, doc_data)

            r_stop = self._run_sub("stop", str(pf), cwd=pf)
            self.assertEqual(r_stop.returncode, 0, r_stop.stderr)
            self.assertNotIn("Traceback", r_stop.stderr)
            for td in (t1, t2, t3, t4, t5, t6, t7, t8, t9, t10):
                self.assertTrue((td / ".loom" / "STOP").is_file(), f"missing STOP in {td.name}")
        finally:
            p_run.terminate()
            p_gpu.terminate()
            p_run.wait(timeout=5)
            p_gpu.wait(timeout=5)
            if p_run.stdout is not None:
                p_run.stdout.close()
            if p_gpu.stdout is not None:
                p_gpu.stdout.close()

    def test_ops_and_pool_mutation_guards(self):
        # 1. ops._remove_empty_dir_tree skips a symlinked directory without deleting inside its target.
        t_sym = self.make_thread("t_rm_sym")
        ext_dir = self.env_dir / "ext_empty_dir"
        ext_child = ext_dir / "inner_empty"
        ext_child.mkdir(parents=True)
        link_dir = t_sym / "linked_dir"
        link_dir.symlink_to(ext_dir)
        ops = loom._ops
        ops._remove_empty_dir_tree(link_dir, t_sym.resolve())
        self.assertTrue(link_dir.is_symlink())
        self.assertTrue(ext_child.is_dir())

        # 2. ops._compute_rollback_plan raises OpsError cleanly when `git ls-tree` returns non-zero.
        fake_fail = subprocess.CompletedProcess(["git"], 128, b"", b"fatal: bad tree object")
        with mock.patch.object(ops, "_run_git", return_value=fake_fail):
            with self.assertRaisesRegex(ops.OpsError, "failed to inspect commit"):
                ops._compute_rollback_plan(
                    "git", t_sym.resolve(), Path("."), loom.Thread(str(t_sym)),
                    loom.Thread(str(t_sym)).config(), "deadbeef", "deadbee", True, loom,
                )

        # 3. cmd_answer refuses unsealed thread & symlinked STATE.md BEFORE acquiring ThreadLock.
        t_unsealed = self.make_thread("t_ans_u", seal=False)
        with loom.ThreadLock(loom.Thread(str(t_unsealed))) as lk_u:
            lk_u.acquire({"pid": os.getpid(), "agent": "test"})
            rc_u, _, err_u = self.run_loom("answer", "--home", str(t_unsealed), "Decision.")
        self.assertEqual(rc_u, 2, err_u)
        self.assertIn("CHARTER.md is unsealed", err_u)

        t_link_st = self.make_thread("t_ans_sym_state")
        ext_state = self.env_dir / "ext_state.md"
        ext_state.write_text("# State\n\n## Big picture\nX.\n\n## Next\nY.\n", encoding="utf-8")
        (t_link_st / "STATE.md").unlink()
        (t_link_st / "STATE.md").symlink_to(ext_state)
        with loom.ThreadLock(loom.Thread(str(t_link_st))) as lk_s:
            lk_s.acquire({"pid": os.getpid(), "agent": "test"})
            rc_s, _, err_s = self.run_loom("answer", "--home", str(t_link_st), "Decision.")
        self.assertEqual(rc_s, 2, err_s)
        self.assertIn("not a symlink", err_s)

        # 4. pool._acquire_gpu_locks rolls back partial GPU lock allocation when fewer than `count` are free.
        pdir = self.env_dir / "partial_pool"
        lease1 = pool_mod.acquire_static(["1"], pdir, {"thread": "busy", "pid": os.getpid()})
        try:
            ids, handles = pool_mod._acquire_gpu_locks(pdir, ["0", "1"], 2, fail_on_busy=False)
            self.assertEqual((ids, handles), ([], []))
            self.assertIsNone(pool_mod.pool_status(pdir, ["0", "1"])["0"])
        finally:
            lease1.release()

        # 5. report --json counts stepback cycles with code_changed > 0 in stepback_code_edits.
        t_sb_rep = self.make_thread("t_rep_sb_code")
        loom.append_jsonl(t_sb_rep / ".loom" / "cycles.jsonl", {
            "n": 1, "ts": "2026-12-12T00:01:00Z", "kind": "stepback",
            "note": "Stepback with recorded code edit.", "disk": 40, "next": "abc123",
            "diff": {"added": 0, "removed": 0, "modified": 1, "code_changed": 2,
                     "loc_delta": 3, "lines_added": 3, "lines_deleted": 0, "bytes_delta": 20, "state_delta": 0},
        })
        rep_sb = json.loads(self.ok("report", str(t_sb_rep), "--json"))
        self.assertEqual(rep_sb["threads"][0]["stepback_code_edits"], 1)
        self.assertEqual(rep_sb["summary"]["stepback_code_edits_total"], 1)

        # 6. pool_request_count rejects zero/non-numeric specs and GpuPool rejects over-capacity requests.
        for bad_pool in ("pool:0", "pool:abc"):
            with self.assertRaises(pool_mod.PoolError):
                pool_mod.pool_request_count(bad_pool)
        tiny_pool = pool_mod.GpuPool(["0"], pdir)
        with self.assertRaisesRegex(pool_mod.PoolError, "pool only has 1"):
            tiny_pool.try_acquire(2, {"thread": "too_many"})
        with self.assertRaisesRegex(pool_mod.PoolError, "pool only has 1"):
            tiny_pool.acquire(2, {"thread": "too_many"})

    def test_rollback_torture_case_rename_dir_symlink_modes_binaries_twice_and_runner_collision(self):
        # 1. Case-only rename (same content, modified content, and lowercase-on-disk vs uppercase-HEAD)
        #    + direct _has_exact_case_path check + clean git HEAD & worktree.
        for label, change_content, pre_lower_disk in (
            ("same", False, False),
            ("diff", True, False),
            ("same_lower_on_disk", False, True),
        ):
            repo = self.root / f"rb_case_{label}"
            repo.mkdir()
            self.init_git_repo(repo)
            t = self.make_thread("t_case", parent=repo, config_text="[cycle]\nauto_commit = true\n" + self.limits)
            (t / "helper.py").write_text("x = 1\n", encoding="utf-8")
            self.assertTrue(loom._ops._has_exact_case_path(t.resolve(), "helper.py"))
            self.assertFalse(loom._ops._has_exact_case_path(t.resolve(), "Helper.py"))
            (t / "STATE.md").write_text(STATE_TPL.format(big="v1", next="Step 2.", asks="Nothing."), encoding="utf-8")
            self.ok("done", "--home", str(t), "principle", "Added helper.py baseline.")

            _git(repo, "mv", "t_case/helper.py", "t_case/Helper.py")
            if change_content:
                (t / "Helper.py").write_text("x = 2\n", encoding="utf-8")
                _git(repo, "add", "t_case/Helper.py")
            _git(repo, "commit", "-m", "case-only rename")
            (t / "STATE.md").write_text(STATE_TPL.format(big="v2", next="Step 3.", asks="Nothing."), encoding="utf-8")
            self.ok("done", "--home", str(t), "detail", "Case-renamed helper.py to Helper.py.")

            if pre_lower_disk:
                os.rename(t / "Helper.py", t / "helper.py")
                self.ok("rollback", "--home", str(t), "1")
                matches = [p.name for p in t.iterdir() if p.name.lower() == "helper.py"]
                self.assertEqual(matches, ["helper.py"], label)
                self.assertEqual((t / "helper.py").read_text(encoding="utf-8"), "x = 1\n")
                continue

            dry_out = self.ok("rollback", "--home", str(t), "1", "--dry-run")
            self.assertIn("helper.py", dry_out)
            self.assertIn("Helper.py", dry_out)

            self.ok("rollback", "--home", str(t), "1")
            matches = [p.name for p in t.iterdir() if p.name.lower() == "helper.py"]
            self.assertEqual(matches, ["helper.py"], label)
            self.assertEqual((t / "helper.py").read_text(encoding="utf-8"), "x = 1\n")
            head_names = _git(repo, "ls-tree", "-r", "--name-only", "HEAD", "--", "t_case").stdout.splitlines()
            self.assertIn("t_case/helper.py", head_names)
            self.assertNotIn("t_case/Helper.py", head_names)
            dirty = [
                ln for ln in _git(repo, "status", "--porcelain", "--", "t_case").stdout.splitlines()
                if not ln.endswith("/.loom/")
            ]
            self.assertEqual(dirty, [], label)

        # 1b. Lexical protected-target symlink check blocks `lnk -> mod/../CHARTER.md` even when
        #     `mod` is a tracked symlink in remove_set (`target_hits_removed=True`).
        repo_lex = self.root / "rb_lex_prot"
        repo_lex.mkdir()
        self.init_git_repo(repo_lex)
        t_lex = self.make_thread("t_lex", parent=repo_lex, config_text="[cycle]\nauto_commit = true\n" + self.limits)
        (t_lex / "mod").mkdir()
        (t_lex / "mod" / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t_lex / "alt").mkdir()
        (t_lex / "alt" / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t_lex / "lnk").symlink_to("mod/../CHARTER.md")
        (t_lex / "STATE.md").write_text(STATE_TPL.format(big="c1", next="Step 2.", asks="Nothing."), encoding="utf-8")
        self.ok("done", "--home", str(t_lex), "principle", "Committed symlink traversing mod to CHARTER.")
        (t_lex / "lnk").unlink()
        shutil.rmtree(t_lex / "mod")
        (t_lex / "mod").symlink_to("alt")
        (t_lex / "STATE.md").write_text(STATE_TPL.format(big="c2", next="Step 3.", asks="Nothing."), encoding="utf-8")
        self.ok("done", "--home", str(t_lex), "detail", "Replaced mod with tracked symlink to alt.")
        rc_lex, _, err_lex = self.run_loom("rollback", "--home", str(t_lex), "1", "--dry-run")
        self.assertEqual(rc_lex, 2)
        self.assertIn("protected file", err_lex)

        # 2. Directory <-> symlink round-trip (auto_commit + rollback twice), plus exec modes,
        #    binary files with NUL bytes, renames, empty dir cleanup, and active-runner collision.
        repo2 = self.root / "rb_full"
        repo2.mkdir()
        self.init_git_repo(repo2)
        t2 = self.make_thread("t_full", parent=repo2, config_text=self.limits)

        # Cycle 1 recorded BEFORE auto_commit was enabled -> rollback cleanly refused.
        (t2 / "pre.py").write_text("pre = 1\n", encoding="utf-8")
        (t2 / "STATE.md").write_text(STATE_TPL.format(big="pre", next="Enable auto_commit.", asks="Nothing."), encoding="utf-8")
        self.ok("done", "--home", str(t2), "principle", "Recorded cycle before auto_commit enabled.")
        rc_pre, _, err_pre = self.run_loom("rollback", "--home", str(t2), "1")
        self.assertEqual(rc_pre, 2)
        self.assertIn("no recorded git commit", err_pre)

        # Enable auto_commit, seal, and build rich cycle 2 (commit baseline) + cycle 3 (mutations).
        (t2 / "loom.toml").write_text("[cycle]\nauto_commit = true\n" + self.limits, encoding="utf-8")
        self.ok("seal", "--home", str(t2))
        (t2 / "run.sh").write_text("#!/bin/sh\necho v1\n", encoding="utf-8")
        (t2 / "run.sh").chmod(0o755)
        (t2 / "weights.pt").write_bytes(b"\x80\x02PK\x03\x04\x00\x00\xff\xfev1")
        (t2 / "arr.npy").write_bytes(b"\x93NUMPY\x01\x00v1\x00\xff")
        (t2 / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRv1")
        (t2 / "old_name.py").write_text("old = 1\n", encoding="utf-8")
        (t2 / "lnk").symlink_to("old_name.py")
        (t2 / "mod").mkdir()
        (t2 / "mod" / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t2 / "alt").mkdir()
        (t2 / "alt" / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t2 / "STATE.md").write_text(STATE_TPL.format(big="c2", next="Mutate files.", asks="Nothing."), encoding="utf-8")
        self.ok("done", "--home", str(t2), "principle", "Committed exec, binaries, symlink, and mod dir.")

        # Cycle 3: flip exec mode, mutate binaries, rename file, symlink->regfile, dir->symlink, add deep dir.
        (t2 / "run.sh").chmod(0o644)
        (t2 / "weights.pt").write_bytes(b"\x80\x02PK\x03\x04\x00\x00\xff\xfev2_longer")
        (t2 / "arr.npy").write_bytes(b"\x93NUMPY\x01\x00v2\x00\xfe")
        (t2 / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRv2")
        (t2 / "old_name.py").rename(t2 / "new_name.py")
        (t2 / "lnk").unlink()
        (t2 / "lnk").write_text("regular file now\n", encoding="utf-8")
        shutil.rmtree(t2 / "mod")
        (t2 / "mod").symlink_to("alt")
        (t2 / "sub" / "deep").mkdir(parents=True)
        (t2 / "sub" / "deep" / "extra.py").write_text("e = 1\n", encoding="utf-8")
        (t2 / "STATE.md").write_text(STATE_TPL.format(big="c3", next="Prepare rollback.", asks="Nothing."), encoding="utf-8")
        out_c3 = self.ok("done", "--home", str(t2), "detail", "Mutated modes, binaries, renames, and dir symlink.")
        self.assertIn("[commit ", out_c3)
        self.assertNotIn("skipped", out_c3)

        # Active-runner collision: rollback refuses cleanly while ThreadLock is held.
        with loom.ThreadLock(loom.Thread(str(t2))) as active_lk:
            active_lk.acquire({"pid": os.getpid(), "agent": "runner", "cycle": 4})
            rc_busy, _, err_busy = self.run_loom("rollback", "--home", str(t2), "2")
        self.assertEqual(rc_busy, 2)
        self.assertIn("already running", err_busy)

        # Rollback #1 -> back to cycle 2 (restores dir over symlink, symlink over file, +x, binaries, prunes sub/).
        self.ok("rollback", "--home", str(t2), "2")
        self.assertTrue(bool((t2 / "run.sh").stat().st_mode & 0o111))
        self.assertEqual((t2 / "weights.pt").read_bytes(), b"\x80\x02PK\x03\x04\x00\x00\xff\xfev1")
        self.assertEqual((t2 / "arr.npy").read_bytes(), b"\x93NUMPY\x01\x00v1\x00\xff")
        self.assertEqual((t2 / "img.png").read_bytes(), b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRv1")
        self.assertTrue((t2 / "old_name.py").is_file() and not (t2 / "new_name.py").exists())
        self.assertTrue((t2 / "lnk").is_symlink() and os.readlink(t2 / "lnk") == "old_name.py")
        self.assertFalse((t2 / "mod").is_symlink())
        self.assertEqual((t2 / "mod" / "a.py").read_text(encoding="utf-8"), "a = 1\n")
        self.assertFalse((t2 / "sub").exists())
        dirty2 = [
            ln for ln in _git(repo2, "status", "--porcelain", "--", "t_full").stdout.splitlines()
            if not ln.endswith("/.loom/")
        ]
        self.assertEqual(dirty2, [])

        # Cycle 5: new work after rollback, then Rollback #2 -> cycle 3, then Rollback #3 -> cycle 4 (rollback cycle).
        (t2 / "old_name.py").write_text("old = 5\n", encoding="utf-8")
        (t2 / "STATE.md").write_text(STATE_TPL.format(big="c5", next="Step 6.", asks="Nothing."), encoding="utf-8")
        self.ok("done", "--home", str(t2), "principle", "Recorded new work after first rollback.")

        self.ok("rollback", "--home", str(t2), "3")
        self.assertFalse(bool((t2 / "run.sh").stat().st_mode & 0o111))
        self.assertFalse((t2 / "lnk").is_symlink())
        self.assertTrue((t2 / "mod").is_symlink() and os.readlink(t2 / "mod") == "alt")
        self.assertTrue((t2 / "sub" / "deep" / "extra.py").is_file())

        self.ok("rollback", "--home", str(t2), "4")
        self.assertTrue(bool((t2 / "run.sh").stat().st_mode & 0o111))
        self.assertFalse((t2 / "mod").is_symlink())
        self.assertFalse((t2 / "sub").exists())

        # Zero-change rollback to matching cycle succeeds cleanly without empty commit errors.
        out_noop = self.ok("rollback", "--home", str(t2), "4")
        self.assertIn("restored 0, removed 0", out_noop)

    def test_portfolio_up_skips_fast_stop_wait_gpu_cooldown_and_rfc4180_csv(self):
        # 1. `loom up` skips finished, waiting, unsealed, and already-running while starting runnable threads.
        pf = self.root / "pf_lifecycle"
        pf.mkdir()
        t_fin = self.make_thread("t_finished", parent=pf)
        (t_fin / "STATE.md").write_text(STATE_TPL.format(big="Done.", next="None.", asks="Nothing."), encoding="utf-8")
        self.ok("done", "--home", str(t_fin), "finished", "All charter criteria met cleanly.")

        t_wait = self.make_thread("t_waiting", parent=pf)
        (t_wait / "STATE.md").write_text(STATE_TPL.format(big="Paused.", next="Wait.", asks="Use fp16?"), encoding="utf-8")
        self.ok("done", "--home", str(t_wait), "waiting", "Blocked on researcher decision.")

        self.make_thread("t_unsealed", parent=pf, seal=False)
        t_run = self.make_thread("t_running", parent=pf)
        self.make_thread("t_runnable_a", parent=pf)
        self.make_thread("t_runnable_b", parent=pf)

        p_run = subprocess.Popen(
            [sys.executable, str(LOOM_SCRIPT), "run", "--home", str(t_run), "--max-cycles", "1", "--pause", "0",
             "--", sys.executable, "-c", "import time; time.sleep(15)"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and loom.running_info(loom.Thread(str(t_run))) is None:
                time.sleep(0.04)
            self.assertIsNotNone(loom.running_info(loom.Thread(str(t_run))))

            out_up = self.ok(
                "up", str(pf), "--max-cycles", "1", "--pause", "0",
                "--", sys.executable, "-c", "import time; time.sleep(15)",
            )
            self.assertIn("t_finished: skipped (already finished)", out_up)
            self.assertIn("t_waiting: skipped (waiting on researcher)", out_up)
            self.assertIn("t_unsealed: skipped (CHARTER.md is not sealed)", out_up)
            self.assertIn("t_running: skipped (already running:", out_up)
            self.assertIn("Portfolio: started 2, skipped 4, failed 0.", out_up)
        finally:
            self.ok("stop", "--force", str(pf))
            p_run.wait(timeout=8)
            if p_run.stdout is not None:
                p_run.stdout.close()

        # 2. `GpuPool.acquire` wakes cleanly on stop even at max backoff (>1.5s poll_interval).
        pdir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        blocker = pool_mod.acquire_static(["0"], pdir, {"thread": "busy", "pid": os.getpid()})
        try:
            stop_flag = threading.Event()
            threading.Timer(0.15, stop_flag.set).start()
            t0 = time.monotonic()
            res = pool_mod.GpuPool(["0"], pdir).acquire(
                1, {"thread": "waiter"}, stop_check=stop_flag.is_set, poll_interval=2.0,
            )
            self.assertIsNone(res)
            self.assertLess(time.monotonic() - t0, 0.8)

            # 3. Live `loom stop` wakes & cleanly stops runner in `wait_gpu` in < 1.5s (0 leaked locks/leases).
            t_wg = self.make_thread(
                "t_stop_wgpu",
                config_text=self.limits + 'gpu = "pool"\ngpu_pool = "0"\n',
            )
            p_wg = subprocess.Popen(
                [sys.executable, str(LOOM_SCRIPT), "run", "--home", str(t_wg), "--max-cycles", "1", "--pause", "0",
                 "--", sys.executable, "-c", "print('never')"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    info = loom.running_info(loom.Thread(str(t_wg)))
                    if info and info.get("state") == "wait_gpu":
                        break
                    time.sleep(0.04)
                self.assertEqual((loom.running_info(loom.Thread(str(t_wg))) or {}).get("state"), "wait_gpu")
                t0 = time.monotonic()
                self.ok("stop", "--home", str(t_wg))
                rc_wg = p_wg.wait(timeout=5)
                self.assertEqual(rc_wg, 0)
                self.assertLess(time.monotonic() - t0, 1.5)
                self.assertIsNone(loom.running_info(loom.Thread(str(t_wg))))
            finally:
                if p_wg.poll() is None:
                    p_wg.kill()
                    p_wg.wait(timeout=5)
                if p_wg.stdout is not None:
                    p_wg.stdout.close()
        finally:
            blocker.release()
        self.assertEqual(pool_mod.pool_status(pdir, ["0"]), {"0": None})

        # 4. Live `loom stop` wakes & cleanly stops runner in `cooldown` (with static GPU lease) in < 1.5s.
        t_cd = self.make_thread("t_stop_cd", config_text=self.limits + 'gpu = "0"\n')
        agents_mod.record_cooldown("deepseek", seconds=120, reason="test 429", by="tester")
        cd_env = {**os.environ, "DEEPSEEK_API_KEY": "sk-dummy-test"}
        p_cd = subprocess.Popen(
            [sys.executable, str(LOOM_SCRIPT), "run", "--home", str(t_cd),
             "--max-cycles", "1", "--pause", "0", "--agent", "deepseek"],
            env=cd_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                info = loom.running_info(loom.Thread(str(t_cd)))
                if info and info.get("state") == "cooldown":
                    break
                time.sleep(0.04)
            self.assertEqual((loom.running_info(loom.Thread(str(t_cd))) or {}).get("state"), "cooldown")
            self.assertIsNotNone(pool_mod.pool_status(pdir, ["0"])["0"])
            t0 = time.monotonic()
            self.ok("stop", "--home", str(t_cd))
            rc_cd = p_cd.wait(timeout=5)
            self.assertEqual(rc_cd, 0)
            self.assertLess(time.monotonic() - t0, 1.5)
            self.assertIsNone(loom.running_info(loom.Thread(str(t_cd))))
            self.assertEqual(pool_mod.pool_status(pdir, ["0"]), {"0": None})
        finally:
            agents_mod.clear_cooldown("deepseek")
            if p_cd.poll() is None:
                p_cd.kill()
                p_cd.wait(timeout=5)
            if p_cd.stdout is not None:
                p_cd.stdout.close()

        # 5. RFC-4180 CSV (`report --csv`), `threads`, and `watch --once --json` with commas, quotes, newlines.
        pf_csv = self.root / "pf_csv_special"
        pf_csv.mkdir()
        weird_name = 'exp, "quoted"'
        t_sp = self.make_thread(weird_name, parent=pf_csv, config_text=self.limits + 'gpu = "0,1"\n')
        (t_sp / "CHARTER.md").write_text(
            '# Charter\n\n## Goal\nMeasure "alpha, beta",\nacross two lines.\n\n'
            '## Question\nDoes it parse?\n\n## Done when\nValid CSV.\n\n## Not doing\nScope creep.\n',
            encoding="utf-8",
        )
        self.ok("seal", "--home", str(t_sp))
        (t_sp / "STATE.md").write_text(
            STATE_TPL.format(big="Status.", next='Run "step 1, part 2".', asks="Nothing."),
            encoding="utf-8",
        )
        self.ok("done", "--home", str(t_sp), "principle", 'Measured "A, B",\nimproved loss cleanly.')
        # Also test multiline note in cycles.jsonl and multiline last_stop_reason in last_run.json.
        cyc_path = t_sp / ".loom" / "cycles.jsonl"
        rec = json.loads(cyc_path.read_text(encoding="utf-8").splitlines()[0])
        rec["note"] = 'Line 1, "quoted"\nLine 2, still note'
        cyc_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        (t_sp / ".loom" / "last_run.json").write_text(
            json.dumps({
                "ts": "2026-01-01T00:00:00Z", "exit_code": 1,
                "reason": 'Error: "bad,\nmultiline"', "last_cycle_n": 1,
            }),
            encoding="utf-8",
        )

        csv_out = self.ok("report", str(pf_csv), "--csv")
        parsed_csv = list(csv.DictReader(io.StringIO(csv_out)))
        self.assertEqual(len(parsed_csv), 1)
        self.assertEqual(parsed_csv[0]["thread"], weird_name)
        self.assertEqual(parsed_csv[0]["gpu_config"], "0,1")
        self.assertEqual(parsed_csv[0]["last_stop_reason"], 'Error: "bad,\nmultiline"')

        thr_out = self.ok("threads", str(pf_csv))
        self.assertIn(weird_name, thr_out)
        self.assertIn('Measure "alpha, beta", across two lines.', thr_out)
        self.assertIn('Line 1, "quoted" Line 2, still note', thr_out)

        wjson = json.loads(self.ok("watch", str(pf_csv), "--once", "--json"))
        self.assertEqual(wjson["threads"][0]["name"], weird_name)
        self.assertEqual(wjson["threads"][0]["summary"], 'Line 1, "quoted"\nLine 2, still note')
        wtbl = self.ok("watch", str(pf_csv), "--once")
        self.assertIn('Line 1, "quoted" Line 2, still note', wtbl)


class TestUpGpuMixAndWatchNonTty(LoomOpsTestBase):
    def test_up_mixed_static_int_gpu_role_agents_empty_pool_and_symlinks(self):
        ws = self.root / "ws_mix"
        ws.mkdir()
        af = Path(os.environ["LOOM_AGENTS_FILE"])
        af.write_text(
            '[a_work]\ncmd = ["echo", "work"]\n\n'
            '[a_sb]\ncmd = ["echo", "sb"]\n\n'
            '[a_cli]\ncmd = ["echo", "cli"]\n',
            encoding="utf-8",
        )
        t_int = self.make_thread(
            "ws_mix/a_int_gpu",
            config_text=self.limits + "gpu = 0\n[cycle]\nstep_back_every = 2\n"
            '[agents]\nwork = "a_work"\nstepback = "a_sb"\n',
        )
        self.make_thread(
            "ws_mix/b_str_gpu",
            config_text=self.limits + 'gpu = "1"\n[agents]\nwork = "a_work"\n',
        )
        self.make_thread(
            "ws_mix/c_pooled",
            config_text=self.limits + '[agents]\nwork = "a_work"\n',
        )
        self.make_thread("ws_mix/d_no_agent", config_text=self.limits)

        # 1. Mixed static int gpu=0, str gpu="1", unset gpu + per-thread [agents] with --gpu-pool 0,1 --dry-run.
        rc_mix, out_mix, _ = self.run_loom("up", str(ws), "--gpu-pool", "0,1", "--dry-run")
        self.assertEqual(rc_mix, 1, out_mix)
        self.assertIn("a_int_gpu: would start (agent a_work, gpu 0)", out_mix)
        self.assertIn("b_str_gpu: would start (agent a_work, gpu 1)", out_mix)
        self.assertIn("c_pooled: would start (agent a_work, gpu pool:1)", out_mix)
        self.assertIn("d_no_agent: failed", out_mix)
        self.assertIn("Portfolio: would start 3, skipped 0, failed 1.", out_mix)

        # 2. When a_int_gpu enters stepback mode, --dry-run shows actual next-cycle role agent `a_sb`.
        self.set_state(t_int, next_step="Step 2.")
        self.ok("done", "--home", str(t_int), "principle", "Trigger stepback next.")
        rc_sb, out_sb, _ = self.run_loom("up", str(ws), "--gpu-pool", "0,1", "--dry-run")
        self.assertEqual(rc_sb, 1, out_sb)
        self.assertIn("a_int_gpu: would start (agent a_sb, gpu 0)", out_sb)

        # 3. CLI --agent overrides [agents] while keeping static gpu=0 / gpu="1"; CLI --gpu pool overrides static gpu.
        out_cli = self.ok("up", str(ws), "--agent", "a_cli", "--gpu-pool", "0,1", "--dry-run")
        self.assertIn("a_int_gpu: would start (agent a_cli, gpu 0)", out_cli)
        self.assertIn("b_str_gpu: would start (agent a_cli, gpu 1)", out_cli)
        self.assertIn("c_pooled: would start (agent a_cli, gpu pool:1)", out_cli)
        self.assertIn("d_no_agent: would start (agent a_cli, gpu pool:1)", out_cli)

        out_pool = self.ok("up", str(ws), "--agent", "a_cli", "--gpu", "pool", "--gpu-pool", "0,1", "--dry-run")
        self.assertIn("a_int_gpu: would start (agent a_cli, gpu pool:1)", out_pool)
        self.assertIn("b_str_gpu: would start (agent a_cli, gpu pool:1)", out_pool)

        # 4. Empty --gpu-pool "" is rejected upfront by both `up` and `run`.
        for argv in (("up", str(ws), "--gpu-pool", "", "--dry-run"), ("run", "--home", str(t_int), "--gpu-pool", "", "--dry-run")):
            rc_ep, _, err_ep = self.run_loom(*argv)
            self.assertEqual(rc_ep, 2, err_ep)
            self.assertIn("--gpu-pool", err_ep)

        # 5. Integer `resources.gpu_pool = 0` is honored (not dropped as falsy) in _resolve_gpu_settings & _pool_leases_for.
        t_gp0 = self.make_thread(
            "t_gp0", config_text=self.limits + 'gpu = "pool"\ngpu_pool = 0\n',
        )
        thr_gp0 = loom.Thread(str(t_gp0))
        ns_gp0 = argparse.Namespace(gpu=None, gpu_pool=None, gpu_wait=None)
        _, _, gp_obj, _ = loom._resolve_gpu_settings(thr_gp0, thr_gp0.config(), ns_gp0)
        self.assertIsNotNone(gp_obj)
        self.assertEqual(gp_obj.gpu_ids, ["0"])
        self.assertIn("0", loom._pool_leases_for(t_gp0, 0))

        # 6. Symlinked .loom/STOP in one thread fails cleanly under `loom up --dry-run` without touching external file.
        outside = self.env_dir / "up_stop_outside.txt"
        outside.write_text("KEEP", encoding="utf-8")
        (t_int / ".loom" / "STOP").symlink_to(outside)
        rc_us, out_us, _ = self.run_loom("up", str(ws), "--agent", "a_cli", "--gpu-pool", "0,1", "--dry-run")
        self.assertEqual(rc_us, 1, out_us)
        self.assertIn("a_int_gpu: failed", out_us)
        self.assertIn("must not be a symlink", out_us)
        self.assertEqual(outside.read_text(encoding="utf-8"), "KEEP")
        (t_int / ".loom" / "STOP").unlink()

    def test_watch_non_tty_no_ansi_dumb_term_idle_tty_and_once_json(self):
        t = self.make_thread("t_watch_clean")

        # 1. --once --json emits pure parseable JSON with zero ANSI escapes.
        raw_json = self.ok("watch", "--once", "--json", str(t))
        self.assertNotIn("\x1b", raw_json)
        parsed = json.loads(raw_json)
        self.assertEqual(parsed["threads"][0]["name"], "t_watch_clean")

        # 2. Simulated TTY when all threads are idle does NOT clear screen before exiting.
        class _FakeTty(io.StringIO):
            def isatty(self) -> bool:
                return True

        buf_idle = _FakeTty()
        with mock.patch.dict(os.environ, {"TERM": "xterm-256color"}), contextlib.redirect_stdout(buf_idle):
            rc_idle = loom.main(["watch", str(t)])
        self.assertEqual(rc_idle, 0)
        self.assertNotIn("\x1b", buf_idle.getvalue())

        # 3. Simulated TTY while running clears screen ONLY when TERM != dumb; piped stdout NEVER emits ANSI.
        lock = loom.ThreadLock(loom.Thread(str(t)))
        lock.acquire({"pid": os.getpid(), "agent": "claude", "cycle": 1, "gpu": ""})
        try:
            def _stop_after_one(_secs: float) -> None:
                raise KeyboardInterrupt()

            buf_dumb = _FakeTty()
            with mock.patch.dict(os.environ, {"TERM": "dumb"}), \
                    mock.patch.object(loom.time, "sleep", side_effect=_stop_after_one), \
                    contextlib.redirect_stdout(buf_dumb):
                rc_dumb = loom.main(["watch", "--interval", "0.1", str(t)])
            self.assertEqual(rc_dumb, 0)
            self.assertNotIn("\x1b", buf_dumb.getvalue())

            buf_tty = _FakeTty()
            with mock.patch.dict(os.environ, {"TERM": "xterm-256color"}), \
                    mock.patch.object(loom.time, "sleep", side_effect=_stop_after_one), \
                    contextlib.redirect_stdout(buf_tty):
                rc_tty = loom.main(["watch", "--interval", "0.1", str(t)])
            self.assertEqual(rc_tty, 0)
            self.assertIn("\x1b[2J\x1b[H", buf_tty.getvalue())

            # Real piped subprocess emits >= 2 frames with zero ANSI escape sequences.
            proc = subprocess.Popen(
                [sys.executable, str(LOOM_SCRIPT), "watch", "--interval", "0.1", str(t)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TERM": "xterm-256color"},
            )
            try:
                assert proc.stdout is not None
                chunks = bytearray()
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and chunks.count(b"Loom watch") < 2:
                    rem = max(0.0, deadline - time.monotonic())
                    ready, _, _ = select.select([proc.stdout], [], [], min(0.1, rem))
                    if ready:
                        part = proc.stdout.read(4096)
                        if not part:
                            break
                        chunks.extend(part)
                    elif proc.poll() is not None:
                        break
                proc.terminate()
                rem_out, err_bytes = proc.communicate(timeout=10.0)
                out_pipe = (bytes(chunks) + rem_out).decode("utf-8", errors="replace")
                err_pipe = err_bytes.decode("utf-8", errors="replace")
                self.assertEqual(proc.returncode, 0, out_pipe + err_pipe)
                self.assertNotIn("\x1b", out_pipe)
                self.assertGreaterEqual(out_pipe.count("Loom watch"), 2)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3.0)
        finally:
            lock.release()

        # 4. Concrete GPU count excludes pool/auto specs; doctor warns on regular STOP & unsealed thread;
        #    GpuPool.acquire aborts immediately when stop_check returns True.
        self.assertEqual(loom._ops._concrete_gpu_count("pool:1", loom), 0)
        self.assertEqual(loom._ops._concrete_gpu_count("auto:0,1", loom), 0)
        self.assertEqual(loom._ops._concrete_gpu_count("none", loom), 0)
        self.assertEqual(loom._ops._concrete_gpu_count("0,1", loom), 2)

        loom.atomic_write(t / ".loom" / "STOP", "paused\n")
        doc_stop = json.loads(self.ok("doctor", str(t), "--json"))
        self.assertEqual({c["name"]: c for c in doc_stop["checks"]}["thread_lock"]["status"], "warn")
        (t / ".loom" / "STOP").unlink()

        t_unsealed = self.make_thread("t_doc_unsealed", seal=False)
        doc_unsealed = json.loads(self.ok("doctor", str(t_unsealed), "--json"))
        self.assertEqual({c["name"]: c for c in doc_unsealed["checks"]}["thread_seal"]["status"], "warn")

        pool_stop = pool_mod.GpuPool(["0"], self.env_dir / "p08_pool")
        self.assertIsNone(pool_stop.acquire(1, {"thread": "t_watch_clean"}, stop_check=lambda: True))


class TestV128OpsAndInstallHardening(LoomOpsTestBase):
    def _run_install(self, *args: str, env_override: dict[str, str] | None = None, cwd: Path | None = None):
        env = dict(os.environ)
        env["HOME"] = str(self.fake_home)
        if env_override:
            env.update(env_override)
        return subprocess.run(
            ["bash", str(INSTALL_SH), *args],
            cwd=str(cwd or REPO_ROOT), env=env, capture_output=True, text=True,
        )

    def test_answer_fifo_dir_nul_ctrl_fences_and_done_lock(self):
        os.environ["LOOM_NOW"] = "2026-12-30T15:00:00Z"
        t = self.make_thread("t_ans_v128")

        # 1. NUL and ASCII control chars rejected in both message and --next.
        for bad in ("ok\x00bad", "ok\x1b[31mred", "bell\x07", "del\x7f"):
            rc, _, err = self.run_loom("answer", "--home", str(t), bad)
            self.assertEqual(rc, 2, f"message={bad!r}: {err}")
            self.assertIn("control characters", err)
            rc2, _, err2 = self.run_loom("answer", "--home", str(t), "--next", bad, "Valid answer.")
            self.assertEqual(rc2, 2, f"--next={bad!r}: {err2}")
            self.assertIn("control characters", err2)

        # 2. CommonMark fenced code blocks containing `## Waiting on the researcher` / `## Next` stay intact!
        fenced_state = (
            "# State\n\n"
            "## Notes\n"
            "```markdown\n"
            "## Waiting on the researcher\n"
            "DO_NOT_TOUCH_BACKTICK_FENCE\n"
            "## Next\n"
            "FAKE_NEXT_IN_FENCE\n"
            "```\n\n"
            "~~~markdown\n"
            "## Big picture\n"
            "DO_NOT_TOUCH_TILDE_FENCE\n"
            "~~~\n\n"
            "## Big picture\n"
            "Real big picture.\n\n"
            "## Next\n"
            "Real next step.\n\n"
            "## Waiting on the researcher\n"
            "Real question?\n"
        )
        (t / "STATE.md").write_text(fenced_state, encoding="utf-8")
        self.ok("done", "--home", str(t), "waiting", "Blocked on real question.")

        # Fence injection in --next (` ```python ` / `~~~sh`) is neutralized with `- `.
        self.ok("answer", "--home", str(t), "--next", "```python\nrun()", "Approved lr=1e-4.")
        updated = (t / "STATE.md").read_text(encoding="utf-8")
        self.assertIn("DO_NOT_TOUCH_BACKTICK_FENCE", updated)
        self.assertIn("FAKE_NEXT_IN_FENCE", updated)
        self.assertIn("DO_NOT_TOUCH_TILDE_FENCE", updated)
        secs = loom.sections(updated)
        self.assertEqual(secs["waiting on the researcher"], "Nothing.")
        self.assertTrue(secs["next"].startswith("- ```python"))
        self.assertIn("Approved lr=1e-4.", secs["big picture"])
        self.assertFalse(loom.is_thread_waiting(loom.Thread(str(t))))

        self.ok("answer", "--home", str(t), "--next", "~~~sh\nrun()", "Second decision.")
        secs_tilde = loom.sections((t / "STATE.md").read_text(encoding="utf-8"))
        self.assertEqual(secs_tilde["waiting on the researcher"], "Nothing.")
        self.assertTrue(secs_tilde["next"].startswith("- ~~~sh"))

        # 3. Unclosed dangling fence in STATE.md (both in Big picture and custom section before missing standard
        #    sections) is closed before appending decision / missing standard sections.
        (t / "STATE.md").write_text("# State\n\n## Big picture\n```text\nunclosed snippet\n", encoding="utf-8")
        self.ok("answer", "--home", str(t), "Recover unclosed fence.")
        secs_unclosed = loom.sections((t / "STATE.md").read_text(encoding="utf-8"))
        self.assertIn("Recover unclosed fence.", secs_unclosed["big picture"])
        self.assertIn("Recover unclosed fence.", secs_unclosed["next"])
        self.assertEqual(secs_unclosed["waiting on the researcher"], "Nothing.")

        (t / "STATE.md").write_text("# State\n\n## Notes\n```text\nunclosed custom note\n", encoding="utf-8")
        self.ok("answer", "--home", str(t), "Recover custom unclosed fence.")
        secs_custom_unclosed = loom.sections((t / "STATE.md").read_text(encoding="utf-8"))
        self.assertIn("Recover custom unclosed fence.", secs_custom_unclosed["big picture"])
        self.assertIn("Recover custom unclosed fence.", secs_custom_unclosed["next"])
        self.assertEqual(secs_custom_unclosed["waiting on the researcher"], "Nothing.")

        # 3b. Hash collision while-loop: when both `X` and `X (answered)` are in forbidden_hashes, appends `(<date>-2)`.
        t_col = self.make_thread("t_ans_collision")
        self.set_state(t_col, big="Col.", next_step="Step X", asks="Pending?")
        loom.append_jsonl(t_col / ".loom" / "cycles.jsonl", {
            "n": 1, "ts": "2026-12-30T14:59:00Z", "kind": "waiting", "note": "Waiting on X.",
            "disk": 40, "next": loom._ops._next_step_hash("Step X (answered)", loom),
        })
        self.ok("answer", "--home", str(t_col), "--next", "Step X", "Go forward.")
        secs_col = loom.sections((t_col / "STATE.md").read_text(encoding="utf-8"))
        self.assertEqual(secs_col["next"], "Step X (answered) (2026-12-30-2)")

        # 4. FIFO, directory, and NUL-byte STATE.md are refused pre-lock (even if ThreadLock is held for NUL).
        for kind, maker, expected in (
            ("fifo", lambda p: os.mkfifo(p), "regular file"),
            ("dir", lambda p: p.mkdir(), "regular file"),
            ("nul", lambda p: p.write_bytes(b"## Big picture\nbin\x00data\n"), "STATE.md could not be read: contains NUL bytes"),
        ):
            with self.subTest(state_kind=kind):
                sp = t / "STATE.md"
                if sp.is_dir() and not sp.is_symlink():
                    sp.rmdir()
                else:
                    sp.unlink(missing_ok=True)
                maker(sp)
                held = loom.ThreadLock(loom.Thread(str(t))) if kind == "nul" else None
                if held is not None:
                    held.acquire({"pid": os.getpid(), "agent": "claude"})
                try:
                    t0 = time.monotonic()
                    rc, _, err = self.run_loom("answer", "--home", str(t), "Proceed cleanly.")
                    self.assertEqual(rc, 2, err)
                    self.assertIn(expected, err)
                    self.assertLess(time.monotonic() - t0, 2.0)
                finally:
                    if held is not None:
                        held.release()
                if sp.is_dir() and not sp.is_symlink():
                    sp.rmdir()
                else:
                    sp.unlink()

        # 5. cmd_answer serializes on .loom/done.lock (strictly ThreadLock -> done.lock).
        self.set_state(t, big="Ready.", next_step="Step 1.", asks="Pending?")
        lock_acquired = threading.Event()
        release_lock = threading.Event()
        answer_done = threading.Event()

        def _hold_done_lock():
            with pool_mod._exclusive_lock(t / ".loom" / "done.lock"):
                lock_acquired.set()
                release_lock.wait(timeout=5.0)

        holder = threading.Thread(target=_hold_done_lock)
        holder.start()
        self.assertTrue(lock_acquired.wait(timeout=2.0))
        res_box: list[tuple[int, str, str]] = []

        def _run_answer():
            res_box.append(self.run_loom("answer", "--home", str(t), "Unblock after done.lock."))
            answer_done.set()

        worker = threading.Thread(target=_run_answer)
        worker.start()
        self.assertFalse(answer_done.wait(timeout=0.15), "cmd_answer should wait for .loom/done.lock")
        release_lock.set()
        worker.join(timeout=5.0)
        holder.join(timeout=5.0)
        self.assertEqual(len(res_box), 1)
        self.assertEqual(res_box[0][0], 0, res_box[0][2])
        self.assertIn("Unblock after done.lock.", (t / "STATE.md").read_text(encoding="utf-8"))

    def test_history_symlink_fifo_corrupt_nan_and_gpu_zero(self):
        t = self.make_thread("t_hist_v128")
        ext = self.env_dir / "external_cycles.jsonl"
        ext.write_text(json.dumps({"n": 1, "ts": "2026-12-30T00:00:00Z", "kind": "principle", "note": "SECRET_EXT"}) + "\n", encoding="utf-8")

        cyc = t / ".loom" / "cycles.jsonl"
        # Symlink, FIFO, directory, corrupt JSON, non-UTF-8, NUL, and non-standard NaN are all refused cleanly.
        for kind, maker, expected in (
            ("symlink", lambda p: p.symlink_to(ext), "symlink"),
            ("fifo", lambda p: os.mkfifo(p), "regular file"),
            ("dir", lambda p: p.mkdir(), "regular file"),
            ("bad_json", lambda p: p.write_text("{broken\n", encoding="utf-8"), "corrupted"),
            ("bad_utf8", lambda p: p.write_bytes(b"\xff\xfe\n"), "corrupted"),
            ("nul", lambda p: p.write_bytes(b'{"n":1}\x00\n'), "corrupted"),
            ("nan", lambda p: p.write_text('{"n": 1, "duration_s": NaN}\n', encoding="utf-8"), "corrupted"),
        ):
            with self.subTest(cycles_kind=kind):
                if cyc.is_dir() and not cyc.is_symlink():
                    cyc.rmdir()
                else:
                    cyc.unlink(missing_ok=True)
                maker(cyc)
                t0 = time.monotonic()
                rc, out, err = self.run_loom("history", "--home", str(t))
                self.assertEqual(rc, 2, out + err)
                self.assertIn(expected, err)
                self.assertNotIn("SECRET_EXT", out + err)
                self.assertNotIn("Traceback", out + err)
                self.assertLess(time.monotonic() - t0, 2.0)
                if cyc.is_dir() and not cyc.is_symlink():
                    cyc.rmdir()
                else:
                    cyc.unlink()

        # Falsy integer gpu=0, n=None, n=0, gpu="none", and multiline note render cleanly in text and valid JSON.
        cyc.write_text(
            "\n".join([
                json.dumps({
                    "n": None, "ts": "2026-12-30T01:00:00Z", "kind": "principle",
                    "gpu": 0, "duration_s": 5.0, "note": "Line one\nLine two",
                }),
                json.dumps({
                    "n": 0, "ts": "2026-12-30T01:01:00Z", "kind": "detail",
                    "gpu": "none", "note": "Zero index none gpu.",
                }),
            ]) + "\n",
            encoding="utf-8",
        )
        out_txt = self.ok("history", "--home", str(t))
        lines_h = [ln for ln in out_txt.splitlines() if ln.strip()]
        self.assertEqual(len(lines_h), 2)
        self.assertIn("c?", lines_h[0])
        self.assertNotIn("cNone", lines_h[0])
        self.assertIn("gpu:0", lines_h[0])
        self.assertIn("Line one Line two", lines_h[0])
        self.assertTrue(lines_h[1].startswith("c0  "), lines_h[1])
        self.assertNotIn("gpu:none", lines_h[1])
        parsed = json.loads(self.ok("history", "--home", str(t), "--json"))
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["gpu"], 0)
        self.assertEqual(parsed[1]["n"], 0)

    def test_report_fifo_binary_symlink_csv_escaping_and_gpu_zero(self):
        pf = self.root / "pf_v128"
        pf.mkdir()
        t_good = self.make_thread("t_good", parent=pf)
        loom.append_jsonl(t_good / ".loom" / "cycles.jsonl", {
            "n": 1, "ts": "2026-12-30T01:00:00Z", "kind": "principle",
            "agent": "claude\nagent", "duration_s": 12.0, "gpu": 0,
            "note": "Ran GPU 0 baseline.", "disk": 40, "next": "n1",
        })
        (t_good / ".loom" / "last_run.json").write_text(
            json.dumps({
                "ts": "2026-12-30T01:01:00Z", "exit_code": 1,
                "reason": 'err, "quoted"\nsecond line', "last_cycle_n": 1,
            }) + "\n",
            encoding="utf-8",
        )
        t_comma = self.make_thread("t,comma", parent=pf)
        t_fifo_state = self.make_thread("t_fifo_state", parent=pf)
        (t_fifo_state / "STATE.md").unlink()
        os.mkfifo(t_fifo_state / "STATE.md")

        t_fifo_charter = self.make_thread("t_fifo_charter", parent=pf)
        (t_fifo_charter / "CHARTER.md").unlink()
        os.mkfifo(t_fifo_charter / "CHARTER.md")

        t_dang = self.make_thread("t_dangling_charter", parent=pf)
        (t_dang / "CHARTER.md").unlink()
        (t_dang / "CHARTER.md").symlink_to(self.env_dir / "nonexistent_charter.md")

        t_bin = self.make_thread("t_bin_charter", parent=pf)
        (t_bin / "CHARTER.md").write_bytes(b"\xff\xfe\x00binary")

        t_nul = self.make_thread("t_nul_state", parent=pf)
        (t_nul / "STATE.md").write_bytes(b"## Big picture\n\x00nul\n")

        t_sym_cyc = self.make_thread("t_sym_cycles", parent=pf)
        (t_sym_cyc / ".loom" / "cycles.jsonl").symlink_to(t_good / ".loom" / "cycles.jsonl")

        # Symlinked subdirectory inside portfolio is skipped (not duplicated).
        (pf / "link_to_good").symlink_to(t_good)

        t0 = time.monotonic()
        rc_j, out_j, err_j = self.run_loom("report", str(pf), "--json")
        self.assertEqual(rc_j, 1, err_j)
        self.assertLess(time.monotonic() - t0, 3.0)
        data = json.loads(out_j)
        by_name = {r["thread"]: r for r in data["threads"]}
        self.assertNotIn("link_to_good", by_name)
        self.assertEqual(by_name["t_good"]["total_gpu_seconds"], 12.0)
        self.assertEqual(by_name["t_good"]["agents"], ["claude agent"])
        self.assertEqual(by_name["t_good"]["last_stop_reason"], 'err, "quoted"\nsecond line')
        self.assertEqual(by_name["t,comma"]["status"], "idle")
        self.assertEqual(by_name["t_fifo_state"]["status"], "idle")
        for bad_name in ("t_fifo_charter", "t_dangling_charter", "t_bin_charter", "t_nul_state", "t_sym_cycles"):
            self.assertEqual(by_name[bad_name]["status"], "error", f"{bad_name}: {by_name[bad_name]}")

        # CSV RFC 4180 escaping round-trips commas, quotes, and embedded newlines cleanly.
        rc_c, out_c, err_c = self.run_loom("report", str(pf), "--csv")
        self.assertEqual(rc_c, 1, err_c)
        parsed_csv = list(csv.DictReader(io.StringIO(out_c)))
        self.assertEqual(len(parsed_csv), len(data["threads"]))
        csv_by_name = {r["thread"]: r for r in parsed_csv}
        self.assertIn("t,comma", csv_by_name)
        self.assertEqual(csv_by_name["t_good"]["last_stop_reason"], 'err, "quoted"\nsecond line')
        self.assertEqual(loom._ops._concrete_gpu_count(0, loom), 1)

        # Rollback resets work_nexts oscillation tracking in _collect_thread_metrics.
        t_rb_osc = self.make_thread("t_rb_osc", parent=pf)
        for rec in (
            {"n": 1, "ts": "2026-12-30T02:00:00Z", "kind": "principle", "next": "hashA", "note": "A1"},
            {"n": 2, "ts": "2026-12-30T02:01:00Z", "kind": "rollback", "rollback_to": 1, "next": "hashA", "note": "RB"},
            {"n": 3, "ts": "2026-12-30T02:02:00Z", "kind": "principle", "next": "hashA", "note": "A2"},
        ):
            loom.append_jsonl(t_rb_osc / ".loom" / "cycles.jsonl", rec)
        rep_rb = json.loads(self.ok("report", str(t_rb_osc), "--json"))
        self.assertEqual(rep_rb["threads"][0]["oscillations"], 0)

        # `loom doctor --home` on FIFO or dangling-symlink CHARTER.md fails thread_config (never silently skips).
        for bad_dir in (t_fifo_charter, t_dang):
            rc_doc, out_doc, _ = self.run_loom("doctor", "--home", str(bad_dir), "--json")
            self.assertEqual(rc_doc, 1, out_doc)
            doc = json.loads(out_doc)
            self.assertFalse(doc["ok"])
            self.assertEqual({c["name"]: c for c in doc["checks"]}["thread_config"]["status"], "fail")

    def test_rollback_fifo_at_restore_path_never_deadlocks(self):
        repo = self.root / "rb_fifo_repo"
        repo.mkdir()
        self.init_git_repo(repo)
        auto_cfg = "[cycle]\nauto_commit = true\n" + self.limits
        t = self.make_thread("t_rb_fifo", parent=repo, config_text=auto_cfg)

        (t / "model.py").write_text("v = 1\n", encoding="utf-8")
        self.set_state(t, next_step="Step 2.")
        self.ok("done", "--home", str(t), "principle", "Committed baseline model.py.")

        (t / "model.py").unlink()
        os.mkfifo(t / "model.py")

        t0 = time.monotonic()
        dry = self.ok("rollback", "--home", str(t), "1", "--dry-run")
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertIn("model.py", dry)

        t1 = time.monotonic()
        rb = self.ok("rollback", "--home", str(t), "1")
        self.assertLess(time.monotonic() - t1, 2.0)
        self.assertIn("restored 1", rb)
        self.assertTrue((t / "model.py").is_file())
        self.assertEqual((t / "model.py").read_text(encoding="utf-8"), "v = 1\n")

        # Direct _validate_restore_symlink checks: empty/NUL targets and resolved protected target via in-tree symlink.
        t_res = t.resolve()
        sealed_low = {"charter.md", "loom.toml"}
        for bad_link in ("", "a\x00b"):
            with self.assertRaises(loom._ops.OpsError) as cm_bad:
                loom._ops._validate_restore_symlink("link", bad_link, t_res / "link", t_res, sealed_low, set(), False)
            self.assertIn("invalid symlink", str(cm_bad.exception))
        (t / "sub_dot").symlink_to(".")
        try:
            with self.assertRaises(loom._ops.OpsError) as cm_prot:
                loom._ops._validate_restore_symlink(
                    "link", "sub_dot/CHARTER.md", t_res / "link", t_res, sealed_low, set(), False,
                )
            self.assertIn("protected file", str(cm_prot.exception))
        finally:
            (t / "sub_dot").unlink()

        # Pool primitive guards: _probe_lock/_read_json nofollow, _valid_gpu_id regex, _finite_nonneg bool, empty acquire_static.
        pdir = self.env_dir / "pool_v128_guards"
        pdir.mkdir()
        ext_lock = self.env_dir / "ext_held.lock"
        ext_lock.write_text('{"pid": 123}\n', encoding="utf-8")
        sym_lock = pdir / "gpu-0.lock"
        sym_lock.symlink_to(ext_lock)
        with ext_lock.open("r+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                self.assertIsNotNone(pool_mod._probe_lock(ext_lock, {"pid": "?"}))
                self.assertIsNone(pool_mod._probe_lock(sym_lock, {"pid": "?"}))
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        self.assertEqual(pool_mod._read_json(ext_lock), {"pid": 123})
        self.assertEqual(pool_mod._read_json(sym_lock), {})
        self.assertFalse(pool_mod._valid_gpu_id("0;rm"))
        self.assertFalse(pool_mod._valid_gpu_id("gpu 0"))
        self.assertTrue(pool_mod._valid_gpu_id("GPU-0_a:1.0"))
        self.assertEqual(pool_mod._finite_nonneg(True), 0.0)
        self.assertEqual(pool_mod._finite_nonneg(False), 0.0)
        with self.assertRaises(pool_mod.PoolError):
            pool_mod.acquire_static("", pdir, {})

    def test_install_sh_v128_flags_symlinks_spaces_ordering_and_missing_python(self):
        # 1. --help / -h exits 0 with usage; 0 agents or `--hooks` alone exits non-zero with usage.
        for hflag in ("-h", "--help"):
            res_h = self._run_install(hflag)
            self.assertEqual(res_h.returncode, 0, res_h.stderr)
            self.assertIn("usage:", res_h.stdout)
        for empty_args in ((), ("--hooks",)):
            res_e = self._run_install(*empty_args)
            self.assertNotEqual(res_e.returncode, 0)
            self.assertIn("usage:", res_e.stderr)
        self.assertFalse((self.fake_home / ".claude").exists())

        # 2. Unknown flags starting with '-' report "unknown option" (not "unknown agent") before mutating disk.
        for bad_opt in ("--bogus", "-x", "--bogus/dir"):
            res_opt = self._run_install("claude", bad_opt)
            self.assertNotEqual(res_opt.returncode, 0)
            self.assertIn("unknown option", res_opt.stderr)
            self.assertNotIn("unknown agent", res_opt.stderr)
        self.assertFalse((self.fake_home / ".claude").exists())

        # 3. Pre-validation prevents partial install on invalid later agent, and unset HOME prints clean single error.
        res_partial = self._run_install("claude", "not_an_agent")
        self.assertNotEqual(res_partial.returncode, 0)
        self.assertIn("unknown agent", res_partial.stderr)
        self.assertFalse((self.fake_home / ".claude").exists())

        res_nohome = self._run_install("claude", env_override={"HOME": ""})
        self.assertNotEqual(res_nohome.returncode, 0)
        self.assertIn("HOME must be set", res_nohome.stderr)
        self.assertNotIn("unknown agent", res_nohome.stderr)

        # 4. Missing python3 with --hooks fails cleanly up front BEFORE installing files.
        no_py_bin = self.env_dir / "no_py_bin"
        no_py_bin.mkdir()
        for tool in ("bash", "dirname", "mkdir", "chmod", "cp", "find", "rm", "mv", "mktemp"):
            found = shutil.which(tool)
            if found:
                (no_py_bin / tool).symlink_to(found)
        res_nopy = self._run_install("claude", "--hooks", env_override={"PATH": str(no_py_bin)})
        self.assertNotEqual(res_nopy.returncode, 0)
        self.assertIn("python3 not found", res_nopy.stderr)
        self.assertFalse((self.fake_home / ".claude" / "skills" / "loom").exists())

        # Without --hooks, custom install succeeds even without python3 in PATH.
        spaced_dir = self.env_dir / "my custom skills dir"
        res_space = self._run_install(str(spaced_dir), env_override={"PATH": str(no_py_bin)})
        self.assertEqual(res_space.returncode, 0, res_space.stderr)
        self.assertTrue((spaced_dir / "loom" / "scripts" / "loom.py").is_file())

        # 5. --hooks before agent name (`--hooks claude`) installs both skill and hooks cleanly.
        res_order = self._run_install("--hooks", "claude")
        self.assertEqual(res_order.returncode, 0, res_order.stderr)
        self.assertTrue((self.fake_home / ".claude" / "skills" / "loom" / "scripts" / "loom.py").is_file())
        self.assertTrue((self.fake_home / ".claude" / "settings.json").is_file())

        # 6. Symlinked $target (valid or dangling), non-dir $target, dangling symlink $dir, and file $dir are refused.
        outside_keep = self.env_dir / "outside_keep"
        outside_keep.mkdir()
        (outside_keep / "important.txt").write_text("KEEP\n", encoding="utf-8")

        sym_parent = self.env_dir / "sym_target_parent"
        sym_parent.mkdir()
        (sym_parent / "loom").symlink_to(outside_keep)
        res_sym_t = self._run_install(str(sym_parent))
        self.assertNotEqual(res_sym_t.returncode, 0)
        self.assertIn("symlink install target", res_sym_t.stderr)
        self.assertEqual((outside_keep / "important.txt").read_text(encoding="utf-8"), "KEEP\n")

        (sym_parent / "loom").unlink()
        (sym_parent / "loom").symlink_to(self.env_dir / "dangling_target")
        res_dang_t = self._run_install(str(sym_parent))
        self.assertNotEqual(res_dang_t.returncode, 0)
        self.assertIn("symlink install target", res_dang_t.stderr)

        (sym_parent / "loom").unlink()
        (sym_parent / "loom").write_text("not a dir\n", encoding="utf-8")
        res_file_t = self._run_install(str(sym_parent))
        self.assertNotEqual(res_file_t.returncode, 0)
        self.assertIn("non-directory install target", res_file_t.stderr)

        dang_dir = self.env_dir / "dangling_install_dir"
        dang_dir.symlink_to(self.env_dir / "missing_install_dest")
        res_dang_d = self._run_install(str(dang_dir))
        self.assertNotEqual(res_dang_d.returncode, 0)
        self.assertIn("dangling symlink", res_dang_d.stderr)

        file_dir = self.env_dir / "regular_file_as_dir"
        file_dir.write_text("x\n", encoding="utf-8")
        res_file_d = self._run_install(str(file_dir))
        self.assertNotEqual(res_file_d.returncode, 0)
        self.assertIn("not a directory", res_file_d.stderr)

        # 7. `--` terminates options so a dash-prefixed relative path works cleanly.
        dash_base = self.env_dir / "dash_base"
        dash_base.mkdir()
        res_dash = self._run_install("--", "-weird/skills", cwd=dash_base)
        self.assertEqual(res_dash.returncode, 0, res_dash.stderr)
        self.assertTrue((dash_base / "-weird" / "skills" / "loom" / "scripts" / "loom.py").is_file())


if __name__ == "__main__":
    unittest.main()
