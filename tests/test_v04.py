"""End-to-end unit and integration tests for Loom v0.4 Framework Harness upgrades.

Standard library only (Python 3.11+): python3 -m unittest discover -s tests -v
Tests all 5 v0.4 capabilities against the real loom/pool/agents/hooks modules:
  1. Dynamic shared GPU pool (OS flock) & portfolio commands (`loom up`/`watch`/`stop`)
  2. Cycle-diff mechanical enforcement (`stepback`, `cleanup`, `diff` deltas, `verify_cmd`)
  3. Optional git checkpointing (`auto_commit = true`) with user-state safety
  4. Native interactive lifecycle hooks (`loom hooks` PreToolUse / Stop / SessionStart)
  5. Shared provider rate-limit cooldown pool (`~/.loom/cooldown.json`)
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "loom" / "scripts"
LOOM_SCRIPT = SCRIPTS / "loom.py"
HOOKS_SCRIPT = SCRIPTS / "hooks.py"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v04_{name}", SCRIPTS / f"{name}.py")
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


class V04Base(unittest.TestCase):
    limits = "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env_tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.env_dir = Path(self._env_tmp.name)
        self._cwd = os.getcwd()
        self._env_backup = dict(os.environ)
        os.chdir(self.root)
        for key in ("LOOM_HOME", "LOOM_NOW", "LOOM_GPU", "LOOM_GPU_POOL", "LOOM_COOLDOWN_SECONDS",
                    "LOOM_AGENTS_FILE", "LOOM_GPU_IGNORE_UTIL"):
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

    def make_thread(self, name: str | None = None, *, config_text: str | None = None, seal: bool = True) -> Path:
        folder = (self.root / name) if name else self.root
        self.ok("init", str(folder))
        charter = re.sub(r"<[^>]+>", f"Research objective for {folder.name}.", loom.CHARTER_TEMPLATE)
        (folder / "CHARTER.md").write_text(charter, encoding="utf-8")
        (folder / "loom.toml").write_text(self.limits if config_text is None else config_text, encoding="utf-8")
        if seal:
            self.ok("seal", "--home", str(folder))
        return folder

    def set_state(self, folder: Path, *, big="On track.", next_step: str | None = None, asks="Nothing."):
        self.steps += 1
        nxt = f"Step {self.steps}." if next_step is None else next_step
        (folder / "STATE.md").write_text(STATE_TPL.format(big=big, next=nxt, asks=asks), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Dynamic Shared GPU Pool & Portfolio Control (`loom up` / `watch` / `stop`)
# ---------------------------------------------------------------------------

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


class TestDynamicGpuPoolAndPortfolio(V04Base):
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
                time.sleep(0.35)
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


# ---------------------------------------------------------------------------
# 2. Cycle-Diff Mechanical Enforcement & Optional `verify_cmd` Gate
# ---------------------------------------------------------------------------

class TestCycleDiffAndVerifyGate(V04Base):
    def test_stepback_rejects_code_edits_and_accepts_reverted_state_only(self):
        t = self.make_thread("t_sb_diff")
        (t / "train.py").write_text("x = 1\n", encoding="utf-8")
        self.set_state(t)
        self.ok("done", "--home", str(t), "principle", "Created initial training script.")

        for _ in range(3):
            self.set_state(t)
            self.ok("done", "--home", str(t), "principle", "Evaluated seed in training script.")

        # Cycle 5 is stepback. Editing train.py MUST be rejected mechanically.
        (t / "train.py").write_text("x = 2\n", encoding="utf-8")
        self.set_state(t)
        code, out = self.run_loom("done", "--home", str(t), "stepback", "Claimed stepback while editing train.py.")
        self.assertEqual(code, 1, out)
        self.assertIn("allow no code changes", out)
        self.assertIn("train.py", out)

        # Adding a new .sh script during stepback MUST also be rejected.
        (t / "train.py").write_text("x = 1\n", encoding="utf-8")
        (t / "run.sh").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        code2, out2 = self.run_loom("done", "--home", str(t), "stepback", "Added script during stepback.")
        self.assertEqual(code2, 1, out2)
        self.assertIn("run.sh", out2)

        # Removing the added script and keeping only STATE.md + plain note passes cleanly.
        (t / "run.sh").unlink()
        (t / "notes.txt").write_text("Scratch reflection note.\n", encoding="utf-8")
        self.ok("done", "--home", str(t), "stepback", "Re-read charter and simplified next step.")
        last = loom.Thread(str(t)).cycles()[-1]
        self.assertEqual(last["kind"], "stepback")
        self.assertEqual(last["diff"]["code_changed"], 0)

    def test_cleanup_verifies_reduction_blocks_noop_and_swap_and_records_deltas(self):
        t = self.make_thread("t_clean", config_text="[budget]\nfiles = 3\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n")
        for i in range(4):
            (t / f"m{i}.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
        self.set_state(t)
        # First failed `done principle` establishes cleanup_baseline.json at 4 files.
        code_over, out_over = self.run_loom("done", "--home", str(t), "principle", "Exceeded file budget.")
        self.assertEqual(code_over, 1, out_over)
        self.assertTrue((t / ".loom" / "cleanup_baseline.json").is_file())

        # File swap (remove 2, add 1 brand new file) under cleanup_baseline is rejected because added > 0.
        (t / "m2.py").unlink()
        (t / "m3.py").unlink()
        (t / "merged_new.py").write_text("a = 1\n", encoding="utf-8")
        code_swap, out_swap = self.run_loom("done", "--home", str(t), "cleanup", "Swapped files instead of only deleting.")
        self.assertEqual(code_swap, 1, out_swap)
        self.assertIn("Cleanup cannot add new files", out_swap)

        # Remove merged_new.py -> net reduction from 4 files to 2 files -> accepted & baseline cleared.
        (t / "merged_new.py").unlink()
        self.ok("done", "--home", str(t), "cleanup", "Deleted redundant modules m2 and m3.")
        self.assertFalse((t / ".loom" / "cleanup_baseline.json").exists())

        # Now do a no-op cleanup (nothing reduced at all) -> MUST be rejected!
        self.set_state(t)
        code_noop, out_noop = self.run_loom("done", "--home", str(t), "cleanup", "Pretended to clean without changing anything.")
        self.assertEqual(code_noop, 1, out_noop)
        self.assertIn("measurably reduce something", out_noop)

        # Shortening code inside m0.py counts as real reduction and records exact difflib stats.
        (t / "m0.py").write_text("a = 1\n", encoding="utf-8")
        self.ok("done", "--home", str(t), "cleanup", "Trimmed dead code from m0.py.")
        diff = loom.Thread(str(t)).cycles()[-1]["diff"]
        self.assertEqual(diff["modified"], 1)
        self.assertEqual(diff["lines_deleted"], 1)
        self.assertEqual(diff["loc_delta"], -1)
        self.assertLess(diff["bytes_delta"], 0)
        self.assertIn("-1 LOC", self.ok("brief", "--home", str(t)))

    def test_verify_cmd_gate_blocks_failures_and_timeouts_and_passes_clean_finish(self):
        t = self.make_thread("t_verify")
        # Config validation rejects bad verify_cmd and verify_timeout_seconds on seal.
        for bad_cfg in (
            '[cycle]\nverify_cmd = "   "\n',
            "[cycle]\nverify_cmd = []\n",
            "[cycle]\nverify_cmd = true\n",
            "[cycle]\nverify_timeout_seconds = -1\n",
        ):
            (t / "loom.toml").write_text(self.limits + bad_cfg, encoding="utf-8")
            code, _ = self.run_loom("seal", "--home", str(t))
            self.assertEqual(code, 2)

        # Shell string verify_cmd that checks for results/ok.txt
        (t / "loom.toml").write_text(
            self.limits + '[cycle]\nverify_cmd = "test -f results/ok.txt && echo VERIFIED"\n',
            encoding="utf-8",
        )
        self.ok("seal", "--home", str(t))
        self.assertIn("Finish gate:", self.ok("brief", "--home", str(t)))

        # Without results/ok.txt, `done finished` is blocked!
        self.set_state(t, next_step="None.")
        code_fail, out_fail = self.run_loom("done", "--home", str(t), "finished", "Claimed finished before artifact exists.")
        self.assertEqual(code_fail, 1, out_fail)
        self.assertIn("verify_cmd failed", out_fail)
        self.assertEqual(loom.Thread(str(t)).cycles(), [])

        # Timeout gate kills slow verify_cmd cleanly and blocks finish.
        (t / "loom.toml").write_text(
            self.limits
            + f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, "-c", "import time; time.sleep(10)"]\n'
              "verify_timeout_seconds = 0.25\n",
            encoding="utf-8",
        )
        self.ok("seal", "--home", str(t))
        t0 = time.monotonic()
        code_to, out_to = self.run_loom("done", "--home", str(t), "finished", "Timed out verify gate.")
        self.assertEqual(code_to, 1, out_to)
        self.assertIn("verify_cmd timed out", out_to)
        self.assertLess(time.monotonic() - t0, 4.0)

        # Passing verify_cmd records verified=True and closes finished cleanly.
        (t / "loom.toml").write_text(
            self.limits + '[cycle]\nverify_cmd = "test -f results/ok.txt && test -n \\"$LOOM_ROOT\\""\n',
            encoding="utf-8",
        )
        self.ok("seal", "--home", str(t))
        (t / "results").mkdir()
        (t / "results" / "ok.txt").write_text("ok\n", encoding="utf-8")
        self.ok("done", "--home", str(t), "finished", "Verified results/ok.txt and met Done when.")
        last = loom.Thread(str(t)).cycles()[-1]
        self.assertEqual(last["kind"], "finished")
        self.assertTrue(last["verified"])

    def test_cleanup_allows_folder_flattening_blocks_unflagged_additions_prunes_cache_and_makefile(self):
        # 1. Folder flattening during cleanup is accepted (depth reduced, file_count/code_bytes <= before).
        t = self.make_thread(
            "t_flat",
            config_text='ignore = ["data/"]\n[budget]\nfiles = 5\ndepth = 1\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n',
        )
        (t / "data").mkdir()
        (t / "data" / "raw.csv").write_text("x,y\n1,2\n", encoding="utf-8")
        # Trailing slash in ignore = ["data/"] is normalized so data/raw.csv is ignored.
        self.assertEqual(loom.Thread(str(t)).files(), [])

        deep = t / "a" / "b" / "model.py"
        deep.parent.mkdir(parents=True)
        deep.write_text("x = 1\n", encoding="utf-8")
        self.set_state(t)
        code_over, out_over = self.run_loom("done", "--home", str(t), "principle", "Placed model too deep.")
        self.assertEqual(code_over, 1, out_over)
        self.assertIn("2 levels deep", out_over)

        # Flattening PLUS sneaking an extra new file MUST still be refused.
        deep.rename(t / "model.py")
        (t / "extra.py").write_text("y = 2\n", encoding="utf-8")
        code_sneak, out_sneak = self.run_loom("done", "--home", str(t), "cleanup", "Flattened while sneaking extra.py.")
        self.assertEqual(code_sneak, 1, out_sneak)
        self.assertIn("Cleanup cannot add new files", out_sneak)

        # Pure flatten (a/b/model.py -> model.py) succeeds cleanly!
        (t / "extra.py").unlink()
        self.ok("done", "--home", str(t), "cleanup", "Flattened nested a/b/model.py to root.")

        # 2. Even without cleanup_baseline.json, adding new code files while trimming STATE.md is refused.
        (t / "STATE.md").write_text(
            "# State\n\n## Big picture\nLine 1.\nLine 2.\nLine 3.\n\n## Next\nNext A.\n\n## Waiting on the researcher\nNothing.\n",
            encoding="utf-8",
        )
        self.ok("done", "--home", str(t), "principle", "Expanded state before unflagged cleanup test.")
        (t / "sneaky.py").write_text("z = 999\n" * 10, encoding="utf-8")
        (t / "STATE.md").write_text(
            "# State\n\n## Big picture\nLine 1.\n\n## Next\nNext B.\n\n## Waiting on the researcher\nNothing.\n",
            encoding="utf-8",
        )
        code_unflag, out_unflag = self.run_loom("done", "--home", str(t), "cleanup", "Added code while shortening state.")
        self.assertEqual(code_unflag, 1, out_unflag)
        self.assertIn("Cleanup cannot add new files", out_unflag)
        (t / "sneaky.py").unlink()

        # 3. Snapshot cache prunes stale SHAs across edits instead of growing unboundedly.
        for idx in range(3):
            (t / "model.py").write_text(f"x = {idx + 10}\n", encoding="utf-8")
            self.set_state(t)
            self.ok("done", "--home", str(t), "principle", f"Updated model iteration {idx}.")
        cached_files = list((t / ".loom" / "snapshot_cache").glob("*.txt"))
        self.assertEqual(len(cached_files), 1)

        # 4. Stepback rejects Makefile edits (extensionless build file).
        (t / "Makefile").write_text("all:\n\tpython3 model.py\n", encoding="utf-8")
        self.set_state(t)
        code_mk, out_mk = self.run_loom("done", "--home", str(t), "stepback", "Edited Makefile during stepback.")
        self.assertEqual(code_mk, 1, out_mk)
        self.assertIn("Makefile", out_mk)
        (t / "Makefile").unlink()
        self.ok("done", "--home", str(t), "stepback", "Re-read charter without code or Makefile edits.")


# ---------------------------------------------------------------------------
# 3. Optional Git Checkpointing (`auto_commit = true`)
# ---------------------------------------------------------------------------

class TestGitCheckpointing(V04Base):
    def _git(self, cwd: Path, *args: str) -> subprocess.CompletedProcess:
        res = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"git {args} failed: {res.stderr}")
        return res

    def test_auto_commit_unborn_repo_exclusions_and_rollback(self):
        t = self.make_thread(
            "t_git",
            config_text=self.limits + "[cycle]\nauto_commit = true\n",
        )
        self._git(t, "init")
        (t / "model.py").write_text("lr = 0.1\n", encoding="utf-8")
        (t / "scratch" / "junk.bin").write_bytes(b"scratch")
        (t / "checkpoints").mkdir()
        (t / "checkpoints" / "w.pt").write_bytes(b"weights")
        self.set_state(t)
        out1 = self.ok("done", "--home", str(t), "principle", "Trained baseline model with lr=0.1.")
        self.assertIn("[commit ", out1)
        sha1 = loom.Thread(str(t)).cycles()[-1]["commit"]
        self.assertRegex(sha1, r"^[0-9a-f]{7,}$")

        # Verify commit message and strict exclusions (.loom, scratch, checkpoints never committed).
        msg1 = self._git(t, "log", "-1", "--format=%s").stdout.strip()
        self.assertEqual(msg1, "loom: cycle 1 (principle)")
        tracked = set(self._git(t, "ls-files").stdout.splitlines())
        self.assertIn("model.py", tracked)
        self.assertIn("STATE.md", tracked)
        for excluded in ("scratch/junk.bin", "checkpoints/w.pt", ".loom/cycles.jsonl", ".loom/snapshot.json"):
            self.assertNotIn(excluded, tracked)

        # Cycle 2 edits model.py -> commits cleanly -> rollback to sha1 restores lr = 0.1 in 1 second.
        (t / "model.py").write_text("lr = 0.01\n", encoding="utf-8")
        self.set_state(t)
        self.ok("done", "--home", str(t), "principle", "Lowered learning rate to 0.01.")
        self.assertEqual((t / "model.py").read_text(), "lr = 0.01\n")
        self._git(t, "checkout", sha1, "--", "model.py")
        self.assertEqual((t / "model.py").read_text(), "lr = 0.1\n")

    def test_auto_commit_never_clobbers_staged_index_or_in_progress_merge(self):
        t = self.make_thread("t_git_safe", config_text=self.limits + "[cycle]\nauto_commit = true\n")
        self._git(t, "init")
        self._git(t, "config", "user.name", "Researcher")
        self._git(t, "config", "user.email", "r@example.com")
        (t / "init.py").write_text("x = 1\n", encoding="utf-8")
        self._git(t, "add", "init.py", "CHARTER.md", "STATE.md", "loom.toml")
        self._git(t, "commit", "-m", "initial")

        # User manually stages a file -> auto_commit MUST skip and preserve user's staged index!
        (t / "user_staged.py").write_text("draft = 1\n", encoding="utf-8")
        self._git(t, "add", "user_staged.py")
        self.set_state(t)
        out = self.ok("done", "--home", str(t), "principle", "Worked while user had staged file.")
        self.assertIn("pre-existing staged changes", out)
        self.assertIn("user_staged.py", self._git(t, "diff", "--cached", "--name-only").stdout)
        self.assertNotIn("commit", loom.Thread(str(t)).cycles()[-1])

        # Unstage user file, simulate MERGE_HEAD -> auto_commit MUST skip safely!
        self._git(t, "reset", "-q")
        (t / ".git" / "MERGE_HEAD").write_text("0" * 40 + "\n", encoding="utf-8")
        self.set_state(t)
        out2 = self.ok("done", "--home", str(t), "principle", "Worked during simulated merge.")
        self.assertIn("MERGE_HEAD", out2)
        (t / ".git" / "MERGE_HEAD").unlink()

    def test_auto_commit_sibling_threads_in_shared_repo_and_non_git_warning(self):
        # Non-git thread warns cleanly without failing cycle closure.
        t_nogit = self.make_thread("no_git", config_text=self.limits + "[cycle]\nauto_commit = true\n")
        self.set_state(t_nogit)
        out_ng = self.ok("done", "--home", str(t_nogit), "principle", "Closed cycle outside git.")
        self.assertIn("not inside a git repository", out_ng)

        # Shared parent git repo with two sibling threads + unrelated parent README edit.
        repo = self.root / "shared_repo"
        repo.mkdir()
        self._git(repo, "init")
        self._git(repo, "config", "user.name", "Researcher")
        self._git(repo, "config", "user.email", "r@example.com")
        (repo / "README.md").write_text("# Shared\n", encoding="utf-8")
        self._git(repo, "add", "README.md")
        self._git(repo, "commit", "-m", "root init")

        t1 = self.make_thread("shared_repo/alpha", config_text=self.limits + "[cycle]\nauto_commit = true\n")
        t2 = self.make_thread("shared_repo/beta", config_text=self.limits + "[cycle]\nauto_commit = true\n")
        (t1 / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t2 / "b.py").write_text("b = 1\n", encoding="utf-8")
        (repo / "README.md").write_text("# Shared dirty edit\n", encoding="utf-8")
        self.set_state(t1)
        self.set_state(t2)

        # Run sibling thread commits concurrently to exercise loom-commit.lock serialization.
        errors: list[str] = []

        def run_done(folder: Path):
            proc = subprocess.run(
                [sys.executable, str(LOOM_SCRIPT), "done", "--home", str(folder),
                 "principle", f"Committed {folder.name} changes cleanly."],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                errors.append(proc.stdout + proc.stderr)

        th1 = threading.Thread(target=run_done, args=(t1,))
        th2 = threading.Thread(target=run_done, args=(t2,))
        th1.start()
        th2.start()
        th1.join(timeout=15)
        th2.join(timeout=15)
        self.assertEqual(errors, [])

        tracked = set(self._git(repo, "ls-files").stdout.splitlines())
        self.assertIn("alpha/a.py", tracked)
        self.assertIn("beta/b.py", tracked)
        # Unrelated parent repo working-tree edit must remain unstaged/uncommitted.
        self.assertIn("README.md", self._git(repo, "diff", "--name-only").stdout)

        # If the user stages README.md in the parent repo, auto_commit in alpha MUST skip and preserve it.
        self._git(repo, "add", "README.md")
        (t1 / "a.py").write_text("a = 2\n", encoding="utf-8")
        self.set_state(t1)
        out_staged = self.ok("done", "--home", str(t1), "principle", "Worked while parent README was staged.")
        self.assertIn("pre-existing staged changes", out_staged)
        self.assertIn("README.md", self._git(repo, "diff", "--cached", "--name-only").stdout)

    def test_auto_commit_tricky_filenames_worktree_embedded_repo_and_rollback(self):
        t = self.make_thread(
            "t_git_edge",
            config_text='ignore = ["data/"]\n[cycle]\nauto_commit = true\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n',
        )
        self._git(t, "init")
        self._git(t, "config", "user.name", "Researcher")
        self._git(t, "config", "user.email", "r@example.com")
        (t / 'my file "1".py').write_text("a = 1\n", encoding="utf-8")
        (t / "café.py").write_text("b = 2\n", encoding="utf-8")
        (t / "data").mkdir()
        (t / "data" / "dump.csv").write_text("1,2\n", encoding="utf-8")
        vendor = t / "vendor_repo"
        vendor.mkdir()
        self._git(vendor, "init")
        (vendor / "lib.py").write_text("v = 1\n", encoding="utf-8")

        real_run = subprocess.run

        def fail_git_commit(cmd, *args, **kwargs):
            if isinstance(cmd, list) and "commit" in cmd:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="simulated commit failure\n")
            return real_run(cmd, *args, **kwargs)

        # Simulated git commit failure on unborn HEAD must unstage cleanly.
        self.set_state(t)
        with mock.patch.object(loom.subprocess, "run", side_effect=fail_git_commit):
            out_unborn = self.ok("done", "--home", str(t), "principle", "Failed commit on unborn HEAD.")
        self.assertIn("auto_commit failed", out_unborn)
        self.assertEqual(self._git(t, "ls-files", "--stage").stdout.strip(), "")

        # Normal commit handles spaces/quotes/unicode while skipping data/ and embedded vendor_repo/.
        self.set_state(t)
        out_ok = self.ok("done", "--home", str(t), "principle", "Committed tricky filenames cleanly.")
        self.assertIn("[commit ", out_ok)
        tracked = set(self._git(t, "ls-files", "-z").stdout.split("\x00"))
        self.assertIn('my file "1".py', tracked)
        self.assertIn("café.py", tracked)
        self.assertNotIn("data/dump.csv", tracked)
        self.assertFalse(any("vendor_repo" in p for p in tracked))

        # Simulated git commit failure on normal HEAD (with deletion + addition) must unstage cleanly.
        (t / "café.py").unlink()
        (t / "added.py").write_text("c = 3\n", encoding="utf-8")
        self.set_state(t)
        with mock.patch.object(loom.subprocess, "run", side_effect=fail_git_commit):
            out_norm = self.ok("done", "--home", str(t), "principle", "Failed commit on normal HEAD.")
        self.assertIn("auto_commit failed", out_norm)
        self.assertEqual(self._git(t, "diff", "--cached", "--name-only").stdout.strip(), "")

        # Normal commit records deletion and addition; worktree also commits cleanly.
        self.set_state(t)
        self.ok("done", "--home", str(t), "principle", "Committed deletion and new file.")
        tracked2 = set(self._git(t, "ls-files", "-z").stdout.split("\x00"))
        self.assertNotIn("café.py", tracked2)
        self.assertIn("added.py", tracked2)

        wt = self.root / "t_git_wt"
        self._git(t, "worktree", "add", "-b", "wt-branch", str(wt))
        self.ok("seal", "--home", str(wt))
        (wt / "wt_only.py").write_text("w = 1\n", encoding="utf-8")
        self.set_state(wt)
        out_wt = self.ok("done", "--home", str(wt), "principle", "Committed cycle inside git worktree.")
        self.assertIn("[commit ", out_wt)
        self.assertIn("wt_only.py", self._git(wt, "ls-files").stdout.splitlines())

    def test_auto_commit_ignores_gpgsign_precommit_hooks_secrets_and_serializes_done_lock(self):
        t = self.make_thread(
            "t_git_hard",
            config_text=self.limits + "[cycle]\nauto_commit = true\n",
        )
        self._git(t, "init")
        self._git(t, "config", "user.name", "Researcher")
        self._git(t, "config", "user.email", "r@example.com")
        # Enable GPG signing with a broken gpg binary AND install a failing pre-commit hook.
        self._git(t, "config", "commit.gpgsign", "true")
        self._git(t, "config", "gpg.program", "/nonexistent/loom-gpg-pinentry")
        hook = t / ".git" / "hooks" / "pre-commit"
        hook.write_text("#!/bin/sh\necho blocked >&2\nexit 1\n", encoding="utf-8")
        hook.chmod(0o755)

        (t / "model.py").write_text("x = 1\n", encoding="utf-8")
        (t / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
        (t / ".env.local").write_text("TOKEN=secret2\n", encoding="utf-8")
        (t / "__pycache__").mkdir()
        (t / "__pycache__" / "model.cpython-311.pyc").write_bytes(b"pyc")
        (t / ".pytest_cache").mkdir()
        (t / ".pytest_cache" / "README.md").write_text("cache\n", encoding="utf-8")
        (t / ".DS_Store").write_bytes(b"ds")

        self.set_state(t)
        out = self.ok("done", "--home", str(t), "principle", "Committed model while skipping secrets and hooks.")
        self.assertIn("[commit ", out)
        tracked = set(self._git(t, "ls-files").stdout.splitlines())
        self.assertIn("model.py", tracked)
        for secret in (".env", ".env.local", "__pycache__/model.cpython-311.pyc",
                       ".pytest_cache/README.md", ".DS_Store"):
            self.assertNotIn(secret, tracked)

        # Concurrent `loom done` processes serialize via .loom/done.lock -> strictly sequential cycle numbers.
        t_conc = self.make_thread("t_done_lock")
        self.set_state(t_conc, asks="Need confirmation.")
        errors: list[str] = []

        def run_done_waiting(idx: int):
            proc = subprocess.run(
                [sys.executable, str(LOOM_SCRIPT), "done", "--home", str(t_conc),
                 "waiting", f"Concurrent close attempt number {idx}."],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                errors.append(proc.stdout + proc.stderr)

        workers = [threading.Thread(target=run_done_waiting, args=(i,)) for i in range(4)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=15)
        self.assertEqual(errors, [])
        nums = [c["n"] for c in loom.Thread(str(t_conc)).cycles()]
        self.assertEqual(nums, [1, 2, 3, 4])
        self.assertTrue((t_conc / ".loom" / "done.lock").is_file())


# ---------------------------------------------------------------------------
# 4. Native Interactive Lifecycle Hooks (`loom hooks` / `hooks.py`)
# ---------------------------------------------------------------------------

class TestInteractiveHooks(V04Base):
    def test_hooks_install_idempotent_preserves_user_settings_and_uninstalls(self):
        settings = self.env_dir / "settings.json"
        settings.write_text(json.dumps({
            "theme": "dark",
            "hooks": {
                "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "echo user-hook"}]}],
            },
        }), encoding="utf-8")

        out_show = self.ok("hooks", "show")
        self.assertIn("PreToolUse", out_show)
        self.assertIn("Stop", out_show)

        self.ok("hooks", "install", "--settings", str(settings))
        self.ok("hooks", "install", "--settings", str(settings))  # idempotent second install
        data = json.loads(settings.read_text(encoding="utf-8"))
        self.assertEqual(data["theme"], "dark")
        self.assertEqual(len(data["hooks"]["PreToolUse"]), 2)  # 1 user hook + 1 Loom hook (not duplicated)
        self.assertEqual(len(data["hooks"]["Stop"]), 1)

        status_out = self.ok("hooks", "status", "--settings", str(settings))
        self.assertIn("PreToolUse, Stop", status_out)

        self.ok("hooks", "uninstall", "--settings", str(settings))
        after = json.loads(settings.read_text(encoding="utf-8"))
        self.assertEqual(after["theme"], "dark")
        self.assertEqual(len(after["hooks"]["PreToolUse"]), 1)
        self.assertEqual(after["hooks"]["PreToolUse"][0]["hooks"][0]["command"], "echo user-hook")
        self.assertNotIn("Stop", after["hooks"])

    def test_pre_tool_use_guards_sealed_files_bash_stepback_and_cleanup(self):
        # Outside a Loom thread -> fail-open (empty stdout, exit 0)
        outside = self.env_dir / "plain_dir"
        outside.mkdir()
        code, out = hooks_mod.handle_pre_tool_use({
            "cwd": str(outside), "tool_name": "Write", "tool_input": {"file_path": "CHARTER.md"},
        })
        self.assertEqual((code, out), (0, ""))

        # Unsealed thread: allows CHARTER.md edits during setup, still blocks .loom/ direct edits.
        t = self.make_thread("t_hooks", seal=False)
        _, allow_unsealed = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "tool_name": "Edit", "tool_input": {"file_path": "CHARTER.md"},
        })
        self.assertEqual(allow_unsealed, "")
        _, deny_dotloom = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "tool_name": "Write", "tool_input": {"file_path": ".loom/seal.json"},
        })
        self.assertEqual(json.loads(deny_dotloom)["hookSpecificOutput"]["permissionDecision"], "deny")

        # Sealed thread: blocks Edit/Write on CHARTER.md, loom.toml (case-insensitive), and Bash mutations.
        self.ok("seal", "--home", str(t))
        for bad_path in ("CHARTER.md", "charter.md", "LOOM.TOML", ".loom/cycles.jsonl"):
            _, resp = hooks_mod.handle_pre_tool_use({
                "cwd": str(t), "tool_name": "Edit", "tool_input": {"file_path": bad_path},
            })
            self.assertEqual(json.loads(resp)["hookSpecificOutput"]["permissionDecision"], "deny", bad_path)

        # Bash mutations blocked, read-only & loom CLI commands (even with `>` in quoted note) allowed!
        for bad_cmd in (
            "echo drift >> CHARTER.md",
            "rm -f .loom/seal.json",
            "sed -i 's/12/99/' loom.toml",
            "loom check && echo hack >> CHARTER.md",
            "python3 -c \"open('CHARTER.md', 'w').write('x')\"",
        ):
            _, resp = hooks_mod.handle_pre_tool_use({
                "cwd": str(t), "tool_name": "Bash", "tool_input": {"command": bad_cmd},
            })
            self.assertEqual(json.loads(resp)["hookSpecificOutput"]["permissionDecision"], "deny", bad_cmd)

        for ok_cmd in (
            "cat CHARTER.md",
            "cat CHARTER.md > scratch/copy.md",
            'loom done principle "Confirmed accuracy > 0.85 on validation split."',
            "loom check",
        ):
            _, resp = hooks_mod.handle_pre_tool_use({
                "cwd": str(t), "tool_name": "Bash", "tool_input": {"command": ok_cmd},
            })
            self.assertEqual(resp, "", f"false positive on {ok_cmd!r}: {resp}")

        # Stepback mode blocks code writes via PreToolUse while allowing STATE.md.
        for _ in range(4):
            self.set_state(t)
            self.ok("done", "--home", str(t), "principle", "Completed work cycle before stepback.")
        _, sb_deny = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "tool_name": "Write", "tool_input": {"file_path": "train.py"},
        })
        self.assertEqual(json.loads(sb_deny)["hookSpecificOutput"]["permissionDecision"], "deny")
        _, sb_allow_state = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "tool_name": "Write", "tool_input": {"file_path": "STATE.md"},
        })
        self.assertEqual(sb_allow_state, "")

    def test_stop_hook_session_tracking_loop_guard_and_standalone_cli(self):
        t = self.make_thread("t_stop_hook")
        # Clean sealed thread -> Stop allows cleanly.
        _, clean_stop = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s1", "stop_hook_active": False})
        self.assertEqual(clean_stop, "")

        # SessionStart records baseline; editing train.py without `loom done` triggers Stop block!
        _, brief_out = hooks_mod.handle_session_start({"cwd": str(t), "session_id": "s1"})
        self.assertIn("# Loom brief: cycle 1", brief_out)
        (t / "train.py").write_text("print('run')\n", encoding="utf-8")
        _, blocked = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s1", "stop_hook_active": False})
        parsed = json.loads(blocked)
        self.assertEqual(parsed["decision"], "block")
        self.assertIn("train.py", parsed["reason"])

        # stop_hook_active=True MUST exit cleanly with empty stdout (prevents infinite Stop loops).
        _, guard = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s1", "stop_hook_active": True})
        self.assertEqual(guard, "")

        # Closing the cycle with `loom done` clears the Stop reminder.
        self.set_state(t)
        self.ok("done", "--home", str(t), "principle", "Created train.py and updated state.")
        _, after_done = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s1", "stop_hook_active": False})
        self.assertEqual(after_done, "")

        # Standalone subprocess invocation (`python3 hooks.py pre-tool-use`) works & fails open on bad JSON.
        res_bad = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "pre-tool-use"],
            input="not-valid-json", capture_output=True, text=True,
        )
        self.assertEqual(res_bad.returncode, 0)
        self.assertEqual(res_bad.stdout, "")

        res_deny = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "pre-tool-use"],
            input=json.dumps({"cwd": str(t), "tool_name": "Write", "tool_input": {"file_path": "CHARTER.md"}}),
            capture_output=True, text=True,
        )
        self.assertEqual(res_deny.returncode, 0)
        self.assertEqual(json.loads(res_deny.stdout)["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_hooks_block_quoted_redirects_cd_rm_root_symlinks_and_multicycle_stop(self):
        t = self.make_thread("t_hooks_hard")
        for bypass_cmd in (
            'echo hack > "CHARTER.md"',
            "echo hack > 'loom.toml'",
            'echo hack >> ".loom/seal.json"',
            "echo hack>CHARTER.md",
            'echo hack > CH"ARTER".md',
            "cd .loom && rm seal.json",
            "rm -rf .",
            'python3 -c "import os; open(\'CHARTER.md\', \'w\').write(\'x\')"',
        ):
            _, resp = hooks_mod.handle_pre_tool_use({
                "cwd": str(t), "tool_name": "Bash", "tool_input": {"command": bypass_cmd},
            })
            self.assertTrue(resp, f"expected deny for {bypass_cmd!r}")
            self.assertEqual(json.loads(resp)["hookSpecificOutput"]["permissionDecision"], "deny", bypass_cmd)

        for ok_cmd in (
            'loom done principle "Confirmed accuracy > 0.85 | loss < 0.1; done."',
            "echo ok 2>&1",
            "cat CHARTER.md > scratch/ok.md",
        ):
            _, resp = hooks_mod.handle_pre_tool_use({
                "cwd": str(t), "tool_name": "Bash", "tool_input": {"command": ok_cmd},
            })
            self.assertEqual(resp, "", f"false positive for {ok_cmd!r}: {resp}")

        # Symlink inside thread pointing to CHARTER.md and ../CHARTER.md from subdirectory are denied.
        (t / "link_charter.md").symlink_to(t / "CHARTER.md")
        (t / "sub").mkdir()
        _, r_sym = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "tool_name": "Write", "tool_input": {"file_path": "link_charter.md"},
        })
        self.assertEqual(json.loads(r_sym)["hookSpecificOutput"]["permissionDecision"], "deny")
        _, r_sub = hooks_mod.handle_pre_tool_use({
            "cwd": str(t / "sub"), "tool_name": "Edit", "tool_input": {"file_path": "../CHARTER.md"},
        })
        self.assertEqual(json.loads(r_sub)["hookSpecificOutput"]["permissionDecision"], "deny")
        (t / "link_charter.md").unlink()

        # Multi-cycle session: Stop hook catches unclosed edits AFTER a closed cycle in the same session!
        hooks_mod.handle_session_start({"cwd": str(t), "session_id": "s_multi"})
        (t / "run.py").write_text("v = 1\n", encoding="utf-8")
        self.set_state(t)
        self.ok("done", "--home", str(t), "principle", "Closed cycle 1 cleanly.")
        _, clean_after_c1 = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s_multi", "stop_hook_active": False})
        self.assertEqual(clean_after_c1, "")
        (t / "run.py").write_text("v = 2\n", encoding="utf-8")
        _, blocked_c2 = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s_multi", "stop_hook_active": False})
        self.assertTrue(blocked_c2, "Stop hook missed 2nd-cycle unclosed edit in same session")
        self.assertEqual(json.loads(blocked_c2)["decision"], "block")
        self.assertIn("run.py", json.loads(blocked_c2)["reason"])

        # Tampered + corrupt loom.toml after sealing MUST still block in Stop hook.
        (t / "loom.toml").write_text("[[[invalid toml\n", encoding="utf-8")
        _, blocked_corrupt = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s_corrupt", "stop_hook_active": False})
        self.assertTrue(blocked_corrupt)
        self.assertEqual(json.loads(blocked_corrupt)["decision"], "block")


# ---------------------------------------------------------------------------
# 5. Shared Provider Rate-Limit Cooldown Pool (`~/.loom/cooldown.json`)
# ---------------------------------------------------------------------------

class TestSharedCooldownPool(V04Base):
    def _make_closer(self, name: str, *, mode: str = "ok") -> Path:
        script = self.env_dir / f"{name}.py"
        if mode == "rate_limit":
            script.write_text(
                "import sys\n"
                "print('Error: HTTP 429 Too Many Requests - rate limit exceeded', file=sys.stderr)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
        else:
            script.write_text(
                "import pathlib, subprocess, sys\n"
                "log = pathlib.Path('.loom/cycles.jsonl')\n"
                "done = len(log.read_text().splitlines()) if log.exists() else 0\n"
                "pathlib.Path('STATE.md').write_text("
                "f'# State\\n\\n## Big picture\\nOk.\\n\\n## Next\\nStep {done + 2}.\\n\\n"
                "## Waiting on the researcher\\nNothing.\\n')\n"
                "subprocess.run([sys.executable, sys.argv[1], 'done', 'principle', "
                f"'Closed cycle via {name}.'], check=True, capture_output=True)\n",
                encoding="utf-8",
            )
        return script

    def test_cross_thread_shared_cooldown_skips_exhausted_provider(self):
        t1 = self.make_thread("t_cd_1")
        t2 = self.make_thread("t_cd_2")
        backup = self._make_closer("backup")
        agents_file = self.env_dir / "agents.toml"
        agents_file.write_text(
            f'[backup]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(backup))}, {json.dumps(str(LOOM_SCRIPT))}]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)
        os.environ["DEEPSEEK_API_KEY"] = "sk-mock"

        calls = {"deepseek": 0}

        def fake_429(url, payload, headers, timeout):
            calls["deepseek"] += 1
            raise agents_mod.RateLimitError("HTTP 429: rate_limit_exceeded", retry_after=45.0)

        # Thread 1 hits HTTP 429 on deepseek -> records shared cooldown (45s) and falls back to backup.
        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_429):
            out1 = self.ok("run", "--home", str(t1), "--pause", "0", "--max-cycles", "1", "--agent", "deepseek,backup")
        self.assertEqual(calls["deepseek"], 1)
        self.assertIn("cooling down provider 'deepseek' for 45s", out1)
        self.assertEqual(loom.Thread(str(t1)).cycles()[0]["agent"], "backup")

        # Thread 2 immediately skips deepseek WITHOUT making any HTTP request!
        with mock.patch.object(agents_mod, "_http_post_json", side_effect=AssertionError("should have skipped deepseek")):
            out2 = self.ok("run", "--home", str(t2), "--pause", "0", "--max-cycles", "1", "--agent", "deepseek,backup")
        self.assertIn("skipping deepseek (in cooldown", out2)
        self.assertEqual(loom.Thread(str(t2)).cycles()[0]["agent"], "backup")

        # `loom status` and `loom watch --once` both display the active cooldown.
        self.assertIn("Cool   deepseek", self.ok("status", "--home", str(t1)))
        self.assertIn("Cooldowns: deepseek", self.ok("watch", "--once", str(t1), str(t2)))

    def test_cli_rate_limit_tee_detection_backoff_and_corrupt_file_recovery(self):
        # Corrupt cooldown file recovers cleanly without crashing.
        cd_file = Path(os.environ["LOOM_COOLDOWN_FILE"])
        cd_file.write_text("{broken json!!!", encoding="utf-8")
        self.assertEqual(agents_mod.active_cooldowns(), {})

        # Concurrent hits during an active cooldown window do NOT escalate backoff hits.
        d1 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1000.0)
        d1_dup1 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1005.0)
        d1_dup2 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1010.0)
        self.assertEqual((d1, d1_dup1, d1_dup2), (30.0, 25.0, 20.0))
        self.assertEqual(agents_mod.active_cooldowns(now_ts=1010.0)["claude"]["hits"], 1)

        # Sequential post-expiry hits DO escalate exponentially: 30s -> 60s -> 120s, and clear resets.
        d2 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1031.0)
        d3 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1092.0)
        self.assertEqual((d1, d2, d3), (30.0, 60.0, 120.0))
        self.assertEqual(agents_mod.active_cooldowns(now_ts=1095.0)["claude"]["hits"], 3)
        agents_mod.clear_cooldown("claude", now_ts=1100.0)
        self.assertEqual(agents_mod.cooldown_remaining("claude", now_ts=1100.0)[0], 0.0)

        # CLI rate-limit output detected via live tee -> triggers cooldown & falls back.
        t = self.make_thread("t_cli_rl")
        rl_cli = self._make_closer("rl_cli", mode="rate_limit")
        good = self._make_closer("good_cli")
        agents_file = self.env_dir / "cli_agents.toml"
        agents_file.write_text(
            f'[throttled]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(rl_cli))}]\n\n'
            f'[good]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(good))}, {json.dumps(str(LOOM_SCRIPT))}]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)
        out = self.ok("run", "--home", str(t), "--pause", "0", "--max-cycles", "1", "--agent", "throttled,good")
        self.assertIn("rate-limited; cooling down provider 'alias:throttled'", out)
        self.assertGreater(agents_mod.cooldown_remaining("alias:throttled")[0], 0.0)
        self.assertEqual(loom.Thread(str(t)).cycles()[0]["agent"], "good")

    def test_all_providers_in_cooldown_waits_for_expiry_and_respects_stop(self):
        t = self.make_thread("t_all_cd")
        good = self._make_closer("solo")
        agents_file = self.env_dir / "solo.toml"
        agents_file.write_text(
            f'[solo]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(good))}, {json.dumps(str(LOOM_SCRIPT))}]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)

        # Short cooldown (0.3s) on sole provider -> waits cleanly, runs, and clears cooldown on success!
        agents_mod.record_cooldown("alias:solo", seconds=0.3, reason="burst")
        out = self.ok("run", "--home", str(t), "--pause", "0", "--max-cycles", "1", "--agent", "solo")
        self.assertIn("all providers are in cooldown; waiting", out)
        self.assertIn("cycle 1 closed", out)
        self.assertEqual(agents_mod.cooldown_remaining("alias:solo")[0], 0.0)

        # Long cooldown (120s) + `.loom/STOP` -> stops cleanly within ~1s instead of hanging.
        agents_mod.record_cooldown("alias:solo", seconds=120.0, reason="quota")

        def trigger_stop():
            time.sleep(0.2)
            self.ok("stop", str(t))

        th = threading.Thread(target=trigger_stop)
        th.start()
        t0 = time.monotonic()
        code, out2 = self.run_loom("run", "--home", str(t), "--pause", "0", "--max-cycles", "1", "--agent", "solo")
        elapsed = time.monotonic() - t0
        th.join(timeout=3)
        self.assertEqual(code, 0, out2)
        self.assertIn(".loom/STOP is present", out2)
        self.assertLess(elapsed, 3.0)

    def test_sequential_backoff_gpu_non_hoarding_unavailable_fallback_and_tee_stress(self):
        # 1. Sequential retries after cooldown expiry still back off 30 -> 60 -> 120 until cleared or stale.
        d1 = agents_mod.record_cooldown("openai", now_ts=1000.0)
        d2 = agents_mod.record_cooldown("openai", now_ts=1031.0)  # after 30s expiry
        d3 = agents_mod.record_cooldown("openai", now_ts=1092.0)  # after 60s expiry
        self.assertEqual((d1, d2, d3), (30.0, 60.0, 120.0))
        agents_mod.clear_cooldown("openai", now_ts=1100.0)
        self.assertEqual(agents_mod.record_cooldown("openai", now_ts=1105.0), 30.0)
        # After long staleness (> MAX_COOLDOWN_SECONDS past expiry), backoff resets to 30s.
        self.assertEqual(agents_mod.record_cooldown("openai", now_ts=2000.0), 30.0)

        # Non-finite LOOM_COOLDOWN_SECONDS is ignored cleanly.
        os.environ["LOOM_COOLDOWN_SECONDS"] = "inf"
        self.assertIsNone(agents_mod._env_cooldown_override())
        os.environ["LOOM_COOLDOWN_SECONDS"] = "nan"
        self.assertIsNone(agents_mod._env_cooldown_override())
        os.environ.pop("LOOM_COOLDOWN_SECONDS", None)

        # 2. Thread waiting on provider cooldown does NOT hoard a pooled GPU while sleeping.
        t_gpu = self.make_thread("t_no_hoard")
        good = self._make_closer("good_wait")
        agents_file = self.env_dir / "cd_gpu.toml"
        agents_file.write_text(
            f'[primary]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(good))}, {json.dumps(str(LOOM_SCRIPT))}]\n\n'
            f'[missing_fb]\ncmd = ["/nonexistent/loom_missing_binary_v04"]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)
        agents_mod.record_cooldown("alias:primary", seconds=2.0, reason="quota")

        seen_gpu_while_cooling: list = []

        def probe_pool_and_stop():
            time.sleep(0.25)
            seen_gpu_while_cooling.append(
                pool_mod.pool_status(Path(os.environ["LOOM_GPU_POOL_DIR"]), ["0"])["0"]
            )
            self.ok("stop", str(t_gpu))

        th = threading.Thread(target=probe_pool_and_stop)
        th.start()
        code_nh, out_nh = self.run_loom(
            "run", "--home", str(t_gpu), "--gpu", "pool", "--gpu-pool", "0",
            "--pause", "0", "--max-cycles", "1", "--agent", "primary",
        )
        th.join(timeout=5)
        self.assertEqual(code_nh, 0, out_nh)
        self.assertEqual(seen_gpu_while_cooling, [None], "GPU 0 was hoarded while waiting on cooldown")

        # 3. Cooled primary + unavailable fallback waits for primary instead of spinning 3x and dying.
        t_fb = self.make_thread("t_cd_fb")
        agents_mod.clear_cooldown("alias:primary")
        agents_mod.record_cooldown("alias:primary", seconds=0.35, reason="429")
        out_fb = self.ok(
            "run", "--home", str(t_fb), "--gpu", "pool", "--gpu-pool", "0",
            "--pause", "0", "--max-cycles", "1", "--agent", "primary,missing_fb",
        )
        self.assertIn("all available providers are in cooldown; waiting", out_fb)
        self.assertIn("cycle 1 closed", out_fb)
        self.assertEqual(len(loom.Thread(str(t_fb)).cycles()), 1)

        # 4. _run_subprocess_tee handles >256KB stdin + binary/UTF-8 stderr + rate-limit detection.
        big_in = "x" * (260 * 1024)
        rc, tail, timed_out = agents_mod._run_subprocess_tee(
            [
                sys.executable, "-c",
                "import sys; n = len(sys.stdin.read()); "
                "sys.stderr.buffer.write(b'\\xff\\xfe' + b'A'*12000 + b'HTTP 429 Too Many Requests\\n'); "
                "sys.stderr.flush(); sys.exit(1 if n == 266240 else 2)",
            ],
            self.root, dict(os.environ), stdin_text=big_in, timeout=5.0,
        )
        self.assertEqual(rc, 1)
        self.assertFalse(timed_out)
        self.assertTrue(agents_mod.is_rate_limit_error(tail))


# ---------------------------------------------------------------------------
# 6. Adversarial Concurrency, OS Process-Group, & Anti-Bypass Regression Suite
# ---------------------------------------------------------------------------

class TestAdversarialHardening(V04Base):
    def _pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def test_c1_reap_orphaned_grandchild_on_normal_exit_and_api_run_shell(self):
        # 1. _run_subprocess_tee reaps even a SIGTERM-ignoring orphaned grandchild on normal exit.
        pid_file = self.env_dir / "grand_pid.txt"
        launcher = self.env_dir / "spawn_orphan.py"
        launcher.write_text(
            "import pathlib, subprocess, sys\n"
            "child = subprocess.Popen([\n"
            "    sys.executable, '-c',\n"
            "    'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'\n"
            "])\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))\n"
            "print('parent exiting')\n",
            encoding="utf-8",
        )
        t0 = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            rc, tail, timed_out = agents_mod._run_subprocess_tee(
                [sys.executable, str(launcher)],
                self.root, dict(os.environ), timeout=10.0,
            )
        elapsed = time.monotonic() - t0
        self.assertEqual(rc, 0)
        self.assertFalse(timed_out)
        self.assertIn("parent exiting", tail)
        self.assertLess(elapsed, 6.0)
        grand_pid = int(pid_file.read_text(encoding="utf-8").strip())
        self.assertFalse(self._pid_alive(grand_pid), f"orphaned grandchild {grand_pid} survived normal exit")

        # 2. _run_api tracks run_shell PGIDs, leaves background jobs alive across turns, and reaps in finally.
        t = self.make_thread("t_api_reap")
        bg_pid_file = t / "scratch" / "api_bg_pid.txt"
        spec = agents_mod.AgentSpec(
            label="mock-api", kind="api", provider="mock",
            api_base="http://127.0.0.1:11434/v1", api_model="m", api_style="openai",
        )
        turns = {"n": 0, "mid_check": ""}

        def fake_post(url, payload, headers, timeout):
            turns["n"] += 1
            if turns["n"] == 1:
                bg_cmd = (
                    f"{sys.executable} -c "
                    f"\"import os, pathlib, time; pathlib.Path({str(bg_pid_file)!r}).write_text(str(os.getpid())); time.sleep(60)\" "
                    "</dev/null >/dev/null 2>&1 & "
                    f"{sys.executable} -c \"import pathlib, time; p=pathlib.Path({str(bg_pid_file)!r}); "
                    "[time.sleep(0.02) for _ in range(100) if not (p.exists() and p.read_text().strip())]\""
                )
                return {"choices": [{"message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": "c1", "function": {
                        "name": "run_shell", "arguments": json.dumps({"command": bg_cmd}),
                    }}],
                }}]}
            if turns["n"] == 2:
                check_cmd = (
                    f"{sys.executable} -c "
                    f"\"import os, pathlib; pid=int(pathlib.Path({str(bg_pid_file)!r}).read_text()); "
                    "os.kill(pid, 0); print('STILL_ALIVE')\""
                )
                return {"choices": [{"message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": "c2", "function": {
                        "name": "run_shell", "arguments": json.dumps({"command": check_cmd}),
                    }}],
                }}]}
            for m in payload.get("messages", []):
                if m.get("role") == "tool" and m.get("tool_call_id") == "c2":
                    turns["mid_check"] = m.get("content", "")
            return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_post), \
                contextlib.redirect_stdout(io.StringIO()):
            res = agents_mod._run_api(spec, "work", t, dict(os.environ), 10.0, lambda: False)
        self.assertTrue(res.ok)
        self.assertIn("STILL_ALIVE", turns["mid_check"], "background job should stay alive mid-cycle")
        bg_pid = int(bg_pid_file.read_text(encoding="utf-8").strip())
        self.assertFalse(self._pid_alive(bg_pid), f"API run_shell background pid {bg_pid} leaked after cycle")

    def test_c2_g4_detached_pipe_eof_safety_and_bounded_verify_capture(self):
        # 1. capture=True does not hang when a detached child inherits stdout/stderr.
        t0 = time.monotonic()
        rc, out, timed_out = agents_mod._run_subprocess(
            ["/bin/sh", "-c", "echo READY_LINE; sleep 30 &"],
            self.root, dict(os.environ), timeout=5.0, capture=True, devnull_stdin=True, reap_group=True,
        )
        self.assertEqual(rc, 0)
        self.assertFalse(timed_out)
        self.assertIn("READY_LINE", out)
        self.assertLess(time.monotonic() - t0, 2.0)

        # 2. capture=True keeps a bounded rolling tail on spammy output.
        rc2, out2, timed_out2 = agents_mod._run_subprocess(
            [sys.executable, "-c", "import sys; sys.stdout.write('A' * 262144 + '\\nTAIL_MARKER\\n')"],
            self.root, dict(os.environ), timeout=5.0, capture=True, devnull_stdin=True,
            max_capture_bytes=2048,
        )
        self.assertEqual(rc2, 0)
        self.assertFalse(timed_out2)
        self.assertLessEqual(len(out2.encode("utf-8")), 2048)
        self.assertTrue(out2.endswith("TAIL_MARKER\n"))

        # 3. run_verify_cmd returns quickly AND reaps background children spawned by verify_cmd.
        t = self.make_thread("t_verify_reap")
        vpid_file = t / "scratch" / "verify_bg_pid.txt"
        vcmd = (
            f"{sys.executable} -c "
            f"\"import os, pathlib, time; pathlib.Path({str(vpid_file)!r}).write_text(str(os.getpid())); time.sleep(30)\" & "
            f"{sys.executable} -c \"import pathlib, time; p=pathlib.Path({str(vpid_file)!r}); "
            "[time.sleep(0.02) for _ in range(100) if not (p.exists() and p.read_text().strip())]\"; "
            "echo VERIFY_OK"
        )
        (t / "loom.toml").write_text(self.limits + f"[cycle]\nverify_cmd = {json.dumps(vcmd)}\n", encoding="utf-8")
        self.ok("seal", "--home", str(t))
        t1 = time.monotonic()
        ok, err = loom.run_verify_cmd(loom.Thread(str(t)), loom.Thread(str(t)).config())
        self.assertTrue(ok, err)
        self.assertLess(time.monotonic() - t1, 3.0)
        vpid = int(vpid_file.read_text(encoding="utf-8").strip())
        self.assertFalse(self._pid_alive(vpid), f"verify_cmd background pid {vpid} survived")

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

    def test_c4_cooldown_lock_path_concurrent_storm_and_opt_out(self):
        # 1. Lock path never collides even if cooldown path ends with .lock.
        lock_named = self.env_dir / "custom.lock"
        self.assertEqual(agents_mod._cooldown_lock_path(lock_named), Path(f"{lock_named}.lock"))
        self.assertNotEqual(agents_mod._cooldown_lock_path(self.env_dir / "a.json"),
                            agents_mod._cooldown_lock_path(self.env_dir / "b.json"))

        # 2. Concurrent burst storm from 8 threads does not explode hits past 1.
        barrier = threading.Barrier(8)

        def hit(idx: int):
            barrier.wait()
            agents_mod.record_cooldown("gemini", reason="HTTP 429", by=f"t{idx}", now_ts=5000.0)

        threads = [threading.Thread(target=hit, args=(i,)) for i in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=10)
        entry = agents_mod.active_cooldowns(now_ts=5001.0)["gemini"]
        self.assertEqual(entry["hits"], 1)
        self.assertAlmostEqual(entry["until"], 5030.0, places=3)

        # Longer explicit Retry-After during active window extends until without incrementing hits.
        dur = agents_mod.record_cooldown("gemini", seconds=50.0, now_ts=5005.0)
        self.assertAlmostEqual(dur, 50.0, places=3)
        entry2 = agents_mod.active_cooldowns(now_ts=5006.0)["gemini"]
        self.assertEqual(entry2["hits"], 1)
        self.assertAlmostEqual(entry2["until"], 5055.0, places=3)

        # 3. LOOM_COOLDOWN_FILE opt-out ("", "off", "none").
        for opt_out in ("", "off", "none", "OFF"):
            os.environ["LOOM_COOLDOWN_FILE"] = opt_out
            self.assertIsNone(agents_mod.cooldown_path())
            self.assertEqual(agents_mod.record_cooldown("claude", reason="429"), 0.0)
            self.assertEqual(agents_mod.cooldown_remaining("claude"), (0.0, ""))
            self.assertEqual(agents_mod.active_cooldowns(), {})
            agents_mod.clear_cooldown("claude")

    def test_c5_auto_commit_aborts_if_staged_path_outside_thread_prefix(self):
        repo = self.root / "scoped_repo"
        repo.mkdir()
        subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "R"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "r@e.com"], check=True, capture_output=True)
        (repo / "root.txt").write_text("root\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "root.txt"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

        t = self.make_thread("scoped_repo/sub_thread", config_text=self.limits + "[cycle]\nauto_commit = true\n")
        (t / "ok.py").write_text("x = 1\n", encoding="utf-8")
        real_run = subprocess.run

        def fake_diff_outside(cmd, *args, **kwargs):
            if isinstance(cmd, list) and "diff" in cmd and "--cached" in cmd and "-z" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=b"sub_thread/ok.py\x00other/leak.py\x00", stderr=b"")
            return real_run(cmd, *args, **kwargs)

        with mock.patch.object(loom.subprocess, "run", side_effect=fake_diff_outside):
            sha, warn = loom.auto_commit_cycle(loom.Thread(str(t)), loom.Thread(str(t)).config(), 1, "principle", "Test.")
        self.assertIsNone(sha)
        self.assertIn("outside thread", warn or "")
        cached = subprocess.run(["git", "-C", str(repo), "diff", "--cached", "--name-only"],
                                capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(cached, "")

    def test_c6_verify_recursion_guard_bg_env_isolation_and_gpu_none_unset(self):
        # 1. `loom done` inside cycle.verify_cmd is refused via LOOM_IN_VERIFY=1.
        t = self.make_thread("t_rec")
        rec_cmd = f'{sys.executable} {LOOM_SCRIPT} done finished "Recursive close attempt inside verify."'
        (t / "loom.toml").write_text(self.limits + f"[cycle]\nverify_cmd = {json.dumps(rec_cmd)}\n", encoding="utf-8")
        self.ok("seal", "--home", str(t))
        self.set_state(t, next_step="None.")
        code, out = self.run_loom("done", "--home", str(t), "finished", "Triggering recursive verify_cmd.")
        self.assertEqual(code, 1, out)
        self.assertIn("cannot run `loom done` inside cycle.verify_cmd", out)
        self.assertEqual(loom.Thread(str(t)).cycles(), [])

        # 2. _spawn_background strips leaked LOOM_* vars and CUDA_VISIBLE_DEVICES when child sets GPU.
        t_bg = self.make_thread("t_bg_env")
        dump_file = t_bg / "scratch" / "child_env.json"
        dumper = self.env_dir / "dump_env.py"
        dumper.write_text(
            "import json, os, pathlib, subprocess, sys\n"
            "keys = ['LOOM_THREAD', 'LOOM_ROOT', 'LOOM_SCRATCH', 'LOOM_CYCLE_AGENT', "
            "'LOOM_GPU', 'LOOM_IN_VERIFY', 'CUDA_VISIBLE_DEVICES']\n"
            f"pathlib.Path({str(dump_file)!r}).write_text(json.dumps({{k: os.environ.get(k) for k in keys}}))\n"
            "pathlib.Path('STATE.md').write_text('# State\\n\\n## Big picture\\nOk.\\n\\n"
            "## Next\\nNext step.\\n\\n## Waiting on the researcher\\nNothing.\\n')\n"
            "subprocess.run([sys.executable, sys.argv[1], 'done', 'principle', 'Recorded isolated env cleanly.'], "
            "check=True, capture_output=True)\n",
            encoding="utf-8",
        )
        os.environ.update({
            "LOOM_THREAD": "parent_leak",
            "LOOM_ROOT": "/tmp/parent_leak",
            "LOOM_SCRATCH": "/tmp/parent_leak/scratch",
            "LOOM_CYCLE_AGENT": "parent_agent",
            "LOOM_GPU": "9",
            "LOOM_IN_VERIFY": "1",
            "CUDA_VISIBLE_DEVICES": "9",
        })
        self.ok(
            "run", "--home", str(t_bg), "--bg", "--pause", "0", "--max-cycles", "1", "--gpu", "1",
            "--", sys.executable, str(dumper), str(LOOM_SCRIPT),
        )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not dump_file.exists():
            time.sleep(0.05)
        self.assertTrue(dump_file.exists())
        seen = json.loads(dump_file.read_text(encoding="utf-8"))
        self.assertEqual(seen["LOOM_THREAD"], "t_bg_env")
        self.assertEqual(seen["LOOM_ROOT"], str(t_bg.resolve()))
        self.assertIsNone(seen["LOOM_IN_VERIFY"])
        self.assertEqual(seen["LOOM_GPU"], "1")
        self.assertEqual(seen["CUDA_VISIBLE_DEVICES"], "1")

        # 3. `--gpu none` unsets LOOM_GPU and sets CUDA_VISIBLE_DEVICES="" in child env.
        os.environ.pop("LOOM_IN_VERIFY", None)
        os.environ["LOOM_GPU"] = "0"
        t_none = self.make_thread("t_gpu_none")
        none_dump = t_none / "scratch" / "none_env.json"
        code_n, _ = self.run_loom(
            "run", "--home", str(t_none), "--pause", "0", "--max-cycles", "1", "--gpu", "none", "--",
            sys.executable, "-c",
            f"import json, os, pathlib; pathlib.Path({str(none_dump)!r}).write_text("
            "json.dumps({'has_loom_gpu': 'LOOM_GPU' in os.environ, 'cuda': os.environ.get('CUDA_VISIBLE_DEVICES')}))",
        )
        self.assertEqual(code_n, 1)
        none_seen = json.loads(none_dump.read_text(encoding="utf-8"))
        self.assertFalse(none_seen["has_loom_gpu"])
        self.assertEqual(none_seen["cuda"], "")

    def test_g1_fake_child_thread_charter_smuggling_blocked_everywhere(self):
        t = self.make_thread(
            "t_g1",
            config_text="[budget]\nfiles = 2\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        # Pre-existing real child thread sealed before stepback must not cause false alarms.
        self.make_thread("t_g1/real_child")
        self.ok("seal", "--home", str(t))

        for _ in range(4):
            self.set_state(t)
            self.ok("done", "--home", str(t), "principle", "Completed work cycle before stepback.")

        # Creating fake child CHARTER.md during stepback is refused mechanically.
        (t / "hide").mkdir()
        (t / "hide" / "CHARTER.md").write_text("# Fake\n", encoding="utf-8")
        (t / "hide" / "sneak.py").write_text("x = 1\n", encoding="utf-8")
        self.set_state(t)
        code_sb, out_sb = self.run_loom("done", "--home", str(t), "stepback", "Smuggled fake child during stepback.")
        self.assertEqual(code_sb, 1, out_sb)
        self.assertIn("hide/CHARTER.md", out_sb)
        shutil.rmtree(t / "hide")
        # With fake child removed (real_child still intact), stepback passes!
        self.ok("done", "--home", str(t), "stepback", "Clean stepback with pre-existing real child.")

        # Over-budget cleanup smuggling via fake child thread is refused.
        for i in range(3):
            (t / f"f{i}.py").write_text("a = 1\n", encoding="utf-8")
        self.set_state(t)
        self.assertEqual(self.run_loom("done", "--home", str(t), "principle", "Exceeded budget.")[0], 1)
        (t / "fake_sub").mkdir()
        (t / "fake_sub" / "CHARTER.md").write_text("# Fake\n", encoding="utf-8")
        (t / "f2.py").rename(t / "fake_sub" / "f2.py")
        code_cl, out_cl = self.run_loom("done", "--home", str(t), "cleanup", "Hid extra file in fake child thread.")
        self.assertEqual(code_cl, 1, out_cl)
        self.assertIn("Cleanup cannot add new files", out_cl)

        # Hooks PreToolUse (Write & Bash) and agents.py write_file block nested CHARTER.md in sealed thread.
        _, deny_w = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "tool_name": "Write", "tool_input": {"file_path": "sub/CHARTER.md"},
        })
        self.assertEqual(json.loads(deny_w)["hookSpecificOutput"]["permissionDecision"], "deny")
        _, deny_b = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "tool_name": "Bash", "tool_input": {"command": "echo x > sub/charter.md"},
        })
        self.assertEqual(json.loads(deny_b)["hookSpecificOutput"]["permissionDecision"], "deny")
        api_res = agents_mod._exec_tool(
            "write_file", {"path": "sub/CHARTER.md", "content": "# Fake"}, t, dict(os.environ), 5.0,
        )
        self.assertIn("protected by Loom", api_res)

    def test_g2_cleanup_smuggling_into_scratch_or_ignored_and_disk_only_state_trim_blocked(self):
        # 1. Moving code into scratch/ or ignored data/ during cleanup is refused.
        t = self.make_thread(
            "t_g2",
            config_text="[budget]\nfiles = 2\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        for i in range(3):
            (t / f"m{i}.py").write_text("value = 12345\n", encoding="utf-8")
        self.set_state(t)
        self.assertEqual(self.run_loom("done", "--home", str(t), "principle", "Over budget.")[0], 1)

        # Try smuggling m2.py into scratch/
        (t / "m2.py").rename(t / "scratch" / "m2.py")
        code_sc, out_sc = self.run_loom("done", "--home", str(t), "cleanup", "Moved m2 into scratch.")
        self.assertEqual(code_sc, 1, out_sc)
        self.assertIn("scratch/", out_sc)

        # Try smuggling m2.py into ignored data/
        (t / "data").mkdir()
        (t / "scratch" / "m2.py").rename(t / "data" / "m2.py")
        code_ig, out_ig = self.run_loom("done", "--home", str(t), "cleanup", "Moved m2 into data.")
        self.assertEqual(code_ig, 1, out_ig)
        self.assertIn("ignored folders", out_ig)

        # Actually deleting m2.py passes cleanup!
        (t / "data" / "m2.py").unlink()
        self.ok("done", "--home", str(t), "cleanup", "Deleted redundant m2.py permanently.")

        # 2. Disk-only cleanup cannot be dismissed by shortening STATE.md alone.
        t_disk = self.make_thread(
            "t_g2_disk",
            config_text="[resources]\ndisk_clean_at = 80\ndisk_stop_at = 95\n",
        )
        (t_disk / "STATE.md").write_text(
            "# State\n\n## Big picture\nLine 1.\nLine 2.\nLine 3.\nLine 4.\n\n"
            "## Next\nRun training.\n\n## Waiting on the researcher\nNothing.\n",
            encoding="utf-8",
        )
        (t_disk / "data").mkdir()
        (t_disk / "data" / "old.bin").write_bytes(b"X" * 8192)
        self.ok("seal", "--home", str(t_disk))

        loom.disk = lambda path: (85, 10 * 2 ** 30)
        # Trimming STATE.md alone while data/old.bin remains MUST be refused.
        (t_disk / "STATE.md").write_text(
            "# State\n\n## Big picture\nShort.\n\n## Next\nRun training.\n\n## Waiting on the researcher\nNothing.\n",
            encoding="utf-8",
        )
        code_trim, out_trim = self.run_loom("done", "--home", str(t_disk), "cleanup", "Shortened STATE.md only.")
        self.assertEqual(code_trim, 1, out_trim)
        self.assertIn("shortening STATE.md alone is not enough", out_trim)

        # Deleting ignored data/old.bin frees actual space -> accepted!
        (t_disk / "data" / "old.bin").unlink()
        self.ok("done", "--home", str(t_disk), "cleanup", "Removed old.bin from data folder.")

        # Increasing disk_free by >= 1 MiB (even if disk % rounds to same 86%) also satisfies disk cleanup!
        (t_disk / "model.py").write_text("x = 1\n", encoding="utf-8")
        self.set_state(t_disk)
        loom.disk = lambda path: (70, 50 * 2 ** 30)
        self.ok("done", "--home", str(t_disk), "principle", "Added model.py on healthy disk.")
        loom.disk = lambda path: (86, 10 * 2 ** 30)
        self.assertEqual(self.run_loom("done", "--home", str(t_disk), "principle", "Hit disk clean mark.")[0], 1)
        loom.disk = lambda path: (86, 10 * 2 ** 30 + 2 * 2 ** 20)
        self.ok("done", "--home", str(t_disk), "cleanup", "Freed external cache (+2 MiB free).")

        # Capped ignored folder helper marks capped=True cleanly.
        (t_disk / "data" / "a.bin").write_bytes(b"1")
        (t_disk / "data" / "b.bin").write_bytes(b"2")
        (t_disk / "data" / "c.bin").write_bytes(b"3")
        _, capped = loom._ignored_folder_bytes(loom.Thread(str(t_disk)), loom.Thread(str(t_disk)).config(), max_entries=2)
        self.assertTrue(capped)

    def test_g3_deleted_snapshot_refused_on_stepback(self):
        t = self.make_thread("t_g3")
        seal_data = json.loads((t / ".loom" / "seal.json").read_text(encoding="utf-8"))
        self.assertTrue(seal_data.get("snapshot"))

        # Deleting snapshot.json before cycle 1 -> refused via seal.json["snapshot"] == True.
        (t / ".loom" / "snapshot.json").unlink()
        self.set_state(t)
        code1, out1 = self.run_loom("done", "--home", str(t), "stepback", "Deleted snapshot before stepback.")
        self.assertEqual(code1, 1, out1)
        self.assertIn("snapshot.json is missing", out1)

        # Re-seal, close cycle 1, strip legacy seal flag, delete snapshot.json -> STILL refused because len(cycles) > 0.
        self.ok("seal", "--home", str(t))
        self.set_state(t)
        self.ok("done", "--home", str(t), "principle", "Completed cycle 1.")
        seal_data.pop("snapshot", None)
        (t / ".loom" / "seal.json").write_text(json.dumps(seal_data) + "\n", encoding="utf-8")
        (t / ".loom" / "snapshot.json").unlink()
        self.set_state(t)
        code2, out2 = self.run_loom("done", "--home", str(t), "stepback", "Deleted snapshot after cycle 1.")
        self.assertEqual(code2, 1, out2)
        self.assertIn("snapshot.json is missing", out2)

    def test_g5_hooks_hardlink_bash_baseline_readonly_qa_and_fail_open(self):
        t = self.make_thread("t_g5")

        # 1. Hardlinks inside and outside thread pointing to sealed files are denied.
        in_link = t / "charter_alias.md"
        out_link = self.env_dir / "ext_toml_link.toml"
        os.link(t / "CHARTER.md", in_link)
        os.link(t / "loom.toml", out_link)
        for tool_name, tool_input in (
            ("Edit", {"file_path": str(in_link)}),
            ("Write", {"file_path": str(out_link)}),
            ("Bash", {"command": f"echo drift >> {in_link.name}"}),
        ):
            _, resp = hooks_mod.handle_pre_tool_use({
                "cwd": str(t), "tool_name": tool_name, "tool_input": tool_input,
            })
            self.assertTrue(resp, f"expected deny on hardlink via {tool_name}")
            self.assertEqual(json.loads(resp)["hookSpecificOutput"]["permissionDecision"], "deny")
        in_link.unlink()
        out_link.unlink()

        # 2. Bash-only session registers baseline in PreToolUse and catches code edits in Stop.
        _, allow_bash = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "session_id": "s_bash", "tool_name": "Bash",
            "tool_input": {"command": "echo 'x = 1' > via_bash.py"},
        })
        self.assertEqual(allow_bash, "")
        (t / "via_bash.py").write_text("x = 1\n", encoding="utf-8")
        _, stop_bash = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s_bash", "stop_hook_active": False})
        self.assertTrue(stop_bash, "Stop hook should catch Bash-only session code change")
        self.assertEqual(json.loads(stop_bash)["decision"], "block")
        self.assertIn("via_bash.py", json.loads(stop_bash)["reason"])

        # 3. Pure read-only Q&A session (unregistered session_id) is NOT false-blocked by pre-existing dirty code.
        _, stop_qa = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s_readonly_qa", "stop_hook_active": False})
        self.assertEqual(stop_qa, "", f"read-only Q&A was false-blocked: {stop_qa}")

        # Yet tampered CHARTER.md STILL blocks even for unregistered read-only session_id!
        orig_charter = (t / "CHARTER.md").read_text(encoding="utf-8")
        (t / "CHARTER.md").write_text(orig_charter + "\nTampered.\n", encoding="utf-8")
        _, stop_tamper = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s_readonly_qa", "stop_hook_active": False})
        self.assertTrue(stop_tamper)
        self.assertEqual(json.loads(stop_tamper)["decision"], "block")
        (t / "CHARTER.md").write_text(orig_charter, encoding="utf-8")

        # 4. _run_hook_from_stdin strictly fails open on unexpected internal exceptions.
        err_buf = io.StringIO()
        with mock.patch.object(hooks_mod, "handle_pre_tool_use", side_effect=RuntimeError("boom")), \
                mock.patch.object(sys, "stdin", io.StringIO('{"cwd": "."}')), \
                contextlib.redirect_stderr(err_buf):
            rc = hooks_mod._run_hook_from_stdin("pre-tool-use")
        self.assertEqual(rc, 0)
        self.assertIn("failing open", err_buf.getvalue())

    def test_review_regressions_baseline_poisoning_per_folder_cap_legacy_snap_and_edge_cases(self):
        # 1. [G2] Refused `done cleanup` with smuggled scratch/ file must NOT poison cleanup_baseline.json.
        t_poison = self.make_thread(
            "t_poison",
            config_text="[budget]\nfiles = 2\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t_poison / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t_poison / "b.py").write_text("b = 2\n", encoding="utf-8")
        self.ok("seal", "--home", str(t_poison))
        (t_poison / "c.py").write_text("c = " + "x" * 200 + "\n", encoding="utf-8")
        (t_poison / "d.py").write_text("d = 4\n", encoding="utf-8")
        (t_poison / "c.py").rename(t_poison / "scratch" / "c.py")
        self.set_state(t_poison)
        c1, o1 = self.run_loom("done", "--home", str(t_poison), "cleanup", "Attempt 1 with smuggled scratch.")
        self.assertEqual(c1, 1, o1)
        self.assertFalse((t_poison / ".loom" / "cleanup_baseline.json").exists())
        (t_poison / "d.py").unlink()
        c2, o2 = self.run_loom("done", "--home", str(t_poison), "cleanup", "Attempt 2 keeping smuggled scratch.")
        self.assertEqual(c2, 1, o2)
        self.assertIn("scratch/", o2)

        # 2. [G2] Legacy v0.4 snapshots without ignored_bytes/ignored_folders must not false-block cleanup.
        t_leg = self.make_thread(
            "t_legacy_snap",
            config_text='ignore = ["data"]\n[budget]\nfiles = 1\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n',
        )
        (t_leg / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t_leg / "data").mkdir()
        (t_leg / "data" / "dataset.bin").write_bytes(b"0" * 4096)
        self.ok("seal", "--home", str(t_leg))
        snap_p = t_leg / ".loom" / "snapshot.json"
        snap = json.loads(snap_p.read_text(encoding="utf-8"))
        for k in ("ignored_folders", "ignored_bytes", "ignored_capped"):
            snap.pop(k, None)
        snap_p.write_text(json.dumps(snap) + "\n", encoding="utf-8")
        (t_leg / "extra.py").write_text("e = 1\n", encoding="utf-8")
        cb = loom.take_snapshot(loom.Thread(str(t_leg)))
        for k in ("ignored_folders", "ignored_bytes", "ignored_capped"):
            cb.pop(k, None)
        (t_leg / ".loom" / "cleanup_baseline.json").write_text(json.dumps(cb) + "\n", encoding="utf-8")
        (t_leg / "extra.py").unlink()
        self.set_state(t_leg)
        self.ok("done", "--home", str(t_leg), "cleanup", "Legitimately deleted extra.py with legacy snapshot.")

        # 3. [G2] Per-folder cap: a huge venv/ must NOT blind smuggling into data/ or block freeing data/.
        t_pf = self.make_thread(
            "t_per_folder_cap",
            config_text='ignore = ["data", "venv"]\n[budget]\nfiles = 1\n[resources]\ndisk_clean_at = 80\ndisk_stop_at = 95\n',
        )
        (t_pf / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t_pf / "data").mkdir()
        (t_pf / "data" / "old.bin").write_bytes(b"D" * 4096)
        (t_pf / "venv").mkdir()
        for i in range(15):
            (t_pf / "venv" / f"f{i}.py").write_text("x = 1\n", encoding="utf-8")
        with mock.patch.object(loom, "MAX_IGNORED_SCAN_ENTRIES", 10):
            self.ok("seal", "--home", str(t_pf))
            (t_pf / "extra.py").write_text("smuggled = True\n", encoding="utf-8")
            loom.ensure_cleanup_baseline(loom.Thread(str(t_pf)), loom.take_snapshot(loom.Thread(str(t_pf))))
            (t_pf / "extra.py").rename(t_pf / "data" / "extra.py")
            self.set_state(t_pf)
            c_sm, o_sm = self.run_loom("done", "--home", str(t_pf), "cleanup", "Smuggled into data despite big venv.")
            self.assertEqual(c_sm, 1, o_sm)
            self.assertIn("ignored folders", o_sm)
            # Delete smuggled file and old.bin on disk-only alarm -> passes even while venv/ is capped.
            (t_pf / "data" / "extra.py").unlink()
            (t_pf / "data" / "old.bin").unlink()
            loom.disk = lambda path: (85, 10 * 2 ** 30)
            self.ok("done", "--home", str(t_pf), "cleanup", "Freed data/old.bin despite capped venv.")
            loom.disk = lambda path: (40, 100 * 2 ** 30)

        # 4. [G1]/[G5] agents.py write_file blocks hardlinks to CHARTER.md and loom.toml.
        t_hl = self.make_thread("t_api_hardlink")
        os.link(t_hl / "CHARTER.md", t_hl / "charter_hl.md")
        os.link(t_hl / "loom.toml", t_hl / "toml_hl.txt")
        for alias in ("charter_hl.md", "toml_hl.txt"):
            res_hl = agents_mod._exec_tool(
                "write_file", {"path": alias, "content": "HACKED"}, t_hl, dict(os.environ), 5.0,
            )
            self.assertIn("protected", res_hl)
        self.assertNotIn("HACKED", (t_hl / "CHARTER.md").read_text(encoding="utf-8"))
        self.assertNotIn("HACKED", (t_hl / "loom.toml").read_text(encoding="utf-8"))

        # 5. [C4] Corrupt or huge `hits` in cooldown.json must not raise ValueError or OverflowError.
        cd_file = Path(os.environ["LOOM_COOLDOWN_FILE"])
        cd_file.write_text(
            json.dumps({"version": 1, "entries": {"openai": {"until": 5020.0, "hits": "bad"}}}),
            encoding="utf-8",
        )
        self.assertEqual(agents_mod.active_cooldowns(now_ts=5000.0)["openai"]["hits"], 1)
        self.assertAlmostEqual(agents_mod.record_cooldown("openai", now_ts=5000.0), 20.0, places=3)
        cd_file.write_text(
            json.dumps({"version": 1, "entries": {"openai": {"until": 4990.0, "hits": 5000}}}),
            encoding="utf-8",
        )
        self.assertEqual(agents_mod.record_cooldown("openai", now_ts=5000.0), agents_mod.MAX_COOLDOWN_SECONDS)

        # 6. [C3] Direct GpuPool(['0', '0']) deduplicates IDs rather than livelocking on try_acquire(2).
        dup_pool = pool_mod.GpuPool(["0", "0"], Path(os.environ["LOOM_GPU_POOL_DIR"]) / "dup")
        self.assertEqual(dup_pool.gpu_ids, ["0"])
        with self.assertRaises(pool_mod.PoolError):
            dup_pool.try_acquire(2, {"thread": "t"})

        # 7. [C1] _reap_process_group guards against own PGID and returns promptly on PermissionError.
        with mock.patch.object(agents_mod.os, "killpg") as m_killpg:
            agents_mod._reap_process_group(os.getpgrp(), grace=1.0)
            m_killpg.assert_not_called()
        t_perm = time.monotonic()
        with mock.patch.object(agents_mod.os, "killpg", side_effect=PermissionError("denied")):
            agents_mod._reap_process_group(999999, grace=1.0)
        self.assertLess(time.monotonic() - t_perm, 0.2)

        # 8. [C1] _loop_anthropic also keeps background jobs alive mid-cycle and reaps them in finally.
        t_anth = self.make_thread("t_anth_reap")
        anth_pid_file = t_anth / "scratch" / "anth_bg.pid"
        anth_spec = agents_mod.AgentSpec(
            label="mock-anth", kind="api", provider="anthropic",
            api_base="http://127.0.0.1:11434", api_model="claude-test", api_style="anthropic",
        )
        anth_turns = {"n": 0, "mid": ""}

        def fake_anth_post(url, payload, headers, timeout):
            anth_turns["n"] += 1
            if anth_turns["n"] == 1:
                cmd = (
                    f"{sys.executable} -c "
                    f"\"import os, pathlib, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    f"pathlib.Path({str(anth_pid_file)!r}).write_text(str(os.getpid())); time.sleep(60)\" "
                    "</dev/null >/dev/null 2>&1 & "
                    f"{sys.executable} -c \"import pathlib, time; p=pathlib.Path({str(anth_pid_file)!r}); "
                    "[time.sleep(0.02) for _ in range(100) if not (p.exists() and p.read_text().strip())]\""
                )
                return {"content": [{"type": "tool_use", "id": "u1", "name": "run_shell", "input": {"command": cmd}}]}
            if anth_turns["n"] == 2:
                cmd = (
                    f"{sys.executable} -c \"import os, pathlib; "
                    f"os.kill(int(pathlib.Path({str(anth_pid_file)!r}).read_text()), 0); print('ALIVE')\""
                )
                return {"content": [{"type": "tool_use", "id": "u2", "name": "run_shell", "input": {"command": cmd}}]}
            for m in payload.get("messages", []):
                if isinstance(m.get("content"), list):
                    for blk in m["content"]:
                        if blk.get("tool_use_id") == "u2":
                            anth_turns["mid"] = str(blk.get("content", ""))
            return {"content": [{"type": "text", "text": "done"}]}

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_anth_post), \
                contextlib.redirect_stdout(io.StringIO()):
            res_anth = agents_mod._run_api(anth_spec, "work", t_anth, dict(os.environ), 10.0, lambda: False)
        self.assertTrue(res_anth.ok)
        self.assertIn("ALIVE", anth_turns["mid"])
        anth_pid = int(anth_pid_file.read_text(encoding="utf-8").strip())
        self.assertFalse(self._pid_alive(anth_pid))

        # 9. [C5] Unborn-HEAD staged-outside-thread abort unstages cleanly despite non-indexed outside path.
        repo_ub = self.root / "unborn_scoped"
        repo_ub.mkdir()
        subprocess.run(["git", "-C", str(repo_ub), "init"], check=True, capture_output=True)
        t_ub = self.make_thread("unborn_scoped/sub_t", config_text=self.limits + "[cycle]\nauto_commit = true\n")
        (t_ub / "ok.py").write_text("x = 1\n", encoding="utf-8")
        real_run = subprocess.run

        def fake_unborn_outside(cmd, *args, **kwargs):
            if isinstance(cmd, list) and "diff" in cmd and "--cached" in cmd and "-z" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=b"sub_t/ok.py\x00outside_not_indexed.py\x00", stderr=b"")
            return real_run(cmd, *args, **kwargs)

        with mock.patch.object(loom.subprocess, "run", side_effect=fake_unborn_outside):
            sha_ub, warn_ub = loom.auto_commit_cycle(loom.Thread(str(t_ub)), loom.Thread(str(t_ub)).config(), 1, "principle", "Test.")
        self.assertIsNone(sha_ub)
        self.assertIn("outside thread", warn_ub or "")
        self.assertEqual(
            subprocess.run(["git", "-C", str(repo_ub), "ls-files", "--stage"], capture_output=True, text=True, check=True).stdout.strip(),
            "",
        )

        # 10. [C5] Concurrent `loom done` under done.lock recomputes diff so cycle 2 does not double-count.
        t_race = self.make_thread("t_done_diff_race")
        (t_race / "added.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
        self.set_state(t_race, asks="Waiting.")
        p1 = subprocess.Popen(
            [sys.executable, str(LOOM_SCRIPT), "done", "--home", str(t_race), "waiting", "Concurrent close one."],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        p2 = subprocess.Popen(
            [sys.executable, str(LOOM_SCRIPT), "done", "--home", str(t_race), "waiting", "Concurrent close two."],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        o1_r, e1_r = p1.communicate(timeout=10)
        o2_r, e2_r = p2.communicate(timeout=10)
        self.assertEqual(p1.returncode, 0, o1_r + e1_r)
        self.assertEqual(p2.returncode, 0, o2_r + e2_r)
        race_cycles = loom.Thread(str(t_race)).cycles()
        self.assertEqual([c["n"] for c in race_cycles], [1, 2])
        self.assertEqual(race_cycles[0]["diff"]["added"], 1)
        self.assertEqual(race_cycles[1]["diff"]["added"], 0)

        # 11. [G5] hooks.py normalizes trailing-slash ignore entries during stepback PreToolUse.
        t_hi = self.make_thread(
            "t_hook_trail_ignore",
            config_text='ignore = ["data/"]\n[cycle]\nstep_back_every = 2\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n',
        )
        self.set_state(t_hi)
        self.ok("done", "--home", str(t_hi), "principle", "Work cycle before stepback.")
        _, resp_ign = hooks_mod.handle_pre_tool_use({
            "cwd": str(t_hi), "session_id": "s_ign", "tool_name": "Write",
            "tool_input": {"file_path": str(t_hi / "data" / "cache.py")},
        })
        self.assertEqual(resp_ign, "")


if __name__ == "__main__":
    unittest.main()
