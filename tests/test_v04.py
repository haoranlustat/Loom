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

    def test_auto_commit_tricky_filenames_worktree_embedded_repo_and_hook_rollback(self):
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

        # Failing pre-commit hook on unborn HEAD must unstage cleanly.
        hook = t / ".git" / "hooks" / "pre-commit"
        hook.write_text("#!/bin/sh\necho blocked >&2\nexit 1\n", encoding="utf-8")
        hook.chmod(0o755)
        self.set_state(t)
        out_unborn = self.ok("done", "--home", str(t), "principle", "Failed pre-commit on unborn HEAD.")
        self.assertIn("auto_commit failed", out_unborn)
        self.assertEqual(self._git(t, "ls-files", "--stage").stdout.strip(), "")

        # Removing failing hook commits spaces/quotes/unicode while skipping data/ and embedded vendor_repo/.
        hook.unlink()
        self.set_state(t)
        out_ok = self.ok("done", "--home", str(t), "principle", "Committed tricky filenames cleanly.")
        self.assertIn("[commit ", out_ok)
        tracked = set(self._git(t, "ls-files", "-z").stdout.split("\x00"))
        self.assertIn('my file "1".py', tracked)
        self.assertIn("café.py", tracked)
        self.assertNotIn("data/dump.csv", tracked)
        self.assertFalse(any("vendor_repo" in p for p in tracked))

        # Failing pre-commit hook on normal HEAD (with deletion + addition) must unstage cleanly.
        (t / "café.py").unlink()
        (t / "added.py").write_text("c = 3\n", encoding="utf-8")
        hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        hook.chmod(0o755)
        self.set_state(t)
        out_norm = self.ok("done", "--home", str(t), "principle", "Failed pre-commit on normal HEAD.")
        self.assertIn("auto_commit failed", out_norm)
        self.assertEqual(self._git(t, "diff", "--cached", "--name-only").stdout.strip(), "")

        # Remove hook -> commits deletion and addition; worktree also commits cleanly.
        hook.unlink()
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

        # Exponential backoff: 30s -> 60s -> 120s, resets after clear_cooldown.
        d1 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1000.0)
        d2 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1005.0)
        d3 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1010.0)
        self.assertEqual((d1, d2, d3), (30.0, 60.0, 120.0))
        agents_mod.clear_cooldown("claude", now_ts=1015.0)
        self.assertEqual(agents_mod.cooldown_remaining("claude", now_ts=1015.0)[0], 0.0)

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


if __name__ == "__main__":
    unittest.main()
