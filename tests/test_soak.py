"""Long-horizon constant-space soak and multi-thread GPU stress tests for Loom.

Standard library only (Python 3.11+):
  PYTHONDONTWRITEBYTECODE=1 python3 -W default -m unittest tests/test_soak.py -v

Covers the deterministic 50-cycle single-thread soak test (verifying bounded log
rotation, snapshot cache, hook session LRU, and git checkpointing) and the
10-thread x 4-GPU portfolio stress test (SIGKILL reclamation, 429 cooldown burst,
stepback, and report verification).
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from _helpers import (
    LOOM_SCRIPT,
    LoomTestBase,
    STATE_TPL,
    agents_mod,
    loom,
    pool_mod,
)


class TestFiftyCycleSoak(unittest.TestCase):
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
            "LOOM_API_RETRY_DELAY",
        ):
            os.environ.pop(key, None)
        os.environ["LOOM_COOLDOWN_FILE"] = str(self.env_dir / "cooldown.json")
        os.environ["LOOM_GPU_POOL_DIR"] = str(self.env_dir / "gpus")
        os.environ["LOOM_AGENTS_FILE"] = str(self.env_dir / "empty_agents.toml")
        self._probes = (loom.disk, loom.gpus)
        loom.disk = lambda path: (42, 400 * 2 ** 30)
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

    def _init_git(self, repo: Path) -> None:
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "Loom Soak"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "soak@loom.local"], cwd=repo, check=True)

    def _write_state(self, folder: Path, big: str, nxt: str, asks: str = "Nothing.") -> None:
        (folder / "STATE.md").write_text(
            STATE_TPL.format(big=big, next=nxt, asks=asks), encoding="utf-8",
        )

    def test_fifty_cycle_single_thread_soak_and_constant_space_bounds(self):
        t0 = time.monotonic()
        folder = self.root / "soak_thread"
        self.ok("init", str(folder))
        self._init_git(folder)

        charter = re.sub(r"<[^>]+>", "Maintain constant-space integrity across 50 research cycles.", loom.CHARTER_TEMPLATE)
        (folder / "CHARTER.md").write_text(charter, encoding="utf-8")
        # log_max_mb = 0.002 (~2097 bytes) triggers frequent in-process run.log rotation.
        (folder / "loom.toml").write_text(
            "[budget]\nfiles = 6\ndepth = 2\nstate_lines = 120\n"
            "[cycle]\nstep_back_every = 5\ndetail_streak = 3\nauto_commit = true\n"
            "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\nlog_max_mb = 0.002\n",
            encoding="utf-8",
        )
        (folder / "model.py").write_text("VERSION = 0\n", encoding="utf-8")
        (folder / "eval.py").write_text("SCORE = 0.0\n", encoding="utf-8")
        self.ok("seal", "--home", str(folder))
        thread = loom.Thread(str(folder))

        # Track key milestone assertions across the 50 cycles.
        milestones = {
            "detail_streak_refused_done": False,
            "oscillation_triggered": False,
            "cleanup_refused_addition": False,
            "cleanup_completed": False,
            "waiting_answered": False,
            "rollback_restored": False,
            "periodic_stepback_triggered": False,
        }

        # Synthetic agent executed by REAL loom.cmd_run() for every cycle.
        # Emits noisy stdout so in-process run.log rotation fires repeatedly.
        def fake_invoke(spec, prompt, cwd, env, timeout=None, cycle_closed=None):
            n = len(thread.cycles()) + 1
            mode = env.get("LOOM_CYCLE_MODE", "work")
            # Emit ~650 bytes per cycle to guarantee run.log crosses 2097 bytes repeatedly.
            print(f"[soak-cycle-{n:02d}] mode={mode} " + ("logdata-" * 75), flush=True)

            # Phase 1 (cycles 1-3): 3 consecutive detail cycles -> detail_streak = 3 forces stepback.
            if n in (1, 2, 3):
                (folder / "model.py").write_text(f"VERSION = {n}\nDATA = '{'x' * (40 + n)}'\n", encoding="utf-8")
                self._write_state(folder, f"Detail iteration {n}.", f"Detail plan step {n + 1}.")
                self.ok("done", "--home", str(folder), "detail", f"Completed detail tuning cycle {n} cleanly.")
                return agents_mod.RunResult(ok=True)

            # Cycle 4: forced stepback from detail_streak. Refused `done detail` must leak 0 cache blobs.
            if n == 4:
                self.assertEqual(mode, "stepback")
                self.assertIn("detail", loom.step_back_due(thread) or "")
                cache_dir = thread.store / "snapshot_cache"
                before_blobs = set(p.name for p in cache_dir.iterdir()) if cache_dir.is_dir() else set()
                rc_ref, out_ref = self.run_loom(
                    "done", "--home", str(folder), "detail", "Trying to skip forced stepback cycle.",
                )
                self.assertEqual(rc_ref, 1, out_ref)
                after_blobs = set(p.name for p in cache_dir.iterdir()) if cache_dir.is_dir() else set()
                self.assertEqual(before_blobs, after_blobs)
                milestones["detail_streak_refused_done"] = True
                self._write_state(folder, "Stepped back after detail streak.", "Plan Alpha hypothesis.")
                self.ok("done", "--home", str(folder), "stepback", "Reviewed 3 detail runs and pivoted plan.")
                return agents_mod.RunResult(ok=True)

            # Phase 2 (cycles 5-7): A -> B -> A oscillation in `## Next` triggers early stepback!
            if n == 5:
                (folder / "model.py").write_text("VERSION = 5\nPLAN = 'A1'\n", encoding="utf-8")
                self._write_state(folder, "Testing Plan A.", "Run Plan A experiment.")
                self.ok("done", "--home", str(folder), "principle", "Executed hypothesis Plan A first pass.")
                return agents_mod.RunResult(ok=True)
            if n == 6:
                (folder / "model.py").write_text("VERSION = 6\nPLAN = 'B'\n", encoding="utf-8")
                self._write_state(folder, "Testing Plan B.", "Run Plan B experiment.")
                self.ok("done", "--home", str(folder), "principle", "Executed hypothesis Plan B comparison.")
                return agents_mod.RunResult(ok=True)
            if n == 7:
                (folder / "model.py").write_text("VERSION = 7\nPLAN = 'A2'\n", encoding="utf-8")
                self._write_state(folder, "Back to Plan A.", "Run Plan A experiment.")
                self.ok("done", "--home", str(folder), "principle", "Repeated Plan A next step causing oscillation.")
                return agents_mod.RunResult(ok=True)
            if n == 8:
                due_msg = loom.step_back_due(thread) or ""
                self.assertEqual(mode, "stepback")
                self.assertIn("oscillating", due_msg)
                milestones["oscillation_triggered"] = True
                self._write_state(folder, "Broke oscillation loop.", "Proceed to clean baseline work.")
                self.ok("done", "--home", str(folder), "stepback", "Resolved oscillating Next plan cleanly.")
                return agents_mod.RunResult(ok=True)

            # Phase 3 (cycle 9): entered in `cleanup` mode (extra files planted before this run segment).
            if n == 9:
                self.assertEqual(mode, "cleanup")
                self.assertTrue((thread.store / "cleanup_baseline.json").is_file())
                # Adding a brand-new code file during cleanup MUST be refused by cleanup baseline!
                (folder / "sneaky_new.py").write_text("BAD = 1\n", encoding="utf-8")
                for idx in range(5):
                    p = folder / f"bloat_{idx}.py"
                    if p.exists():
                        p.unlink()
                self._write_state(folder, "Tried adding file during cleanup.", "Clean properly.")
                rc_add, out_add = self.run_loom(
                    "done", "--home", str(folder), "cleanup", "Attempted cleanup while smuggling sneaky_new.py.",
                )
                self.assertEqual(rc_add, 1, out_add)
                self.assertIn("Cleanup cannot add new files", out_add)
                milestones["cleanup_refused_addition"] = True
                # Remove the smuggled file -> cleanup now succeeds and clears cleanup_baseline.json.
                (folder / "sneaky_new.py").unlink()
                self._write_state(folder, "Cleaned excess files.", "Ask researcher about schedule.")
                self.ok("done", "--home", str(folder), "cleanup", "Pruned temporary bloat files back under budget.")
                self.assertFalse((thread.store / "cleanup_baseline.json").exists())
                milestones["cleanup_completed"] = True
                return agents_mod.RunResult(ok=True)

            # Phase 4 (cycle 10): `waiting` cycle pauses cmd_run for researcher `loom answer`.
            if n == 10:
                self._write_state(
                    folder, "Need researcher input.", "Resume once answered.",
                    asks="Should we switch to cosine LR schedule?",
                )
                self.ok("done", "--home", str(folder), "waiting", "Waiting on researcher schedule choice.")
                return agents_mod.RunResult(ok=True)

            # Phase 5 (cycles 11-12): 2 work cycles before external `loom rollback 11` check.
            if n == 11:
                (folder / "model.py").write_text("VERSION = 11\nCHECKPOINT = 'GOOD'\n", encoding="utf-8")
                self._write_state(folder, "Good checkpoint 11.", "Try risky change 12.")
                self.ok("done", "--home", str(folder), "principle", "Recorded clean checkpoint at cycle 11.")
                return agents_mod.RunResult(ok=True)
            if n == 12:
                (folder / "model.py").write_text("VERSION = 12\nCHECKPOINT = 'BROKEN'\n", encoding="utf-8")
                self._write_state(folder, "Broken experiment 12.", "Evaluate rollback need.")
                self.ok("done", "--home", str(folder), "detail", "Introduced regression in cycle 12.")
                return agents_mod.RunResult(ok=True)

            # Phase 6 (remaining cycles through 50): steady principle/detail + periodic stepback!
            if mode == "stepback":
                if "cycles of work since the last step back" in (loom.step_back_due(thread) or ""):
                    milestones["periodic_stepback_triggered"] = True
                self._write_state(folder, f"Periodic reflection at cycle {n}.", f"Unique plan after cycle {n}.")
                self.ok("done", "--home", str(folder), "stepback", f"Stepped back on schedule at cycle {n}.")
                return agents_mod.RunResult(ok=True)

            # Mutate tracked code files every work cycle to stress snapshot_cache pruning + overlong note cap!
            (folder / "model.py").write_text(f"VERSION = {n}\nSTEP = {n * 7}\n", encoding="utf-8")
            (folder / "eval.py").write_text(f"SCORE = {n / 100.0:.3f}\n", encoding="utf-8")
            self._write_state(folder, f"Progressing at cycle {n}.", f"Unique next step {n + 1}.")
            kind = "principle" if (n % 2 == 0) else "detail"
            note = (
                f"Cycle {n} long note " + ("detail " * 90)
                if n == 30
                else f"Completed {kind} cycle {n} with verified progress."
            )
            self.ok("done", "--home", str(folder), kind, note)
            return agents_mod.RunResult(ok=True)

        # Open a real .loom/run.log file descriptor and dup2 it onto stdout so cmd_run's
        # in-process `_rotate_run_log(..., in_process=True)` genuinely rotates & reopens run.log!
        log_path = thread.store / "run.log"
        saved_stdout_fd = os.dup(1)
        log_fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(log_fd, 1)
        os.close(log_fd)

        def run_segment(max_cycles: int) -> int:
            sys.stdout.flush()
            with mock.patch.object(agents_mod, "invoke", side_effect=fake_invoke):
                return loom.main([
                    "run", "--home", str(folder),
                    "--max-cycles", str(max_cycles), "--pause", "0",
                    "--", sys.executable, "-c", "pass",
                ])

        try:
            # Segment 1: cycles 1..8 (detail_streak -> stepback, A->B->A oscillation -> stepback).
            self.assertEqual(run_segment(8), 0)
            self.assertEqual(len(thread.cycles()), 8)

            # Plant 5 extra code files (7 > budget.files=6) to trigger cleanup mode + baseline.
            for idx in range(5):
                (folder / f"bloat_{idx}.py").write_text(f"BLOAT = {idx}\n", encoding="utf-8")

            # Segment 2: cycles 9 (cleanup) and 10 (waiting -> cmd_run stops cleanly on waiting).
            self.assertEqual(run_segment(5), 0)
            self.assertEqual(len(thread.cycles()), 10)
            self.assertEqual(thread.cycles()[-1]["kind"], "waiting")

            # Researcher unblocks with real `loom answer`.
            self.ok(
                "answer", "--home", str(folder),
                "Use cosine schedule and run cycle 11 checkpoint.",
                "--next", "Build checkpoint 11 with cosine schedule.",
            )
            milestones["waiting_answered"] = True

            # Segment 3: cycles 11..12, then test real `loom rollback 11` (becomes cycle 13)!
            self.assertEqual(run_segment(2), 0)
            self.assertEqual(len(thread.cycles()), 12)
            self.assertIn("BROKEN", (folder / "model.py").read_text(encoding="utf-8"))

            self.ok("rollback", "--home", str(folder), "11")
            self.assertEqual(len(thread.cycles()), 13)
            self.assertEqual(thread.cycles()[-1]["kind"], "rollback")
            self.assertIn("GOOD", (folder / "model.py").read_text(encoding="utf-8"))
            self.assertIsNone(loom.step_back_due(thread))
            milestones["rollback_restored"] = True

            # Disable per-cycle git subprocess overhead after verifying auto_commit + rollback,
            # keeping the remaining 37 soak cycles deterministic and well under CI time budgets.
            cfg_fast = (folder / "loom.toml").read_text(encoding="utf-8").replace(
                "auto_commit = true", "auto_commit = false",
            )
            (folder / "loom.toml").write_text(cfg_fast, encoding="utf-8")
            self.ok("seal", "--home", str(folder))

            # Segment 4: remaining 37 cycles -> exact 50 cycles total!
            self.assertEqual(run_segment(37), 0)
            self.assertEqual(len(thread.cycles()), 50)
        finally:
            sys.stdout.flush()
            os.dup2(saved_stdout_fd, 1)
            os.close(saved_stdout_fd)

        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 8.0, f"50-cycle soak exceeded 8s budget ({elapsed:.2f}s)")

        # Verify EVERY milestone and EVERY cycle kind was genuinely exercised.
        for name, hit in milestones.items():
            self.assertTrue(hit, f"soak milestone not hit: {name}")

        cycles = thread.cycles()
        self.assertEqual(len(cycles), 50)
        kinds = {c["kind"] for c in cycles}
        self.assertTrue(
            {"principle", "detail", "stepback", "cleanup", "waiting", "rollback"}.issubset(kinds),
            f"missing cycle kinds: {kinds}",
        )

        # Constant-space invariant 1: `run.log` rotated (`run.log.1` exists and `run.log` bounded).
        rotated = thread.store / "run.log.1"
        self.assertTrue(rotated.is_file(), "expected .loom/run.log.1 after in-process rotation")
        self.assertGreater(rotated.stat().st_size, 0)
        self.assertLess(log_path.stat().st_size, 16384)

        # Constant-space invariant 2: `snapshot_cache/` strictly pruned to O(live files), never O(50)!
        cache_dir = thread.store / "snapshot_cache"
        cached_blobs = list(cache_dir.iterdir()) if cache_dir.is_dir() else []
        live_files = thread.files()
        self.assertLessEqual(
            len(cached_blobs), len(live_files) + 2,
            f"snapshot_cache leaked blobs: {len(cached_blobs)} blobs vs {len(live_files)} live files",
        )

        # Constant-space invariant 3: bounded `cycles.jsonl` bytes/cycle & note length <= MAX_NOTE_CHARS.
        ledger_bytes = (thread.store / "cycles.jsonl").stat().st_size
        self.assertLess(ledger_bytes / len(cycles), 900.0, f"cycles.jsonl bloat: {ledger_bytes}B / 50")
        for rec in cycles:
            self.assertLessEqual(len(rec["note"]), loom.MAX_NOTE_CHARS)

        # Zero leaked locks, zero temp files, zero dangling cleanup baseline, clean `loom check --json`.
        self.assertIsNone(loom.running_info(thread))
        probe_lock = loom.ThreadLock(thread)
        probe_lock.acquire({"pid": os.getpid(), "agent": "soak-probe"})
        probe_lock.release()
        self.assertFalse((thread.store / "cleanup_baseline.json").exists())
        leftover_tmps = [p.name for p in thread.store.rglob("*.tmp.*")]
        self.assertEqual(leftover_tmps, [])

        chk_code, chk_out = self.run_loom("check", "--home", str(folder), "--json")
        self.assertEqual(chk_code, 0, chk_out)
        chk = json.loads(chk_out)
        self.assertTrue(chk["ok"])
        self.assertEqual(chk["sealed"], "sealed")
        self.assertEqual(chk["blocking"], [])
        self.assertEqual(chk["untidy"], [])


class TestTenThreadFourGpuPortfolioStress(LoomTestBase):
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
