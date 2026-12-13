"""Fast deterministic 50-cycle single-thread soak test for Loom v0.9.0.

Standard library only (Python 3.11+): python3 -W default -m unittest tests/test_v09_soak.py -v
Exercises work (`principle`/`detail`), `detail_streak`, forced `stepback`, `A -> B -> A`
oscillation, `cleanup` baseline enforcement, `waiting` + `loom answer`, `rollback`,
in-process `run.log` rotation, and constant-space `.loom/` invariants in < 8 seconds.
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
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v09_soak_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")
agents_mod = loom._agents

STATE_TPL = (
    "# State\n\n## Big picture\n{big}\n\n## Next\n{next}\n\n"
    "## Waiting on the researcher\n{asks}\n"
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


if __name__ == "__main__":
    unittest.main()
