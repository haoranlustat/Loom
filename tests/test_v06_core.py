"""Unit and integration tests for Loom v0.6.0 Core (Slice A).

Standard library only (Python 3.11+): python3 -W default -m unittest tests/test_v06_core.py -v
Covers:
  1. Version bump to 0.6.0
  2. Constant-space .loom/last_run.json lifecycle, no startup clobbering, exact staleness/clearing
     rules, and FAILED surfacing in watch_snapshot, render_watch, and describe (`loom threads`)
  3. Per-cycle `duration_s` and `gpu` telemetry in cmd_run / cmd_done, env bleed stripping in
     _spawn_background / run_verify_cmd, and strict validation/sanitization
  4. claims.py hygiene parity: thread-ID atomic_write temp names, O_CLOEXEC + non-inheritable
     append_jsonl FDs, concurrent thread safety, and examples/claims expected output parity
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
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"
LOOM_SCRIPT = SCRIPTS / "loom.py"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v06_core_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")
pool_mod = loom._pool
claims_mod = loom._claims

STATE_TPL = (
    "# State\n\n## Big picture\n{big}\n\n## Next\n{next}\n\n"
    "## Waiting on the researcher\n{asks}\n"
)


class V06CoreBase(unittest.TestCase):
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

    def make_closer(self, name: str, *, kind: str = "principle", sleep_s: float = 0.0) -> Path:
        script = self.env_dir / f"{name}.py"
        if kind == "finished":
            next_expr = "'None.'"
            asks_expr = "'Nothing.'"
        elif kind == "waiting":
            next_expr = "f'Wait step {n}.'"
            asks_expr = "'Need researcher decision.'"
        else:
            next_expr = "f'Next step {n + 1}.'"
            asks_expr = "'Nothing.'"
        script.write_text(
            textwrap.dedent(f"""\
                import pathlib, subprocess, sys, time
                if {sleep_s} > 0:
                    time.sleep({sleep_s})
                log = pathlib.Path(".loom/cycles.jsonl")
                n = len(log.read_text(encoding="utf-8").splitlines()) + 1 if log.exists() else 1
                pathlib.Path("STATE.md").write_text(
                    f"# State\\n\\n## Big picture\\nCompleted cycle {{n}}.\\n\\n"
                    f"## Next\\n" + ({next_expr}) + "\\n\\n"
                    f"## Waiting on the researcher\\n" + ({asks_expr}) + "\\n",
                    encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, sys.argv[1], "done", {kind!r}, f"Closed cycle {{n}} via {name}."],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )
        return script


class TestVersionV06(V06CoreBase):
    def test_version_is_0_6_0(self):
        semver = tuple(int(p) for p in loom.__version__.split("."))
        self.assertGreaterEqual(semver, (0, 6, 0))
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), f"loom {loom.__version__}")


class TestLastRunAndFailedSurfacing(V06CoreBase):
    def test_clean_stops_record_exit_0_and_never_surface_failed(self):
        # 1. Normal max-cycles completion -> IDLE, exit_code == 0.
        t_ok = self.make_thread("t_ok")
        closer = self.make_closer("closer_ok")
        self.ok(
            "run", "--home", str(t_ok), "--pause", "0", "--max-cycles", "1",
            "--", sys.executable, str(closer), str(LOOM_SCRIPT),
        )
        lr = loom.load_last_run(loom.Thread(str(t_ok)))
        self.assertIsNotNone(lr)
        self.assertEqual(lr["exit_code"], 0)
        self.assertEqual(lr["cycles_closed"], 1)
        self.assertEqual(lr["attempts"], 1)
        self.assertEqual(lr["last_cycle_n"], 1)
        self.assertGreaterEqual(lr["elapsed_seconds"], 0.0)
        self.assertIn("ts", lr)
        self.assertIn("agent", lr)
        self.assertFalse(loom.is_last_run_failed(lr, loom.Thread(str(t_ok)).cycles()))

        snap = loom.watch_snapshot([t_ok])
        self.assertEqual(snap["counts"]["failed"], 0)
        self.assertEqual(snap["threads"][0]["state"], "IDLE")
        self.assertEqual(snap["threads"][0]["last_run"], lr)
        self.assertNotIn("FAILED", self.ok("threads", str(t_ok)))

        # 2. Finished and waiting stops -> FINISHED / WAITING, exit_code == 0.
        t_fin = self.make_thread("t_fin")
        closer_fin = self.make_closer("closer_fin", kind="finished")
        self.ok(
            "run", "--home", str(t_fin), "--pause", "0", "--max-cycles", "2",
            "--", sys.executable, str(closer_fin), str(LOOM_SCRIPT),
        )
        self.assertEqual(loom.load_last_run(loom.Thread(str(t_fin)))["exit_code"], 0)
        self.assertEqual(loom.watch_snapshot([t_fin])["threads"][0]["state"], "FINISHED")

        t_wait = self.make_thread("t_wait")
        closer_wait = self.make_closer("closer_wait", kind="waiting")
        self.ok(
            "run", "--home", str(t_wait), "--pause", "0", "--max-cycles", "2",
            "--", sys.executable, str(closer_wait), str(LOOM_SCRIPT),
        )
        self.assertEqual(loom.load_last_run(loom.Thread(str(t_wait)))["exit_code"], 0)
        self.assertEqual(loom.watch_snapshot([t_wait])["threads"][0]["state"], "WAITING")

        # 3. Clean .loom/STOP stop between cycles -> IDLE, exit_code == 0.
        t_stop = self.make_thread("t_stop_clean")
        stop_worker = self.env_dir / "stop_trigger.py"
        stop_worker.write_text(
            textwrap.dedent("""\
                import pathlib, subprocess, sys
                pathlib.Path("STATE.md").write_text(
                    "# State\\n\\n## Big picture\\nCycle 1.\\n\\n## Next\\nStep 2.\\n\\n"
                    "## Waiting on the researcher\\nNothing.\\n", encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, sys.argv[1], "done", "principle", "Closed cycle before STOP."],
                    check=True, capture_output=True,
                )
                pathlib.Path(".loom/STOP").write_text("stop now\\n", encoding="utf-8")
            """),
            encoding="utf-8",
        )
        self.ok(
            "run", "--home", str(t_stop), "--pause", "0", "--max-cycles", "3",
            "--", sys.executable, str(stop_worker), str(LOOM_SCRIPT),
        )
        lr_stop = loom.load_last_run(loom.Thread(str(t_stop)))
        self.assertEqual(lr_stop["exit_code"], 0)
        self.assertIn(".loom/STOP", lr_stop["reason"])
        self.assertEqual(loom.watch_snapshot([t_stop])["threads"][0]["state"], "IDLE")

    def test_failed_runs_exit_1_and_2_surface_in_watch_and_threads(self):
        # 1. Exit code 1 (unclosed attempts).
        t_fail = self.make_thread("t_fail1")
        code, _ = self.run_loom(
            "run", "--home", str(t_fail), "--pause", "0", "--max-cycles", "2",
            "--", sys.executable, "-c", "print('did not close')",
        )
        self.assertEqual(code, 1)
        lr = loom.load_last_run(loom.Thread(str(t_fail)))
        self.assertIsNotNone(lr)
        self.assertEqual(lr["exit_code"], 1)
        self.assertEqual(lr["cycles_closed"], 0)
        self.assertEqual(lr["attempts"], 2)
        self.assertEqual(lr["last_cycle_n"], 0)
        self.assertIn("without closing a cycle", lr["reason"])

        snap = loom.watch_snapshot([t_fail])
        self.assertEqual(snap["counts"]["failed"], 1)
        self.assertEqual(snap["threads"][0]["state"], "FAILED")
        self.assertEqual(snap["threads"][0]["last_run"], lr)
        self.assertTrue(
            any("last run failed (exit 1):" in a for a in snap["threads"][0]["alerts"]),
            snap["threads"][0]["alerts"],
        )

        rendered = loom.render_watch([t_fail], snap=snap)
        self.assertIn("1 failed", rendered)
        self.assertIn("FAILED", rendered)
        self.assertIn("last run failed (exit 1):", rendered)

        threads_out = self.ok("threads", str(t_fail))
        self.assertIn("t_fail1: FAILED (exit 1)", threads_out)
        self.assertIn("!     last run failed (exit 1):", threads_out)

        # 2. Exit code 2 (post-lock PoolError on --gpu-wait timeout).
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        blocker = pool_mod.acquire_static(["0"], pool_dir, {"thread": "other", "pid": 9999, "cycle": 1})
        self.addCleanup(blocker.release)
        t_pool_to = self.make_thread("t_pool_timeout")
        code2, out2 = self.run_loom(
            "run", "--home", str(t_pool_to), "--pause", "0", "--max-cycles", "1",
            "--gpu", "pool", "--gpu-pool", "0", "--gpu-wait", "0.05",
            "--", sys.executable, "-c", "pass",
        )
        self.assertEqual(code2, 2, out2)
        lr2 = loom.load_last_run(loom.Thread(str(t_pool_to)))
        self.assertIsNotNone(lr2)
        self.assertEqual(lr2["exit_code"], 2)
        self.assertIn("timed out", lr2["reason"])
        snap2 = loom.watch_snapshot([t_pool_to])
        self.assertEqual(snap2["threads"][0]["state"], "FAILED")
        self.assertIn("last run failed (exit 2):", snap2["threads"][0]["alerts"][0])

        # 3. Exit code 2 (post-lock LoomError: all agents unavailable).
        t_unavail = self.make_thread("t_unavail")
        agents_file = self.env_dir / "unavail.toml"
        agents_file.write_text('[ghost]\ncmd = ["/nonexistent/loom-ghost-bin"]\n', encoding="utf-8")
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)
        code3, out3 = self.run_loom(
            "run", "--home", str(t_unavail), "--pause", "0", "--max-cycles", "1", "--agent", "ghost",
        )
        self.assertEqual(code3, 2, out3)
        lr3 = loom.load_last_run(loom.Thread(str(t_unavail)))
        self.assertIsNotNone(lr3)
        self.assertEqual(lr3["exit_code"], 2)
        self.assertEqual(loom.watch_snapshot([t_unavail])["threads"][0]["state"], "FAILED")

    def test_no_startup_clobbering_on_prelock_errors_bg_reject_or_lock_contention(self):
        t = self.make_thread("t_noclub")
        closer = self.make_closer("closer_noclub")
        self.ok(
            "run", "--home", str(t), "--pause", "0", "--max-cycles", "1",
            "--", sys.executable, str(closer), str(LOOM_SCRIPT),
        )
        original = loom.load_last_run(loom.Thread(str(t)))
        self.assertEqual(original["exit_code"], 0)

        # 1. Invalid CLI args before lock.
        c_bad, _ = self.run_loom("run", "--home", str(t), "--max-cycles", "0", "--", "true")
        self.assertEqual(c_bad, 2)
        self.assertEqual(loom.load_last_run(loom.Thread(str(t))), original)

        # 2. --bg rejection (--agent app).
        c_bg, _ = self.run_loom("run", "--home", str(t), "--bg", "--agent", "app")
        self.assertEqual(c_bg, 2)
        self.assertEqual(loom.load_last_run(loom.Thread(str(t))), original)

        # 3. ThreadLock contention (2nd runner refused).
        live_lock = loom.ThreadLock(loom.Thread(str(t)))
        live_lock.acquire({"pid": 4242, "agent": "claude", "cycle": 2})
        try:
            c_lock, _ = self.run_loom("run", "--home", str(t), "--pause", "0", "--", "true")
            self.assertEqual(c_lock, 2)
            self.assertEqual(loom.load_last_run(loom.Thread(str(t))), original)
        finally:
            live_lock.release()

        # 4. Static GPU conflict on startup does NOT clobber prior clean last_run.json.
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        blocker = pool_mod.acquire_static(["0"], pool_dir, {"thread": "busy", "pid": 8888, "cycle": 1})
        try:
            c_gpu, _ = self.run_loom("run", "--home", str(t), "--gpu", "0", "--pause", "0", "--", "true")
            self.assertEqual(c_gpu, 2)
            self.assertEqual(loom.load_last_run(loom.Thread(str(t))), original)
        finally:
            blocker.release()

        # 5. Unsealed thread pre-check does NOT write last_run.json.
        t_uns = self.make_thread("t_unsealed", seal=False)
        c_uns, _ = self.run_loom("run", "--home", str(t_uns), "--", "true")
        self.assertEqual(c_uns, 2)
        self.assertIsNone(loom.load_last_run(loom.Thread(str(t_uns))))

    def test_clearing_rules_staleness_predicate_and_corrupt_last_run_safety(self):
        t = self.make_thread("t_clear")
        thread = loom.Thread(str(t))

        # Trigger a failure -> FAILED.
        code, _ = self.run_loom("run", "--home", str(t), "--pause", "0", "--max-cycles", "1", "--", sys.executable, "-c", "pass")
        self.assertEqual(code, 1)
        self.assertEqual(loom.watch_snapshot([t])["threads"][0]["state"], "FAILED")

        # 1. Accepted manual `loom done` clears last_run.json -> IDLE.
        self.set_state(t, next_step="Manual fix step.")
        self.ok("done", "--home", str(t), "principle", "Manually closed cycle after run failure.")
        self.assertIsNone(loom.load_last_run(thread))
        self.assertEqual(loom.watch_snapshot([t])["threads"][0]["state"], "IDLE")

        # 2. `loom seal` clears last_run.json -> IDLE.
        code, _ = self.run_loom("run", "--home", str(t), "--pause", "0", "--max-cycles", "1", "--", sys.executable, "-c", "pass")
        self.assertEqual(code, 1)
        self.assertEqual(loom.watch_snapshot([t])["threads"][0]["state"], "FAILED")
        self.ok("seal", "--home", str(t))
        self.assertIsNone(loom.load_last_run(thread))
        self.assertEqual(loom.watch_snapshot([t])["threads"][0]["state"], "IDLE")

        # 3. Starting a new `loom run` clears stale last_run.json BEFORE invoking agent.
        code, _ = self.run_loom("run", "--home", str(t), "--pause", "0", "--max-cycles", "1", "--", sys.executable, "-c", "pass")
        self.assertEqual(code, 1)
        self.assertIsNotNone(loom.load_last_run(thread))
        probe = self.env_dir / "check_cleared.py"
        seen_file = t / "scratch" / "seen_last_run.txt"
        probe.write_text(
            textwrap.dedent(f"""\
                import pathlib, subprocess, sys
                exists = pathlib.Path(".loom/last_run.json").exists()
                pathlib.Path({str(seen_file)!r}).write_text(str(exists), encoding="utf-8")
                pathlib.Path("STATE.md").write_text(
                    "# State\\n\\n## Big picture\\nRecovered.\\n\\n## Next\\nAfter recovery.\\n\\n"
                    "## Waiting on the researcher\\nNothing.\\n", encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, sys.argv[1], "done", "principle", "Recovered cleanly on new run."],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )
        self.ok("run", "--home", str(t), "--pause", "0", "--max-cycles", "1", "--", sys.executable, str(probe), str(LOOM_SCRIPT))
        self.assertEqual(seen_file.read_text(encoding="utf-8"), "False")
        self.assertEqual(loom.load_last_run(thread)["exit_code"], 0)

        # 4. Staleness predicate edge cases (including frozen LOOM_NOW & legacy schemas).
        c2 = [{"n": 1, "ts": "2026-12-13T00:00:00Z"}, {"n": 2, "ts": "2026-12-13T00:00:00Z"}]
        self.assertTrue(loom.is_last_run_failed({"exit_code": 1, "last_cycle_n": 2}, c2))
        self.assertFalse(loom.is_last_run_failed({"exit_code": 1, "last_cycle_n": 1}, c2))
        self.assertFalse(loom.is_last_run_failed({"exit_code": 1, "last_cycle_n": 2}, c2, finished=True))
        self.assertTrue(loom.is_last_run_failed({"exit_code": 2, "cycles_total": 2}, c2))
        self.assertFalse(loom.is_last_run_failed({"exit_code": 2, "cycles_total": 1}, c2))
        self.assertTrue(loom.is_last_run_failed({"exit_code": 1, "ts": "2026-12-13T00:00:00Z"}, c2))
        self.assertFalse(loom.is_last_run_failed({"exit_code": 1, "ts": "2026-12-12T23:59:59Z"}, c2))
        self.assertFalse(loom.is_last_run_failed({"exit_code": 0, "last_cycle_n": 2}, c2))

        # 5. Corrupt last_run.json degrades safely to None.
        (thread.store / "last_run.json").write_text("{broken json", encoding="utf-8")
        self.assertIsNone(loom.load_last_run(thread))
        self.assertEqual(loom.watch_snapshot([t])["threads"][0]["state"], "IDLE")
        (thread.store / "last_run.json").write_text("[1, 2, 3]\n", encoding="utf-8")
        self.assertIsNone(loom.load_last_run(thread))


class TestPerCycleTelemetry(V06CoreBase):
    def test_cmd_run_records_duration_s_and_gpu_and_omits_gpu_on_stepback_and_none(self):
        os.environ["LOOM_GPU_IGNORE_UTIL"] = "1"
        t = self.make_thread(
            "t_tel",
            config_text=self.limits + "[cycle]\nstep_back_every = 2\n",
        )
        worker = self.env_dir / "tel_worker.py"
        env_dump = t / "scratch" / "env_cycles.jsonl"
        worker.write_text(
            textwrap.dedent(f"""\
                import json, os, pathlib, subprocess, sys, time
                time.sleep(0.05)
                log = pathlib.Path(".loom/cycles.jsonl")
                n = len(log.read_text(encoding="utf-8").splitlines()) + 1 if log.exists() else 1
                with pathlib.Path({str(env_dump)!r}).open("a", encoding="utf-8") as h:
                    h.write(json.dumps({{
                        "n": n,
                        "LOOM_CYCLE_STARTED": os.environ.get("LOOM_CYCLE_STARTED"),
                        "LOOM_CYCLE_GPU": os.environ.get("LOOM_CYCLE_GPU"),
                    }}) + "\\n")
                kind = "stepback" if n == 2 else "principle"
                pathlib.Path("STATE.md").write_text(
                    f"# State\\n\\n## Big picture\\nCycle {{n}}.\\n\\n## Next\\nStep {{n + 1}}.\\n\\n"
                    f"## Waiting on the researcher\\nNothing.\\n", encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, sys.argv[1], "done", kind, f"Telemetry cycle {{n}} ({{kind}})."],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )
        # Seed stale parent env to prove cmd_run strips LOOM_CYCLE_GPU on stepback!
        os.environ["LOOM_CYCLE_GPU"] = "9"
        os.environ["LOOM_CYCLE_STARTED"] = "1.0"
        self.ok(
            "run", "--home", str(t), "--pause", "0", "--max-cycles", "2",
            "--gpu", "pool", "--gpu-pool", "0,1",
            "--", sys.executable, str(worker), str(LOOM_SCRIPT),
        )
        cycles = loom.Thread(str(t)).cycles()
        self.assertEqual(len(cycles), 2)
        # Cycle 1 (work on pooled GPU): records duration_s >= 0.04 and concrete gpu in ("0", "1").
        self.assertIn("duration_s", cycles[0])
        self.assertGreaterEqual(cycles[0]["duration_s"], 0.04)
        self.assertIn(cycles[0].get("gpu"), ("0", "1"))
        # Cycle 2 (stepback): records duration_s >= 0.04 and NO gpu key!
        self.assertIn("duration_s", cycles[1])
        self.assertGreaterEqual(cycles[1]["duration_s"], 0.04)
        self.assertNotIn("gpu", cycles[1])

        dumped = [json.loads(line) for line in env_dump.read_text(encoding="utf-8").splitlines()]
        self.assertIn(dumped[0]["LOOM_CYCLE_GPU"], ("0", "1"))
        self.assertIsNone(dumped[1]["LOOM_CYCLE_GPU"])

        # Static multi-GPU work cycle records normalized "0,1", and --gpu none records no gpu.
        t_multi = self.make_thread("t_tel_multi")
        closer = self.make_closer("closer_multi", sleep_s=0.02)
        self.ok(
            "run", "--home", str(t_multi), "--pause", "0", "--max-cycles", "1", "--gpu", "0,1",
            "--", sys.executable, str(closer), str(LOOM_SCRIPT),
        )
        c_multi = loom.Thread(str(t_multi)).cycles()[0]
        self.assertEqual(c_multi.get("gpu"), "0,1")
        self.assertGreaterEqual(c_multi.get("duration_s", -1), 0.0)

        t_none = self.make_thread("t_tel_none")
        self.ok(
            "run", "--home", str(t_none), "--pause", "0", "--max-cycles", "1", "--gpu", "none",
            "--", sys.executable, str(closer), str(LOOM_SCRIPT),
        )
        c_none = loom.Thread(str(t_none)).cycles()[0]
        self.assertNotIn("gpu", c_none)
        self.assertGreaterEqual(c_none.get("duration_s", -1), 0.0)

    def test_spawn_background_and_verify_cmd_strip_telemetry_env_and_done_validates_inputs(self):
        # 1. _spawn_background strips leaked LOOM_CYCLE_STARTED and LOOM_CYCLE_GPU.
        t_bg = self.make_thread("t_bg_tel")
        dump_path = t_bg / "scratch" / "bg_tel.json"
        probe = self.env_dir / "bg_tel_probe.py"
        probe.write_text(
            textwrap.dedent(f"""\
                import json, os, pathlib, subprocess, sys
                pathlib.Path({str(dump_path)!r}).write_text(json.dumps({{
                    "started": os.environ.get("LOOM_CYCLE_STARTED"),
                    "gpu": os.environ.get("LOOM_CYCLE_GPU"),
                }}), encoding="utf-8")
                pathlib.Path("STATE.md").write_text(
                    "# State\\n\\n## Big picture\\nChecked bg env.\\n\\n## Next\\nStep 2.\\n\\n"
                    "## Waiting on the researcher\\nNothing.\\n", encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, sys.argv[1], "done", "principle", "Recorded clean bg telemetry env."],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )
        os.environ["LOOM_CYCLE_STARTED"] = "12345.0"
        os.environ["LOOM_CYCLE_GPU"] = "7"
        self.ok(
            "run", "--home", str(t_bg), "--bg", "--pause", "0", "--max-cycles", "1",
            "--", sys.executable, str(probe), str(LOOM_SCRIPT),
        )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if len(loom.Thread(str(t_bg)).cycles()) == 1 and loom.running_info(loom.Thread(str(t_bg))) is None:
                break
            time.sleep(0.05)
        self.assertIsNone(loom.running_info(loom.Thread(str(t_bg))))
        seen_bg = json.loads(dump_path.read_text(encoding="utf-8"))
        self.assertIsNone(seen_bg["gpu"])
        self.assertGreater(float(seen_bg["started"]), 1_700_000_000.0)
        self.assertNotIn("gpu", loom.Thread(str(t_bg)).cycles()[0])

        # 2. run_verify_cmd strips LOOM_CYCLE_STARTED and LOOM_CYCLE_GPU.
        v_dump = t_bg / "scratch" / "verify_env.json"
        v_cmd = (
            f"{sys.executable} -c "
            + json.dumps(
                f"import json, os, pathlib; pathlib.Path({str(v_dump)!r}).write_text("
                "json.dumps({'started': os.environ.get('LOOM_CYCLE_STARTED'), 'gpu': os.environ.get('LOOM_CYCLE_GPU')}))"
            )
        )
        (t_bg / "loom.toml").write_text(self.limits + f"[cycle]\nverify_cmd = {json.dumps(v_cmd)}\n", encoding="utf-8")
        self.ok("seal", "--home", str(t_bg))
        ok_v, err_v = loom.run_verify_cmd(loom.Thread(str(t_bg)), loom.Thread(str(t_bg)).config())
        self.assertTrue(ok_v, err_v)
        self.assertEqual(json.loads(v_dump.read_text(encoding="utf-8")), {"started": None, "gpu": None})

        # 3. Direct cmd_done validation/sanitization of LOOM_CYCLE_STARTED & LOOM_CYCLE_GPU.
        t_val = self.make_thread("t_tel_val", config_text=self.limits + "[cycle]\nstep_back_every = 20\n")
        os.environ.pop("LOOM_CYCLE_STARTED", None)
        os.environ.pop("LOOM_CYCLE_GPU", None)
        self.set_state(t_val, next_step="Manual 1.")
        self.ok("done", "--home", str(t_val), "principle", "Manual close with no telemetry env.")
        c0 = loom.Thread(str(t_val)).cycles()[-1]
        self.assertNotIn("duration_s", c0)
        self.assertNotIn("gpu", c0)

        for idx, (bad_start, bad_gpu) in enumerate([
            ("not-a-float", "none"),
            ("nan", "pool"),
            ("inf", "pool:2"),
            ("-10", "auto"),
            (str(time.time() + 120.0), "../0"),
            (str(time.time() - 400 * 86400), "auto:0,1"),
        ]):
            os.environ["LOOM_CYCLE_STARTED"] = bad_start
            os.environ["LOOM_CYCLE_GPU"] = bad_gpu
            self.set_state(t_val, next_step=f"Bad env {idx}.")
            self.ok("done", "--home", str(t_val), "principle", f"Validated bad telemetry env case {idx}.")
            rec = loom.Thread(str(t_val)).cycles()[-1]
            self.assertNotIn("duration_s", rec, f"unexpected duration_s for {bad_start!r}")
            self.assertNotIn("gpu", rec, f"unexpected gpu for {bad_gpu!r}")

        # Small future clock jitter (within -5s) clamps cleanly to 0.0; GPU list normalizes cleanly.
        os.environ["LOOM_CYCLE_STARTED"] = f"{time.time() + 1.0:.3f}"
        os.environ["LOOM_CYCLE_GPU"] = " 0 , 1 , 0 "
        self.set_state(t_val, next_step="Normalized telemetry.")
        self.ok("done", "--home", str(t_val), "principle", "Validated normalized gpu and clamped duration.")
        rec_ok = loom.Thread(str(t_val)).cycles()[-1]
        self.assertEqual(rec_ok["duration_s"], 0.0)
        self.assertEqual(rec_ok["gpu"], "0,1")


class TestClaimsHygieneParity(V06CoreBase):
    def test_claims_atomic_write_and_append_jsonl_thread_safety_and_non_inheritable_fd(self):
        target_txt = self.env_dir / "claims_atomic.txt"
        target_jsonl = self.env_dir / "claims_log.jsonl"
        errors: list[BaseException] = []

        def worker(tid: int):
            try:
                for i in range(15):
                    claims_mod.atomic_write(target_txt, f"tid={tid} i={i}\n")
                    claims_mod.append_jsonl(target_jsonl, {"tid": tid, "i": i})
            except BaseException as exc:
                errors.append(exc)

        workers = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()

        self.assertEqual(errors, [])
        self.assertTrue(target_txt.read_text(encoding="utf-8").startswith("tid="))
        self.assertEqual(list(self.env_dir.glob(".*.tmp.*")), [])
        lines = [json.loads(line) for line in target_jsonl.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 90)

        # Verify append_jsonl opens with O_CLOEXEC and marks fd non-inheritable.
        seen_inheritable: list[bool] = []
        real_open = os.open

        def spy_open(path, flags, mode=0o777):
            fd = real_open(path, flags, mode)
            if str(path).endswith("cloexec_probe.jsonl"):
                seen_inheritable.append(os.get_inheritable(fd))
            return fd

        probe_log = self.env_dir / "cloexec_probe.jsonl"
        with mock.patch.object(claims_mod.os, "open", side_effect=spy_open):
            claims_mod.append_jsonl(probe_log, {"ok": True})
        self.assertEqual(seen_inheritable, [False])

    def test_examples_claims_replay_matches_expected_byte_for_byte(self):
        expected_dir = REPO_ROOT / "examples" / "claims" / "expected"
        before = {
            p.relative_to(expected_dir).as_posix(): p.read_bytes()
            for p in sorted(expected_dir.rglob("*"))
            if p.is_file()
        }
        self.assertTrue(before, f"no expected files found in {expected_dir}")
        res = subprocess.run(
            ["bash", str(REPO_ROOT / "examples" / "claims" / "run.sh")],
            cwd=str(REPO_ROOT),
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        after = {
            p.relative_to(expected_dir).as_posix(): p.read_bytes()
            for p in sorted(expected_dir.rglob("*"))
            if p.is_file()
        }
        self.assertEqual(before, after, "examples/claims/expected changed after replay")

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


if __name__ == "__main__":
    unittest.main()
