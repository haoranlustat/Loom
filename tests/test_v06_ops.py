"""End-to-end tests for Loom v0.6.0 Slice B: loom answer, enriched report/history/doctor, and docs sync.

Standard library only (Python 3.11+):
    python3 -W default -m unittest tests/test_v06_ops.py -v
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v06_ops_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")

STATE_TPL = (
    "# State\n\n## Big picture\n{big}\n\n## Next\n{next}\n\n"
    "## Waiting on the researcher\n{asks}\n"
)


class V06OpsBase(unittest.TestCase):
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
            "LOOM_CYCLE_AGENT", "LOOM_CYCLE_STARTED", "LOOM_CYCLE_GPU",
            "LOOM_API_BASE", "LOOM_API_KEY",
            "DEEPSEEK_API_KEY", "XAI_API_KEY", "OPENAI_API_KEY",
            "GEMINI_API_KEY", "ANTHROPIC_API_KEY",
        ):
            os.environ.pop(key, None)
        os.environ["HOME"] = str(self.env_dir / "home")
        Path(os.environ["HOME"]).mkdir(parents=True, exist_ok=True)
        os.environ["LOOM_COOLDOWN_FILE"] = str(self.env_dir / "cooldown.json")
        os.environ["LOOM_GPU_POOL_DIR"] = str(self.env_dir / "gpus")
        os.environ["LOOM_AGENTS_FILE"] = str(self.env_dir / "agents.toml")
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
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = loom.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def ok(self, *argv) -> str:
        code, stdout, stderr = self.run_loom(*argv)
        self.assertEqual(code, 0, f"stdout:\n{stdout}\nstderr:\n{stderr}")
        return stdout

    def make_thread(
        self,
        name: str | None = None,
        *,
        config_text: str | None = None,
        seal: bool = True,
    ) -> Path:
        folder = (self.root / name) if name else self.root
        self.ok("init", str(folder))
        charter = re.sub(r"<[^>]+>", f"Research objective for {folder.name}.", loom.CHARTER_TEMPLATE)
        (folder / "CHARTER.md").write_text(charter, encoding="utf-8")
        (folder / "loom.toml").write_text(
            self.limits if config_text is None else config_text,
            encoding="utf-8",
        )
        if seal:
            self.ok("seal", "--home", str(folder))
        return folder

    def set_state(
        self,
        folder: Path,
        *,
        big: str = "On track.",
        next_step: str | None = None,
        asks: str = "Nothing.",
    ) -> None:
        self.steps += 1
        nxt = f"Step {self.steps}." if next_step is None else next_step
        (folder / "STATE.md").write_text(
            STATE_TPL.format(big=big, next=nxt, asks=asks),
            encoding="utf-8",
        )


# ---------------------------------------------------------------------------
# 1. loom answer
# ---------------------------------------------------------------------------

class TestAnswer(V06OpsBase):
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


# ---------------------------------------------------------------------------
# 2. Enriched loom report & loom history
# ---------------------------------------------------------------------------

class TestEnrichedReportAndHistory(V06OpsBase):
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


# ---------------------------------------------------------------------------
# 3. Enriched loom doctor (dual-client hooks) & manifest/README invariants
# ---------------------------------------------------------------------------

class TestDoctorDualHooksAndDocs(V06OpsBase):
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


if __name__ == "__main__":
    unittest.main()
