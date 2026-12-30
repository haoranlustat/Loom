"""Tests for Loom's core research harness (`skills/loom/scripts/loom.py`).

Standard library only (Python 3.11+):
  PYTHONDONTWRITEBYTECODE=1 python3 -W default -m unittest tests/test_kernel.py -v

Covers init, seal, brief, done, check (`--verify`, `--json`), budgets, stepback,
cleanup, oscillation guards, strict thread-root containment, snapshots, log rotation,
auto-commit, strict TOML config validation, run loop, and version parity.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
import tomllib
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from _helpers import (
    AGENT,
    LOOM_SCRIPT,
    LoomOpsTestBase,
    LoomTestBase,
    REPO_ROOT,
    SMART_AGENT,
    STATE,
    STATE_TPL,
    ThreadCase,
    agents_mod,
    hooks_mod,
    loom,
    pool_mod,
)

SCRIPT = LOOM_SCRIPT


class TheGoalIsFixed(ThreadCase):
    def test_an_unfilled_charter_cannot_be_sealed(self):
        (self.root / "CHARTER.md").write_text(loom.CHARTER_TEMPLATE)
        self.no("seal", says="still needs: Goal, Question, Done when, Not doing")

    def test_every_cycle_starts_from_the_charter(self):
        brief = self.ok("brief")
        self.assertIn("**Done when.** A sentence the researcher wrote.", brief)
        self.assertIn("This cycle: one step of work", brief)

    def test_a_changed_charter_stops_the_thread(self):
        with open(self.root / "CHARTER.md", "a") as handle:
            handle.write("\nAlso try a transformer.\n")
        self.no("check", says="changed after it was sealed")
        self.assertIn("## Stop", self.ok("brief"))
        self.plan()
        self.no("done", "principle", "Tried the transformer as well.", says="Not recorded")

    def test_the_budget_is_sealed_with_the_charter(self):
        (self.root / "loom.toml").write_text("[budget]\nfiles = 500\n")
        self.no("check", says="changed after it was sealed")

    def test_every_fifth_cycle_is_a_step_back(self):
        for _ in range(4):
            self.cycle("principle")
        self.assertIn("This cycle: step back", self.ok("brief"))
        self.plan()
        self.no("done", "principle", "Kept going with the experiment.",
                says="had to be a step back")
        self.ok("done", "stepback", "Dropped the ablation; the baseline is the open question.")
        self.assertIn("This cycle: one step of work", self.ok("brief"))

    def test_three_details_in_a_row_force_a_step_back(self):
        for _ in range(3):
            self.cycle("detail", "Added an option to the plotting script.")
        self.assertIn("3 detail cycles in a row", self.ok("brief"))


class KeepOnlyWhatIsNeeded(ThreadCase):
    def fill(self, count, folder="."):
        (self.root / folder).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            (self.root / folder / f"module_{i}.py").write_text("x = 1\n")

    def test_one_file_too_many_turns_the_next_cycle_into_a_clean_up(self):
        self.fill(13)
        self.no("check", says="13 files; the budget is 12")
        self.assertIn("This cycle: clean up", self.ok("brief"))
        self.plan()
        self.no("done", "detail", "Split the loader into its own module.", says="13 files")
        (self.root / "module_0.py").unlink()
        self.ok("done", "cleanup", "Merged the loader back into the main script.")
        self.assertIn("Within budget", self.ok("check"))

    def test_folders_stay_shallow(self):
        self.fill(1, "src/core/utils")
        self.no("check", says="3 levels deep (src/core/utils/module_0.py); the budget is 2")

    def test_data_outputs_scratch_and_hidden_files_are_not_code(self):
        for folder in ("data", "results/run1/deep/deeper", "scratch", ".cache"):
            self.fill(30, folder)
        (self.root / ".gitignore").write_text("scratch/\n")
        self.assertIn("0 of 12 files", self.ok("check"))

    def test_the_state_file_stays_short(self):
        (self.root / "STATE.md").write_text(
            STATE.format(next="Step 1.", asks="Nothing.") + "- an old note\n" * 130)
        self.no("check", says="lines; the limit is 120")


class ResourcesAreWatched(ThreadCase):
    def test_a_filling_disk_is_cleaned_before_any_other_work(self):
        loom.disk = lambda path: (85, 10 * 2 ** 30)
        brief = self.ok("brief")
        self.assertIn("This cycle: clean up", brief)
        self.assertIn("The disk is 85% full", brief)
        self.plan()
        self.no("done", "principle", "Ran the next experiment anyway.", says="85% full")
        self.ok("done", "cleanup", "Deleted old checkpoints from scratch.")
        # asked once per level: work goes on until the disk is fuller than it was
        self.assertIn("This cycle: one step of work", self.ok("brief"))
        loom.disk = lambda path: (88, 8 * 2 ** 30)
        self.assertIn("This cycle: clean up", self.ok("brief"))

    def test_a_full_disk_stops_the_run_before_the_agent_starts(self):
        loom.disk = lambda path: (95, 2 ** 30)
        code, output = self.run_loom("run", "--pause", "0", "--", sys.executable, "-c",
                                     "open('started', 'w')")
        self.assertEqual(code, 1, output)
        self.assertIn("the disk is 95% full", output)
        self.assertFalse((self.root / "started").exists())

    def test_an_idle_gpu_is_called_out(self):
        loom.gpus = lambda: [{"index": "0", "busy": 0, "used": 0, "total": 24 * 2 ** 30},
                             {"index": "1", "busy": 97, "used": 20 * 2 ** 30, "total": 24 * 2 ** 30}]
        status = self.ok("status")
        self.assertIn("GPU 0  idle. Start the next experiment on it.", status)
        self.assertIn("GPU 1  97% busy", status)
        self.assertIn("GPU 0  idle", self.ok("brief"))

    def test_status_shows_where_the_space_went(self):
        (self.root / "scratch" / "dump.bin").write_bytes(b"0" * 4096)
        status = self.ok("status")
        self.assertIn("Disk   40% full", status)
        self.assertRegex(status, r"4 KB\s+scratch  \(temporary: delete freely\)")


class TheWorkNeverStops(ThreadCase):
    # the stand-in agent calls loom in a subprocess, which sees the real disk
    limits = "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"

    def run_agent(self, mode, *options):
        agent = self.root.parent / f"agent_{self.root.name}.py"
        agent.write_text(AGENT)
        self.addCleanup(agent.unlink)
        return self.run_loom("run", "--pause", "0", *options, "--",
                             sys.executable, str(agent), str(SCRIPT), mode)

    def test_a_cycle_must_leave_the_next_step_behind(self):
        self.no("done", "principle", "Ran the first experiment.", says="is the same as before")
        self.cycle("principle")
        self.no("done", "principle", "Ran the second experiment.", says="is the same as before")

    def test_waiting_needs_a_question_for_the_researcher(self):
        self.plan()
        self.no("done", "waiting", "Cannot go on without the dataset.",
                says="Waiting on the researcher")
        self.plan(asks="Which split of the dataset is the test set?")
        self.ok("done", "waiting", "Cannot go on without the dataset.")

    def test_run_starts_the_agent_again_and_again(self):
        code, output = self.run_agent("work", "--max-cycles", "6")
        self.assertEqual(code, 0, output)
        kinds = [cycle["kind"] for cycle in loom.Thread(str(self.root)).cycles()]
        self.assertEqual(kinds, ["principle"] * 4 + ["stepback", "principle"])
        self.assertIn("stopped: 6 cycles run", output)
        self.assertIn("brief", (self.root / "prompt.txt").read_text())

    def test_run_stops_when_the_thread_is_finished(self):
        code, output = self.run_agent("finish", "--max-cycles", "10")
        self.assertEqual(code, 0, output)
        self.assertEqual(len(loom.Thread(str(self.root)).cycles()), 3)
        self.assertIn('"Done when" is met', output)

    def test_run_gives_up_on_an_agent_that_never_closes_a_cycle(self):
        code, output = self.run_agent("silent", "--max-cycles", "10")
        self.assertEqual(code, 1, output)
        self.assertIn("three times without closing a cycle", output)

    def test_run_needs_a_sealed_charter(self):
        with open(self.root / "CHARTER.md", "a") as handle:
            handle.write("\nA new goal.\n")
        code, output = self.run_loom("run", "--", "true")
        self.assertEqual(code, 2, output)
        self.assertIn("changed after it was sealed", output)

    def test_threads_shows_every_thread_and_what_it_asks(self):
        self.plan(asks="Which split of the dataset is the test set?")
        self.ok("done", "principle", "Trained the baseline on the first split.")
        self.ok("init", "sibling")
        listing = self.ok("threads", str(self.root))
        self.assertIn(f"{self.root.name}: cycle 1", listing)
        self.assertIn("last  Trained the baseline on the first split.", listing)
        self.assertIn("asks  Which split of the dataset is the test set?", listing)
        self.assertIn("sibling: not started", listing)
        self.assertIn("CHARTER.md is not sealed", listing)


class LongHorizonGuardrails(ThreadCase):
    limits = "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"

    def make_agent(self):
        agent = self.root.parent / f"smart_{self.root.name}.py"
        agent.write_text(SMART_AGENT)
        self.addCleanup(agent.unlink, missing_ok=True)
        return agent

    def test_cleanup_stepback_and_finished_refused_while_over_code_budget(self):
        for i in range(13):
            (self.root / f"m_{i}.py").write_text("x = 1\n")
        self.plan()
        self.no("done", "cleanup", "Claimed cleanup without removing files.", says="13 files")
        self.no("done", "stepback", "Tried to step back while over budget.", says="13 files")
        self.no("done", "finished", "Tried to finish while over budget.", says="13 files")
        (self.root / "m_0.py").unlink()
        self.ok("done", "cleanup", "Removed the extra module to get under budget.")

    def test_invalid_config_rejected_on_seal(self):
        bad_configs = [
            "[budget]\nfiles = 0\n",
            "[cycle]\nstep_back_every = 1\n",
            "[resources]\ndisk_clean_at = 90\ndisk_stop_at = 80\n",
            '[resources]\nscratch = "../outside"\n',
        ]
        for cfg in bad_configs:
            (self.root / "loom.toml").write_text(cfg)
            code, output = self.run_loom("seal")
            self.assertEqual(code, 2, f"expected failure for {cfg!r}, got: {output}")

    def test_auto_nudge_is_injected_after_unclosed_attempt(self):
        agent = self.make_agent()
        code, output = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "2", "--",
            sys.executable, str(agent), str(SCRIPT), "nudge_once",
        )
        self.assertEqual(code, 0, output)
        self.assertNotIn("The previous attempt ended without closing",
                         (self.root / "scratch/prompt_0.txt").read_text())
        self.assertIn("The previous attempt ended without closing",
                      (self.root / "scratch/prompt_1.txt").read_text())
        self.assertEqual(len(loom.Thread(str(self.root)).cycles()), 1)

    def test_cycle_timeout_kills_hung_agent_quickly(self):
        agent = self.make_agent()
        t0 = time.monotonic()
        code, output = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "3", "--timeout", "0.3", "--",
            sys.executable, str(agent), str(SCRIPT), "sleep",
        )
        elapsed = time.monotonic() - t0
        self.assertEqual(code, 1, output)
        self.assertIn("three times without closing a cycle", output)
        self.assertLess(elapsed, 4.0)

    def test_auto_clean_scratch_frees_space_and_continues(self):
        (self.root / "loom.toml").write_text(
            "[resources]\ndisk_clean_at = 80\ndisk_stop_at = 90\nauto_clean_scratch = true\n"
        )
        self.ok("seal")
        keep = self.root / "model.py"
        keep.write_text("x = 1\n")
        junk = self.root / "scratch" / "big.tmp"
        junk.write_bytes(b"x" * 2048)
        loom.disk = lambda path: (95, 2 ** 30) if junk.exists() else (55, 100 * 2 ** 30)
        # Note: child subprocess sees real disk unless disk_stop_at is high; test with a
        # tiny inline agent that closes cycle using direct check-free write? No, we want real
        # loom.py cmd_run auto_clean_scratch path, so verify scratch is emptied & agent runs!
        marker = self.root / "scratch" / "ran.txt"
        code, output = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "1", "--",
            sys.executable, "-c",
            f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ok')",
        )
        self.assertIn("auto-cleaned scratch/", output)
        self.assertFalse(junk.exists())
        self.assertTrue(keep.exists())
        self.assertTrue(marker.exists())
        self.assertEqual(code, 1, output)  # marker script didn't close the cycle

    def test_leading_double_dash_only_stripped_once(self):
        seen_file = self.root / "scratch" / "argv.json"
        code, output = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "1", "--",
            sys.executable, "-c",
            f"import json, pathlib, sys; pathlib.Path({str(seen_file)!r}).write_text(json.dumps(sys.argv[1:]))",
            "--", "keep-me",
        )
        self.assertEqual(code, 1, output)
        argv = json.loads(seen_file.read_text())
        self.assertEqual(argv[0], "--")
        self.assertEqual(argv[1], "keep-me")

    def test_disk_cleanup_cannot_be_bypassed_by_stepback_or_finished(self):
        (self.root / "loom.toml").write_text("[resources]\ndisk_clean_at = 80\ndisk_stop_at = 90\n")
        self.ok("seal")
        loom.disk = lambda path: (85, 10 * 2 ** 30)
        self.plan()
        self.no("done", "stepback", "Tried to step back instead of cleaning disk.", says="85% full")
        self.no("done", "finished", "Tried to finish without cleaning disk first.", says="85% full")
        self.ok("done", "cleanup", "Removed temporary artifacts from scratch.")
        self.plan()
        self.ok("done", "stepback", "Reviewed charter after freeing space.")

    def test_malformed_config_types_and_run_cli_bounds(self):
        bad_configs = [
            '[budget]\nfiles = "twelve"\n',
            "[budget]\nfiles = true\n",
            'ignore = "data"\n',
            '[resources]\nauto_clean_scratch = "yes"\n',
            "[resources]\ngpu = true\n",
            "[agents]\nwork = 123\n",
        ]
        for cfg in bad_configs:
            (self.root / "loom.toml").write_text(cfg)
            code, output = self.run_loom("seal")
            self.assertEqual(code, 2, f"expected clean error for {cfg!r}, got: {output}")

        # Restore valid config and verify CLI numeric bounds
        (self.root / "loom.toml").write_text(self.limits)
        self.ok("seal")
        for bad_args in (
            ("run", "--max-cycles", "0", "--", "true"),
            ("run", "--pause", "-1", "--", "true"),
            ("run", "--hours", "0", "--", "true"),
            ("run", "--timeout", "-5", "--", "true"),
        ):
            code, output = self.run_loom(*bad_args)
            self.assertEqual(code, 2, f"expected exit 2 for {bad_args}, got {code}: {output}")

    def test_unclosed_final_attempt_exits_nonzero_and_reports_honest_count(self):
        # Close cycle 1 on first attempt, then fail to close on attempt 2.
        flaky = self.root.parent / f"flaky_{self.root.name}.py"
        flaky.write_text(
            "import pathlib, subprocess, sys\n"
            "log = pathlib.Path('.loom/cycles.jsonl')\n"
            "if log.exists() and log.read_text().strip():\n"
            "    sys.exit(0)\n"
            "pathlib.Path('STATE.md').write_text('# State\\n\\n## Big picture\\nOk.\\n\\n"
            "## Next\\nStep 2.\\n\\n## Waiting on the researcher\\nNothing.\\n')\n"
            "subprocess.run([sys.executable, sys.argv[1], 'done', 'principle', 'Closed cycle one.'], check=True, capture_output=True)\n"
        )
        self.addCleanup(flaky.unlink, missing_ok=True)
        code, output = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "2", "--",
            sys.executable, str(flaky), str(SCRIPT),
        )
        self.assertEqual(code, 1, output)
        self.assertIn("1 cycle(s) closed across 2 attempts (last attempt unclosed)", output)
        self.assertNotIn("2 cycles run", output)

    def test_home_flag_works_after_subcommand_and_preserves_raw_cmd_home(self):
        other = self.root / "subthread"
        self.ok("init", str(other))
        charter = re.sub(r"<[^>]+>", "Subthread goal sentence.", loom.CHARTER_TEMPLATE)
        (other / "CHARTER.md").write_text(charter)
        (other / "loom.toml").write_text(self.limits)
        self.ok("seal", "--home", str(other))
        self.assertIn("Within budget", self.ok("check", "--home", str(other)))
        seen = other / "scratch" / "argv.json"
        code, output = self.run_loom(
            "run", "--home", str(other), "--pause", "0", "--max-cycles", "1", "--",
            sys.executable, "-c",
            f"import json, pathlib, sys; pathlib.Path({str(seen)!r}).write_text(json.dumps(sys.argv[1:]))",
            "--home", "child-flag",
        )
        self.assertEqual(code, 1, output)
        self.assertEqual(json.loads(seen.read_text())[:2], ["--home", "child-flag"])

    def test_work_brief_lists_finished_and_waiting_kinds(self):
        brief = self.ok("brief")
        self.assertIn("This cycle: one step of work", brief)
        self.assertIn('done principle "', brief)
        self.assertIn('done detail "', brief)
        self.assertIn('done finished "<what shows it>"', brief)
        self.assertIn('done waiting "<what you need>"', brief)
        self.assertIn("Do not stop to ask.", brief)
        self.assertIn("Only if nothing at all can move", brief)
        prompt = loom.build_run_prompt(loom.Thread(str(self.root)))
        self.assertIn('done finished "<what shows it>"', prompt)
        self.assertIn('done waiting "<what you need>"', prompt)

    def test_done_finished_allows_blank_next_while_keeping_other_guards_strict(self):
        # Active thread with "## Next\nNone.\n": strict for check, brief, and non-finished done kinds.
        (self.root / "STATE.md").write_text(STATE.format(next="None.", asks="Need input?"))
        self.no("check", says='has nothing under "## Next"')
        self.assertIn("This cycle: clean up", self.ok("brief"))
        for kind in ("principle", "detail", "stepback", "cleanup", "waiting"):
            self.no("done", kind, f"Attempted {kind} with blank next.",
                    says='has nothing under "## Next"')

        # Even for `finished`, missing STATE.md, broken seal, code budget, state lines, and disk are enforced.
        (self.root / "STATE.md").write_text("   \n")
        self.no("done", "finished", "Claimed finished with empty state.", says="STATE.md is missing")

        (self.root / "STATE.md").write_text(STATE.format(next="None.", asks="Nothing."))
        orig_charter = (self.root / "CHARTER.md").read_text()
        (self.root / "CHARTER.md").write_text(orig_charter + "\nDrifted.\n")
        self.no("done", "finished", "Claimed finished after charter edit.", says="changed after it was sealed")
        (self.root / "CHARTER.md").write_text(orig_charter)

        for i in range(13):
            (self.root / f"extra_{i}.py").write_text("x = 1\n")
        self.no("done", "finished", "Claimed finished while over file budget.", says="13 files")
        for i in range(13):
            (self.root / f"extra_{i}.py").unlink()

        (self.root / "STATE.md").write_text(
            STATE.format(next="None.", asks="Nothing.") + "- long line\n" * 130
        )
        self.no("done", "finished", "Claimed finished with long state file.", says="lines; the limit is 120")

        (self.root / "STATE.md").write_text(STATE.format(next="None.", asks="Nothing."))
        (self.root / "loom.toml").write_text("[resources]\ndisk_clean_at = 80\ndisk_stop_at = 90\n")
        self.ok("seal")
        loom.disk = lambda path: (85, 10 * 2 ** 30)
        self.no("done", "finished", "Claimed finished while disk needs cleanup.", says="85% full")
        loom.disk = lambda path: (40, 500 * 2 ** 30)
        (self.root / "loom.toml").write_text(self.limits)
        self.ok("seal")

        # When seal, STATE.md, budget, and disk are clean, `done finished` accepts "## Next: None."
        self.ok("done", "finished", "All Done when criteria are satisfied and verified.")
        self.assertIn("Within budget.", self.ok("check"))
        listing = self.ok("threads", str(self.root))
        self.assertIn("finished", listing)
        self.assertNotIn('has nothing under "## Next"', listing)

        # Reopening a finished thread with a non-finished kind still requires a non-blank "## Next".
        self.no("done", "principle", "Tried to continue without setting next.",
                says='has nothing under "## Next"')

        # Finished thread still fails check if STATE.md is deleted or CHARTER.md changes.
        (self.root / "STATE.md").unlink()
        self.no("check", says="STATE.md is missing")

    def test_done_finished_with_nothing_omitted_next_and_single_cycle_run(self):
        # Test "Nothing." and omitted "## Next" section, plus end-to-end single-cycle finish in `loom run`.
        for name, state_body in (
            ("nothing_case", STATE.format(next="Nothing.", asks="Nothing.")),
            ("omitted_next", "# State\n\n## Big picture\nCompleted every requirement.\n\n"
                             "## Waiting on the researcher\nNothing.\n"),
        ):
            folder = self.root / name
            self.ok("init", str(folder))
            charter = re.sub(r"<[^>]+>", f"Goal for {name}.", loom.CHARTER_TEMPLATE)
            (folder / "CHARTER.md").write_text(charter)
            (folder / "loom.toml").write_text(self.limits)
            self.ok("seal", "--home", str(folder))
            (folder / "STATE.md").write_text(state_body)
            self.ok("done", "--home", str(folder), "finished", "Verified every Done when criterion cleanly.")
            self.assertIn("Within budget.", self.ok("check", "--home", str(folder)))
            listing = self.ok("threads", str(folder))
            self.assertNotIn('has nothing under "## Next"', listing)
            if name == "omitted_next":
                self.assertNotIn("  next  ", listing)

        # End-to-end `loom run`: agent finishes on cycle 1 with "## Next: None." and stops immediately.
        finisher = self.root.parent / f"finisher_{self.root.name}.py"
        finisher.write_text(
            "import pathlib, subprocess, sys\n"
            "pathlib.Path('STATE.md').write_text('# State\\n\\n## Big picture\\nMean is 2.0.\\n\\n"
            "## Next\\nNone.\\n\\n## Waiting on the researcher\\nNothing.\\n')\n"
            "subprocess.run([sys.executable, sys.argv[1], 'done', 'finished', "
            "'Verified mean=2.0 and met Done when.'], check=True, capture_output=True)\n"
        )
        self.addCleanup(finisher.unlink, missing_ok=True)
        code, output = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "3", "--",
            sys.executable, str(finisher), str(SCRIPT),
        )
        self.assertEqual(code, 0, output)
        cycles = loom.Thread(str(self.root)).cycles()
        self.assertEqual([c["kind"] for c in cycles], ["finished"])
        self.assertIn('"Done when" is met', output)
        self.assertIn("Within budget.", self.ok("check"))

    def test_finished_thread_reopen_stepback_check_and_idempotent_run(self):
        # 4 principle cycles make a step back due; finishing on cycle 5 must not leave a stale
        # step-back notice in `loom check`.
        for _ in range(4):
            self.cycle("principle")
        (self.root / "STATE.md").write_text(STATE.format(next="None.", asks="Nothing."))
        self.ok("done", "finished", "All Done when criteria met on cycle 5.")
        post_check = self.ok("check")
        self.assertIn("Within budget.", post_check)
        self.assertNotIn("step back", post_check)

        # Re-running `loom run` on an already-finished thread stops cleanly without launching the agent.
        marker = self.root / "scratch" / "should_not_run.txt"
        cmd = (sys.executable, "-c", f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran')")
        code, out = self.run_loom("run", "--pause", "0", "--max-cycles", "2", "--", *cmd)
        self.assertEqual(code, 0, out)
        self.assertIn("already finished", out)
        self.assertFalse(marker.exists())

        # Changing blank "## Next" from "None." to "Nothing." still counts as finished for `loom run`.
        (self.root / "STATE.md").write_text(STATE.format(next="Nothing.", asks="Nothing."))
        code2, out2 = self.run_loom("run", "--pause", "0", "--max-cycles", "1", "--", *cmd)
        self.assertEqual(code2, 0, out2)
        self.assertIn("already finished", out2)
        self.assertFalse(marker.exists())

        # Editing loom.toml alone and re-sealing preserves finished status.
        (self.root / "loom.toml").write_text(self.limits + "thread_gb = 10\n")
        self.ok("seal")
        self.assertIn("Within budget.", self.ok("check"))

        # Editing CHARTER.md and re-sealing reopens the thread, requiring a real "## Next".
        orig_charter = (self.root / "CHARTER.md").read_text()
        (self.root / "CHARTER.md").write_text(orig_charter + "\nAlso verify criterion B.\n")
        self.ok("seal")
        self.no("check", says='has nothing under "## Next"')
        self.assertIn("This cycle: clean up", self.ok("brief"))
        self.assertIn('!     STATE.md has nothing under "## Next"', self.ok("threads", str(self.root)))

        # Restoring charter & finishing with omitted Next, then deleting STATE.md must not emit
        # a spurious "same as before" refusal alongside "STATE.md is missing".
        (self.root / "CHARTER.md").write_text(orig_charter)
        self.ok("seal")
        (self.root / "STATE.md").write_text("# State\n\n## Big picture\nDone.\n")
        self.ok("done", "finished", "Confirmed finished without Next section.")
        # Setting a new concrete "## Next" reopens `loom run` even without editing CHARTER.md.
        (self.root / "STATE.md").write_text(STATE.format(next="Run extra verification.", asks="Nothing."))
        self.run_loom("run", "--pause", "0", "--max-cycles", "1", "--", *cmd)
        self.assertTrue(marker.exists())

        # Re-finish with omitted Next, then delete STATE.md.
        (self.root / "STATE.md").write_text("# State\n\n## Big picture\nDone again.\n")
        self.ok("done", "finished", "Finished cleanly again without Next section.")
        (self.root / "STATE.md").unlink()
        refusal = self.no("done", "principle", "Tried without state file.", says="STATE.md is missing")
        self.assertNotIn("same as before", refusal)


class MultiThreadIsolation(ThreadCase):
    limits = "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"

    def make_agent(self):
        agent = self.root.parent / f"iso_{self.root.name}.py"
        agent.write_text(SMART_AGENT)
        self.addCleanup(agent.unlink, missing_ok=True)
        return agent

    def make_sibling(self, name: str) -> Path:
        folder = self.root / name
        self.ok("init", str(folder))
        charter = re.sub(r"<[^>]+>", f"Charter for {name}.", loom.CHARTER_TEMPLATE)
        (folder / "CHARTER.md").write_text(charter)
        (folder / "loom.toml").write_text(self.limits)
        self.ok("--home", str(folder), "seal")
        return folder

    def test_concurrent_run_in_same_thread_is_blocked_by_lock(self):
        thread = loom.Thread(str(self.root))
        lock = loom.ThreadLock(thread)
        lock.acquire({"pid": 999999, "agent": "codex", "cycle": 2, "gpu": "0"})
        self.addCleanup(lock.release)
        code, output = self.run_loom("run", "--", "true")
        self.assertEqual(code, 2, output)
        self.assertIn("already running", output)
        self.assertIn("codex", output)

    def test_lock_releases_automatically_after_sigkill(self):
        with subprocess.Popen(
            [sys.executable, "-c",
             "import fcntl, json, os, time; "
             "f = open('.loom/run.lock', 'a+'); "
             "fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); "
             "f.seek(0); f.truncate(0); f.write(json.dumps({'pid': os.getpid(), 'agent': 'codex'})); "
             "f.flush(); print('LOCKED', flush=True); time.sleep(30)"],
            cwd=self.root, stdout=subprocess.PIPE, text=True,
        ) as holder:
            self.assertEqual(holder.stdout.readline().strip(), "LOCKED")
            info = loom.running_info(loom.Thread(str(self.root)))
            self.assertIsNotNone(info)
            self.assertEqual(info["agent"], "codex")
            os.kill(holder.pid, signal.SIGKILL)
            holder.wait(timeout=5)
        self.assertIsNone(loom.running_info(loom.Thread(str(self.root))))

    def test_gpu_pinning_sets_cuda_visible_devices_and_filters_brief(self):
        loom.gpus = lambda: [
            {"index": "0", "busy": 0, "used": 0, "total": 24 * 2 ** 30},
            {"index": "1", "busy": 0, "used": 0, "total": 24 * 2 ** 30},
        ]
        (self.root / "loom.toml").write_text(
            '[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\ngpu = "1"\n'
        )
        self.ok("seal")
        brief = self.ok("brief")
        self.assertIn("Assigned GPU: 1", brief)
        self.assertIn("GPU 1  idle", brief)
        self.assertNotIn("GPU 0", brief)

        agent = self.make_agent()
        code, output = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "1", "--gpu", "1", "--",
            sys.executable, str(agent), str(SCRIPT), "work",
        )
        self.assertEqual(code, 0, output)
        logged = (self.root / "scratch/attempts.log").read_text().strip()
        self.assertTrue(logged.endswith("|1"), logged)

        # CPU-only pinning hides all GPUs
        (self.root / "loom.toml").write_text(
            '[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\ngpu = "none"\n'
        )
        self.ok("seal")
        brief_none = self.ok("brief")
        self.assertIn("Assigned GPU: none", brief_none)
        self.assertNotIn("GPU 0", brief_none)
        self.assertNotIn("GPU 1", brief_none)

    def test_threads_reports_live_runners_and_gpu_conflicts(self):
        t1 = self.make_sibling("thread_a")
        t2 = self.make_sibling("thread_b")
        l1 = loom.ThreadLock(loom.Thread(str(t1)))
        l2 = loom.ThreadLock(loom.Thread(str(t2)))
        l1.acquire({"pid": 1111, "agent": "claude", "cycle": 1, "gpu": "0"})
        l2.acquire({"pid": 2222, "agent": "codex", "cycle": 3, "gpu": "0"})
        self.addCleanup(l1.release)
        self.addCleanup(l2.release)
        listing = self.ok("threads", str(self.root))
        self.assertIn("thread_a: RUNNING (claude, pid 1111, gpu 0, cycle 1)", listing)
        self.assertIn("thread_b: RUNNING (codex, pid 2222, gpu 0, cycle 3)", listing)
        self.assertIn("! GPU conflict: GPU 0 is assigned to thread_a, thread_b.", listing)

    def test_two_threads_run_in_parallel_via_bg_and_stop(self):
        agent = self.make_agent()
        t1 = self.make_sibling("alpha")
        t2 = self.make_sibling("beta")

        # Launch both in parallel in the background on different GPUs
        out1 = self.ok(
            "--home", str(t1), "run", "--bg", "--pause", "0", "--max-cycles", "2", "--gpu", "0",
            "--", sys.executable, str(agent), str(SCRIPT), "slow_step",
        )
        out2 = self.ok(
            "--home", str(t2), "run", "--bg", "--pause", "0", "--max-cycles", "2", "--gpu", "1",
            "--", sys.executable, str(agent), str(SCRIPT), "slow_step",
        )
        self.assertTrue("Started alpha in background" in out1 or "stopped: 2 cycles run" in out1, out1)
        self.assertTrue("Started beta in background" in out2 or "stopped: 2 cycles run" in out2, out2)

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            c1 = len(loom.Thread(str(t1)).cycles())
            c2 = len(loom.Thread(str(t2)).cycles())
            if c1 == 2 and c2 == 2 and loom.running_info(loom.Thread(str(t1))) is None \
                    and loom.running_info(loom.Thread(str(t2))) is None:
                break
            time.sleep(0.1)
        self.assertEqual(len(loom.Thread(str(t1)).cycles()), 2)
        self.assertEqual(len(loom.Thread(str(t2)).cycles()), 2)
        self.assertTrue((t1 / "scratch/attempts.log").read_text().splitlines()[0].endswith("|0"))
        self.assertTrue((t2 / "scratch/attempts.log").read_text().splitlines()[0].endswith("|1"))

        # Launch a longer run and stop it cleanly with `loom stop`
        t3 = self.make_sibling("gamma")
        self.ok(
            "--home", str(t3), "run", "--bg", "--pause", "0.1", "--max-cycles", "20",
            "--", sys.executable, str(agent), str(SCRIPT), "slow_step",
        )
        stop_out = self.ok("stop", str(t3))
        self.assertIn("gamma: wrote .loom/STOP", stop_out)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and loom.running_info(loom.Thread(str(t3))) is not None:
            time.sleep(0.1)
        self.assertIsNone(loom.running_info(loom.Thread(str(t3))))
        self.assertLess(len(loom.Thread(str(t3)).cycles()), 20)

    def test_stop_force_terminates_child_process_group_and_releases_lock(self):
        t = self.make_sibling("forced")
        sleeper = self.root.parent / f"sleep_{self.root.name}.py"
        sleeper.write_text(
            "import os, pathlib, subprocess, sys, time\n"
            "grand = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            "pathlib.Path('scratch/pids.txt').write_text(f'{os.getpid()} {grand.pid}\\n')\n"
            "time.sleep(30)\n"
            "pathlib.Path('scratch/orphaned.txt').write_text('should never exist')\n"
        )
        self.addCleanup(sleeper.unlink, missing_ok=True)
        self.ok(
            "run", "--home", str(t), "--bg", "--pause", "0", "--max-cycles", "1", "--",
            sys.executable, str(sleeper),
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not (t / "scratch/pids.txt").exists():
            time.sleep(0.05)
        self.assertTrue((t / "scratch/pids.txt").exists())
        child_pid, grand_pid = (int(x) for x in (t / "scratch/pids.txt").read_text().split())

        stop_out = self.ok("stop", "--force", str(t))
        self.assertIn("sent SIGTERM", stop_out)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and loom.running_info(loom.Thread(str(t))) is not None:
            time.sleep(0.05)
        self.assertIsNone(loom.running_info(loom.Thread(str(t))))
        for pid in (child_pid, grand_pid):
            alive = True
            wait_until = time.monotonic() + 2.0
            while time.monotonic() < wait_until:
                try:
                    os.kill(pid, 0)
                    time.sleep(0.05)
                except OSError:
                    alive = False
                    break
            if alive:
                os.kill(pid, signal.SIGKILL)
            self.assertFalse(alive, f"process {pid} survived loom stop --force")
        self.assertFalse((t / "scratch/orphaned.txt").exists())

    def test_rejected_concurrent_run_does_not_delete_stop_marker(self):
        thread = loom.Thread(str(self.root))
        lock = loom.ThreadLock(thread)
        lock.acquire({"pid": 999999, "agent": "claude", "cycle": 1, "gpu": ""})
        self.addCleanup(lock.release)
        stop_file = self.root / ".loom" / "STOP"
        stop_file.write_text("stop requested\n")
        code, output = self.run_loom("run", "--", "true")
        self.assertEqual(code, 2, output)
        self.assertTrue(stop_file.exists(), "rejected concurrent run deleted .loom/STOP")

    def test_threads_isolates_corrupt_thread_and_normalizes_gpu_spaces(self):
        good = self.make_sibling("healthy")
        bad = self.make_sibling("corrupt")
        (bad / "loom.toml").write_text("broken = [[\n")
        code, listing = self.run_loom("threads", str(self.root))
        self.assertEqual(code, 1, listing)
        self.assertIn("corrupt: ERROR", listing)
        self.assertIn("healthy: not started", listing)

        agent = self.make_agent()
        self.ok(
            "run", "--home", str(good), "--pause", "0", "--max-cycles", "1", "--gpu", "0, 1",
            "--", sys.executable, str(agent), str(SCRIPT), "work",
        )
        logged = (good / "scratch/attempts.log").read_text().strip()
        self.assertTrue(logged.endswith("|0,1"), logged)

    def test_running_info_uses_shared_lock_without_reader_collision(self):
        import fcntl
        lock_path = self.root / ".loom" / "run.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path.write_text('{"pid": 12345, "agent": "stale"}\n')
        with lock_path.open("r", encoding="utf-8") as reader:
            fcntl.flock(reader.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            try:
                self.assertIsNone(loom.running_info(loom.Thread(str(self.root))))
            finally:
                fcntl.flock(reader.fileno(), fcntl.LOCK_UN)

    def test_thread_gb_validation_and_zero_overhead_when_disabled(self):
        self.assertIn("# thread_gb =", loom.CONFIG_TEMPLATE)
        self.assertEqual(loom.Thread(str(self.root)).config()["resources"]["thread_gb"], 0)

        for bad in ("-1", "-0.5", "true", "false", '"10"', "nan", "inf", "-inf", "1" + "0" * 400):
            (self.root / "loom.toml").write_text(f"[resources]\nthread_gb = {bad}\n")
            code, output = self.run_loom("seal")
            self.assertEqual(code, 2, f"expected rejection for thread_gb={bad}, got {code}: {output}")
            self.assertIn("resources.thread_gb", output)

        for good in ("0", "0.0", "0.5", "25"):
            (self.root / "loom.toml").write_text(
                f"[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\nthread_gb = {good}\n"
            )
            self.ok("seal")

        # When thread_gb = 0 (unlimited), inspect() must not walk the folder via folder_size().
        (self.root / "loom.toml").write_text(self.limits + "thread_gb = 0\n")
        self.ok("seal")
        with mock.patch.object(loom, "folder_size", side_effect=AssertionError("should not be called")):
            self.assertIn("Within budget.", self.ok("check"))

    def test_thread_gb_isolates_runaway_thread_without_affecting_siblings(self):
        runaway = self.make_sibling("runaway")
        healthy = self.make_sibling("healthy")
        quota_cfg = "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\nthread_gb = 10\n"
        for folder in (runaway, healthy):
            (folder / "loom.toml").write_text(quota_cfg)
            self.ok("seal", "--home", str(folder))

        sizes = {runaway.resolve(): 10 * 2 ** 30, healthy.resolve(): 1 * 2 ** 30}

        def fake_size(path: Path) -> int:
            return sizes.get(path.resolve(), 0)

        with mock.patch.object(loom, "folder_size", side_effect=fake_size):
            # Exact boundary (10.0 GB == 10 GB) is still within budget.
            self.assertIn("Within budget.", self.ok("check", "--home", str(runaway)))

            # Exceeding the limit hits ONLY runaway, leaving healthy completely unaffected.
            sizes[runaway.resolve()] = 12 * 2 ** 30
            self.no("check", "--home", str(runaway), says="This thread uses 12.0 GB; the limit is 10 GB")
            self.assertIn("This cycle: clean up", self.ok("brief", "--home", str(runaway)))
            self.assertIn("Thread 12.0 GB of 10 GB: over limit", self.ok("status", "--home", str(runaway)))

            healthy_check = self.ok("check", "--home", str(healthy))
            self.assertIn("Within budget.", healthy_check)
            self.assertIn("thread 1.0 GB of 10 GB", healthy_check)
            self.assertIn("This cycle: one step of work", self.ok("brief", "--home", str(healthy)))
            self.assertIn("Thread 1.0 GB of 10 GB: fine", self.ok("status", "--home", str(healthy)))
            (healthy / "STATE.md").write_text(STATE.format(next="Step 2 on healthy.", asks="Nothing."))
            self.ok("done", "--home", str(healthy), "principle", "Healthy thread progresses normally.")

            listing = self.ok("threads", str(runaway), str(healthy))
            runaway_block, healthy_block = listing.split("healthy:", 1)
            self.assertIn("This thread uses 12.0 GB; the limit is 10 GB", runaway_block)
            self.assertNotIn("the limit is 10 GB", healthy_block)

            # On runaway, principle/detail/stepback/finished AND no-op cleanup are all refused.
            (runaway / "STATE.md").write_text(
                STATE.format(next="Step 2 on runaway.", asks="Dataset is 12 GB; can we raise thread_gb?")
            )
            for kind in ("principle", "detail", "stepback", "finished", "cleanup"):
                self.no("done", "--home", str(runaway), kind, f"Attempted {kind} while over quota.",
                        says="the limit is 10 GB")

            # A thread that truly cannot shrink below thread_gb can still pause via `waiting`.
            self.ok("done", "--home", str(runaway), "waiting", "Need higher thread_gb quota for dataset.")

            # Once space is actually freed under 10 GB, `done cleanup` succeeds and work resumes.
            sizes[runaway.resolve()] = 8 * 2 ** 30
            self.ok("done", "--home", str(runaway), "cleanup", "Deleted old checkpoints to get under 10 GB.")
            self.assertIn("Within budget.", self.ok("check", "--home", str(runaway)))
            self.assertIn("This cycle: one step of work", self.ok("brief", "--home", str(runaway)))

    def test_thread_gb_real_files_stops_noncompliant_run_and_supports_auto_clean_scratch(self):
        # Fractional thread_gb (~10 KB) lets real subprocesses test quota enforcement with tiny files.
        tiny_gb = 10240 / (2 ** 30)
        (self.root / "loom.toml").write_text(
            f"[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\nthread_gb = {tiny_gb:.12f}\n"
        )
        self.ok("seal")
        keep = self.root / "model.py"
        keep.write_text("x = 1\n")
        junk = self.root / "scratch" / "big.tmp"
        junk.write_bytes(b"0" * 24576)

        # Without auto_clean_scratch, a non-compliant agent cannot close cleanup/principle -> run stops.
        stubborn = self.root.parent / f"stubborn_{self.root.name}.py"
        stubborn.write_text(
            "import pathlib, subprocess, sys\n"
            "pathlib.Path('STATE.md').write_text('# State\\n\\n## Big picture\\nOk.\\n\\n"
            "## Next\\nStep 2.\\n\\n## Waiting on the researcher\\nNothing.\\n')\n"
            "r1 = subprocess.run([sys.executable, sys.argv[1], 'done', 'principle', 'Ignored quota limit.'], "
            "capture_output=True)\n"
            "r2 = subprocess.run([sys.executable, sys.argv[1], 'done', 'cleanup', 'Fake cleanup attempt.'], "
            "capture_output=True)\n"
            "assert r1.returncode == 1 and r2.returncode == 1\n"
        )
        self.addCleanup(stubborn.unlink, missing_ok=True)
        code, output = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "3", "--",
            sys.executable, str(stubborn), str(SCRIPT),
        )
        self.assertEqual(code, 1, output)
        self.assertIn("three times without closing a cycle", output)
        self.assertTrue(junk.exists())

        # A compliant agent sees the cleanup brief, removes scratch/big.tmp, and closes cleanup.
        cleaner = self.root.parent / f"cleaner_{self.root.name}.py"
        cleaner.write_text(
            "import pathlib, subprocess, sys\n"
            "brief = subprocess.run([sys.executable, sys.argv[1], 'brief'], capture_output=True, text=True).stdout\n"
            "assert 'This cycle: clean up' in brief and 'the limit is' in brief, brief\n"
            "pathlib.Path('scratch/big.tmp').unlink()\n"
            "subprocess.run([sys.executable, sys.argv[1], 'done', 'cleanup', 'Deleted big temp file in scratch.'], "
            "check=True, capture_output=True)\n"
        )
        self.addCleanup(cleaner.unlink, missing_ok=True)
        code_clean, out_clean = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "1", "--",
            sys.executable, str(cleaner), str(SCRIPT),
        )
        self.assertEqual(code_clean, 0, out_clean)
        self.assertFalse(junk.exists())
        self.assertEqual(loom.Thread(str(self.root)).cycles()[-1]["kind"], "cleanup")

        # With auto_clean_scratch = true, loom run empties scratch/, drops under thread_gb, and works.
        junk.write_bytes(b"0" * 24576)
        (self.root / "loom.toml").write_text(
            f"[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"
            f"thread_gb = {tiny_gb:.12f}\nauto_clean_scratch = true\n"
        )
        self.ok("seal")
        agent = self.make_agent()
        code2, output2 = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "1", "--",
            sys.executable, str(agent), str(SCRIPT), "work",
        )
        self.assertEqual(code2, 0, output2)
        self.assertIn("auto-cleaned scratch/", output2)
        self.assertFalse(junk.exists())
        self.assertTrue(keep.exists())
        self.assertEqual(loom.Thread(str(self.root)).cycles()[-1]["kind"], "principle")

    def test_thread_gb_skips_nested_child_threads_hardlinks_and_external_symlinks(self):
        # Parent thread with ~15 KB quota; nested child thread holds 30 KB and must not bill parent.
        limit_15kb = 15360 / (2 ** 30)
        (self.root / "loom.toml").write_text(
            f"[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\nthread_gb = {limit_15kb:.12f}\n"
        )
        self.ok("seal")
        child = self.make_sibling("nested_child")
        (child / "scratch" / "big.bin").write_bytes(b"C" * 30000)

        # Hardlinked 10 KB file must be counted once (~10 KB), not twice (~20 KB > 15 KB).
        (self.root / "data").mkdir(exist_ok=True)
        a = self.root / "data" / "a.bin"
        b = self.root / "data" / "b.bin"
        a.write_bytes(b"H" * 10000)
        os.link(a, b)

        # Symlinks to large external dirs/files and dangling links must not inflate thread size.
        ext_dir = self.root.parent / f"ext_{self.root.name}"
        ext_dir.mkdir(exist_ok=True)
        self.addCleanup(loom.shutil.rmtree, ext_dir, True)
        (ext_dir / "huge.bin").write_bytes(b"E" * 50000)
        os.symlink(ext_dir, self.root / "ext_dir_link")
        os.symlink(ext_dir / "huge.bin", self.root / "ext_file_link")
        os.symlink("/nonexistent/loom/target", self.root / "broken_link")

        self.assertIn("Within budget.", self.ok("check"))
        self.assertIn("This cycle: one step of work", self.ok("brief"))
        status_out = self.ok("status")
        self.assertRegex(status_out, r"Thread .+ GB: fine")

        # On a non-thread workspace folder, folder_size() still includes threads inside it.
        non_thread_parent = self.root.parent / f"ws_{self.root.name}"
        non_thread_parent.mkdir()
        self.addCleanup(loom.shutil.rmtree, non_thread_parent, True)
        ws_thread = non_thread_parent / "exp1"
        self.ok("init", str(ws_thread))
        (ws_thread / "scratch" / "blob.bin").write_bytes(b"W" * 20000)
        self.assertGreaterEqual(loom.folder_size(non_thread_parent), 20000)


class TestCycleDiffAndVerifyGate(LoomTestBase):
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


class TestGitCheckpointing(LoomTestBase):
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


class TestKernelAdversarialHardening(LoomTestBase):

    def _pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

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


class TestVersionAndConfig(LoomTestBase):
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


class TestRunLogRotation(LoomTestBase):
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


class TestStoreBoundedness(LoomTestBase):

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

        # Verify `_read_small_verified_text` rejects mismatched SHA-256 and returns text on exact match.
        thread_obj = loom.Thread(str(t))
        actual_sha = hashlib.sha256(model.read_bytes()).hexdigest()
        self.assertIsNone(loom._read_small_verified_text(thread_obj, "model.py", "0" * 64))
        self.assertEqual(
            loom._read_small_verified_text(thread_obj, "model.py", actual_sha),
            model.read_text(encoding="utf-8"),
        )

    def test_atomic_writes_safe_under_concurrent_threads(self):
        target_txt = self.env_dir / "concurrent.txt"
        target_json = self.env_dir / "concurrent.json"
        target_jsonl = self.env_dir / "concurrent.jsonl"
        errors: list[BaseException] = []

        def worker(tid: int):
            try:
                for i in range(15):
                    loom.atomic_write(target_txt, f"thread={tid} iter={i}\n")
                    loom.append_jsonl(target_jsonl, {"thread": tid, "iter": i})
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
        jsonl_rows = [json.loads(line) for line in target_jsonl.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(jsonl_rows), 90)
        leftovers = list(self.env_dir.glob(".*.tmp.*"))
        self.assertEqual(leftovers, [])

        # Verify atomic_write (O_EXCL + O_CLOEXEC) and append_jsonl (O_CLOEXEC + O_NOFOLLOW) flags.
        seen_atomic_flags: list[int] = []
        seen_append_flags: list[int] = []
        seen_inheritable: list[bool] = []
        real_open = os.open

        def spy_open(path, flags, mode=0o777):
            fd = real_open(path, flags, mode)
            p_str = str(path)
            if ".atomic_probe.txt.tmp." in p_str:
                seen_atomic_flags.append(flags)
                seen_inheritable.append(os.get_inheritable(fd))
            elif p_str.endswith("cloexec_probe.jsonl"):
                seen_append_flags.append(flags)
                seen_inheritable.append(os.get_inheritable(fd))
            return fd

        probe_txt = self.env_dir / "atomic_probe.txt"
        probe_log = self.env_dir / "cloexec_probe.jsonl"
        with mock.patch.object(loom.os, "open", side_effect=spy_open):
            loom.atomic_write(probe_txt, "hello\n")
            loom.append_jsonl(probe_log, {"ok": True})
        self.assertEqual(len(seen_atomic_flags), 1)
        self.assertTrue(
            seen_atomic_flags[0] & os.O_EXCL,
            f"atomic_write missing O_EXCL: {seen_atomic_flags[0]:#x}",
        )
        self.assertEqual(len(seen_append_flags), 1)
        if hasattr(os, "O_CLOEXEC"):
            self.assertTrue(
                seen_atomic_flags[0] & os.O_CLOEXEC,
                f"atomic_write missing O_CLOEXEC: {seen_atomic_flags[0]:#x}",
            )
            self.assertTrue(
                seen_append_flags[0] & os.O_CLOEXEC,
                f"append_jsonl missing O_CLOEXEC: {seen_append_flags[0]:#x}",
            )
        if hasattr(os, "O_NOFOLLOW"):
            self.assertTrue(
                seen_append_flags[0] & os.O_NOFOLLOW,
                f"append_jsonl missing O_NOFOLLOW: {seen_append_flags[0]:#x}",
            )
        self.assertEqual(seen_inheritable, [False, False])

        if hasattr(os, "O_NOFOLLOW"):
            real_target = self.env_dir / "real_target.jsonl"
            real_target.write_text("", encoding="utf-8")
            sym_log = self.env_dir / "symlink_probe.jsonl"
            sym_log.symlink_to(real_target)
            with self.assertRaises(OSError):
                loom.append_jsonl(sym_log, {"evil": True})
            self.assertEqual(real_target.read_text(encoding="utf-8"), "")


class TestStateAndOscillationGuardrails(LoomTestBase):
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


class TestVersionV06(LoomTestBase):
    def test_version_is_0_6_0(self):
        semver = tuple(int(p) for p in loom.__version__.split("."))
        self.assertGreaterEqual(semver, (0, 6, 0))
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), f"loom {loom.__version__}")


class TestLastRunAndFailedSurfacing(LoomTestBase):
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


class TestPerCycleTelemetry(LoomTestBase):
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


class TestVersionV07(LoomTestBase):

    def test_version_is_0_7_0(self):
        semver = tuple(int(p) for p in loom.__version__.split("."))
        self.assertGreaterEqual(semver, (0, 7, 0))
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), f"loom {loom.__version__}")


class TestRunDryRun(LoomTestBase):

    def test_run_dry_run_is_read_only_and_enforces_exit_codes_0_1_2(self):
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        t = self.make_thread(
            "t_dry",
            config_text=self.limits + '[cycle]\nauto_commit = true\nverify_cmd = "pytest -q"\n',
        )
        thread = loom.Thread(str(t))
        (thread.store / "STOP").write_text("keep me untouched\n", encoding="utf-8")
        snap_before = (thread.store / "snapshot.json").read_text(encoding="utf-8")
        store_before = sorted(p.name for p in thread.store.iterdir())

        os.environ["OPENAI_API_KEY"] = "sk-dry"
        agents_mod.record_cooldown("openai", seconds=45.0, reason="429")
        lease = pool_mod.acquire_static(["0"], pool_dir, {"thread": "sibling", "pid": 7777, "cycle": 1})
        self.addCleanup(lease.release)

        code, out = self.run_loom(
            "run", "--home", str(t), "--dry-run",
            "--agent", "openai,deepseek", "--gpu", "pool", "--gpu-pool", "0,1",
        )
        self.assertEqual(code, 0, out)
        self.assertIn("Dry run  t_dry (cycle 1, mode: work)", out)
        self.assertIn("Seal     sealed", out)
        self.assertIn("Budget   ok", out)
        self.assertIn("openai [cooldown ", out)
        self.assertIn("deepseek [unavailable (missing DEEPSEEK_API_KEY)]", out)
        self.assertIn("1/2 free; 0:sibling, 1:free", out)
        self.assertIn("verify_cmd=pytest -q, auto_commit=on", out)
        self.assertIn("Result   runnable", out)

        # Strictly read-only: STOP untouched, snapshot unchanged, zero run.lock / last_run.json created!
        self.assertTrue((thread.store / "STOP").is_file())
        self.assertEqual((thread.store / "snapshot.json").read_text(encoding="utf-8"), snap_before)
        self.assertEqual(sorted(p.name for p in thread.store.iterdir()), store_before)

        # Waiting thread is still runnable directly via `loom run --dry-run` -> exit 0.
        self.set_state(t, next_step="Wait for decision.", asks="Proceed with lr=1e-4?")
        self.ok("done", "--home", str(t), "waiting", "Paused waiting for researcher input.")
        code_w, out_w = self.run_loom("run", "--home", str(t), "--dry-run", "--agent", "openai")
        self.assertEqual(code_w, 0, out_w)

        # Unsealed thread -> exit 1 (blocked).
        t_uns = self.make_thread("t_dry_uns", seal=False)
        code_u, out_u = self.run_loom("run", "--home", str(t_uns), "--dry-run", "--agent", "openai")
        self.assertEqual(code_u, 1, out_u)
        self.assertIn("Seal     unsealed", out_u)
        self.assertIn("Blocked", out_u)

        # Finished thread with unchanged Next -> exit 1; updated Next -> exit 0.
        t_fin = self.make_thread("t_dry_fin")
        self.set_state(t_fin, next_step="None.")
        self.ok("done", "--home", str(t_fin), "finished", "Finished thread cleanly.")
        code_f1, out_f1 = self.run_loom("run", "--home", str(t_fin), "--dry-run", "--agent", "openai")
        self.assertEqual(code_f1, 1, out_f1)
        self.assertIn("already finished", out_f1)
        self.set_state(t_fin, next_step="Reopened extra check.")
        code_f2, out_f2 = self.run_loom("run", "--home", str(t_fin), "--dry-run", "--agent", "openai")
        self.assertEqual(code_f2, 0, out_f2)

        # Disk full without auto_clean_scratch -> exit 1; with auto_clean_scratch -> exit 0.
        t_disk = self.make_thread(
            "t_dry_disk",
            config_text="[resources]\ndisk_clean_at = 80\ndisk_stop_at = 90\nauto_clean_scratch = false\n",
        )
        loom.disk = lambda _p: (95, 2 ** 30)
        code_d1, out_d1 = self.run_loom("run", "--home", str(t_disk), "--dry-run", "--agent", "openai")
        self.assertEqual(code_d1, 1, out_d1)
        self.assertIn("disk is 95% full", out_d1)

        (t_disk / "loom.toml").write_text(
            "[resources]\ndisk_clean_at = 80\ndisk_stop_at = 90\nauto_clean_scratch = true\n",
            encoding="utf-8",
        )
        self.ok("seal", "--home", str(t_disk))
        code_d2, out_d2 = self.run_loom("run", "--home", str(t_disk), "--dry-run", "--agent", "openai")
        self.assertEqual(code_d2, 0, out_d2)
        loom.disk = lambda _p: (40, 500 * 2 ** 30)

        # Invalid agent / GPU config -> exit 2.
        code_bad_ag, _ = self.run_loom("run", "--home", str(t), "--dry-run", "--agent", "no-such-agent")
        self.assertEqual(code_bad_ag, 2)
        code_bad_gpu, _ = self.run_loom(
            "run", "--home", str(t), "--dry-run", "--agent", "openai", "--gpu", "pool:3", "--gpu-pool", "0,1",
        )
        self.assertEqual(code_bad_gpu, 2)


class TestVersionV08(LoomTestBase):
    def test_version_is_0_8_0(self):
        semver = tuple(int(p) for p in loom.__version__.split("."))
        self.assertGreaterEqual(semver, (0, 8, 0))
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), f"loom {loom.__version__}")


class TestCheckVerify(LoomTestBase):
    def test_check_verify_security_read_only_and_exit_codes(self):
        # 1. Unsealed thread: MUST refuse to execute verify_cmd!
        t_uns = self.make_thread(
            "t_chk_uns",
            config_text=self.limits + '[cycle]\nverify_cmd = "touch scratch/pwn_unsealed.txt"\n',
            seal=False,
        )
        code_u, out_u = self.run_loom("check", "--home", str(t_uns), "--verify")
        self.assertEqual(code_u, 1, out_u)
        self.assertIn("Verify refused", out_u)
        self.assertFalse((t_uns / "scratch" / "pwn_unsealed.txt").exists())

        # 2. Tampered loom.toml (seal == "changed"): MUST refuse to execute attacker verify_cmd!
        t_tamp = self.make_thread("t_chk_tamp")
        (t_tamp / "loom.toml").write_text(
            self.limits + '[cycle]\nverify_cmd = "touch scratch/pwn_tampered.txt"\n',
            encoding="utf-8",
        )
        code_t, out_t = self.run_loom("check", "--home", str(t_tamp), "--verify")
        self.assertEqual(code_t, 1, out_t)
        self.assertIn("Verify refused", out_t)
        self.assertFalse((t_tamp / "scratch" / "pwn_tampered.txt").exists())

        # 3. Sealed thread with NO verify_cmd configured -> informative note, exit 0 if clean, 1 if over budget.
        t_none = self.make_thread("t_chk_none")
        code_n0, out_n0 = self.run_loom("check", "--home", str(t_none), "--verify")
        self.assertEqual(code_n0, 0, out_n0)
        self.assertIn("No verify_cmd configured in loom.toml.", out_n0)

        (t_none / "STATE.md").write_text("# State\n\n## Big picture\nNothing.\n\n## Next\nStep.\n", encoding="utf-8")
        code_n1, out_n1 = self.run_loom("check", "--home", str(t_none), "--verify")
        self.assertEqual(code_n1, 1, out_n1)
        self.assertIn("No verify_cmd configured in loom.toml.", out_n1)

        # 4. Sealed thread with passing verify_cmd -> exit 0, strictly read-only on .loom/!
        t_pass = self.make_thread(
            "t_chk_pass",
            config_text=self.limits + f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, "-c", "print(\'ALL_GOOD\')"]\n',
        )
        thread_pass = loom.Thread(str(t_pass))
        store_before = {p.name: p.read_bytes() for p in thread_pass.store.iterdir() if p.is_file()}
        code_p, out_p = self.run_loom("check", "--home", str(t_pass), "--verify")
        self.assertEqual(code_p, 0, out_p)
        self.assertIn("Within budget.", out_p)
        self.assertIn("Verify passed.", out_p)
        store_after = {p.name: p.read_bytes() for p in thread_pass.store.iterdir() if p.is_file()}
        self.assertEqual(store_before, store_after)

        # Passing verify_cmd with a budget problem STILL exits 1!
        for i in range(13):
            (t_pass / f"f{i}.py").write_text("x = 1\n", encoding="utf-8")
        code_pb, out_pb = self.run_loom("check", "--home", str(t_pass), "--verify")
        self.assertEqual(code_pb, 1, out_pb)
        self.assertIn("Verify passed.", out_pb)

        # 5. Sealed thread with failing verify_cmd -> prints Verify failed + tail, exits 1.
        t_fail = self.make_thread(
            "t_chk_fail",
            config_text=self.limits + (
                f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, "-c", '
                '"import sys; print(\'METRIC_NAN_ERROR\'); sys.exit(3)"]\n'
            ),
        )
        code_f, out_f = self.run_loom("check", "--home", str(t_fail), "--verify")
        self.assertEqual(code_f, 1, out_f)
        self.assertIn("Verify failed:", out_f)
        self.assertIn("METRIC_NAN_ERROR", out_f)

        # 6. verify_cmd attempting to call `loom done` OR recursive `loom check --verify` is blocked by LOOM_IN_VERIFY=1.
        t_rec = self.make_thread(
            "t_chk_rec",
            config_text=self.limits + (
                f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, {json.dumps(str(LOOM_SCRIPT))}, '
                '"done", "principle", "Sneaky done inside check verify."]\n'
            ),
        )
        code_r, out_r = self.run_loom("check", "--home", str(t_rec), "--verify")
        self.assertEqual(code_r, 1, out_r)
        self.assertIn("Verify failed:", out_r)
        self.assertEqual(loom.Thread(str(t_rec)).cycles(), [])

        t_rec2 = self.make_thread(
            "t_chk_rec_self",
            config_text=self.limits + (
                f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, {json.dumps(str(LOOM_SCRIPT))}, '
                '"check", "--verify"]\n'
            ),
        )
        code_r2, out_r2 = self.run_loom("check", "--home", str(t_rec2), "--verify")
        self.assertEqual(code_r2, 1, out_r2)
        self.assertIn("already running inside cycle.verify_cmd", out_r2)


class TestVersionV09(LoomTestBase):
    def test_version_is_0_9_0(self):
        semver = tuple(int(p) for p in loom.__version__.split("."))
        self.assertGreaterEqual(semver, (0, 9, 0))
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), f"loom {loom.__version__}")


class TestCheckJson(LoomTestBase):
    EXPECTED_KEYS = {
        "thread", "ok", "sealed", "mode", "facts", "files", "max_files",
        "depth", "max_depth", "state_lines", "max_state_lines", "disk_pct",
        "clean_at", "stop_at", "thread_bytes", "thread_gb", "blocking",
        "untidy", "step_back_due", "finished",
    }

    def test_check_json_clean_unsealed_over_budget_and_stepback(self):
        # 1. Clean sealed thread with thread_gb quota enabled.
        cfg = (
            "[budget]\nfiles = 6\ndepth = 2\nstate_lines = 50\n"
            "[cycle]\nstep_back_every = 3\ndetail_streak = 2\n"
            "[resources]\ndisk_clean_at = 90\ndisk_stop_at = 95\nthread_gb = 2\n"
        )
        t = self.make_thread("t_chk_json", config_text=cfg)
        (t / "main.py").write_text("print('hi')\n", encoding="utf-8")
        code, out = self.run_loom("check", "--home", str(t), "--json")
        self.assertEqual(code, 0, out)
        data = json.loads(out)
        self.assertEqual(set(data.keys()), self.EXPECTED_KEYS)
        self.assertNotIn("verify", data)
        self.assertEqual(data["thread"], "t_chk_json")
        self.assertTrue(data["ok"])
        self.assertEqual(data["sealed"], "sealed")
        self.assertEqual(data["mode"], "work")
        self.assertEqual(data["files"], 1)
        self.assertEqual(data["max_files"], 6)
        self.assertEqual(data["depth"], 0)
        self.assertEqual(data["max_depth"], 2)
        self.assertGreater(data["state_lines"], 0)
        self.assertEqual(data["max_state_lines"], 50)
        self.assertEqual(data["disk_pct"], 40)
        self.assertEqual(data["clean_at"], 90)
        self.assertEqual(data["stop_at"], 95)
        self.assertIsInstance(data["thread_bytes"], int)
        self.assertEqual(data["thread_gb"], 2.0)
        self.assertEqual(data["blocking"], [])
        self.assertEqual(data["untidy"], [])
        self.assertIsNone(data["step_back_due"])
        self.assertFalse(data["finished"])

        # 2. Step-back due -> still exit 0, ok=True, mode="stepback".
        for idx in range(2):
            self.set_state(t, next_step=f"Detail step {idx + 1}.")
            self.ok("done", "--home", str(t), "detail", f"Ran detail step number {idx + 1} cleanly.")
        code_sb, out_sb = self.run_loom("check", "--home", str(t), "--json")
        self.assertEqual(code_sb, 0, out_sb)
        data_sb = json.loads(out_sb)
        self.assertTrue(data_sb["ok"])
        self.assertEqual(data_sb["mode"], "stepback")
        self.assertIsInstance(data_sb["step_back_due"], str)
        self.assertIn("detail", data_sb["step_back_due"])

        # 3. Over file budget -> exit 1, ok=False, mode="cleanup", untidy non-empty.
        for i in range(7):
            (t / f"extra_{i}.py").write_text("x = 1\n", encoding="utf-8")
        code_ov, out_ov = self.run_loom("check", "--home", str(t), "--json")
        self.assertEqual(code_ov, 1, out_ov)
        data_ov = json.loads(out_ov)
        self.assertFalse(data_ov["ok"])
        self.assertEqual(data_ov["mode"], "cleanup")
        self.assertEqual(data_ov["files"], 8)
        self.assertTrue(data_ov["untidy"])

        # 4. Unsealed thread -> exit 1, ok=False, sealed="unsealed", mode="stop".
        t_uns = self.make_thread("t_chk_uns_json", seal=False)
        code_u, out_u = self.run_loom("check", "--home", str(t_uns), "--json")
        self.assertEqual(code_u, 1, out_u)
        data_u = json.loads(out_u)
        self.assertFalse(data_u["ok"])
        self.assertEqual(data_u["sealed"], "unsealed")
        self.assertEqual(data_u["mode"], "stop")
        self.assertTrue(data_u["blocking"])

    def test_check_verify_json_security_exit_codes_and_read_only(self):
        # 1. Unsealed -> refuses verify_cmd, never runs it.
        t_uns = self.make_thread(
            "t_vj_uns",
            config_text=self.limits + '[cycle]\nverify_cmd = "touch scratch/pwn1.txt"\n',
            seal=False,
        )
        code_u, out_u = self.run_loom("check", "--home", str(t_uns), "--verify", "--json")
        self.assertEqual(code_u, 1, out_u)
        du = json.loads(out_u)
        self.assertFalse(du["ok"])
        self.assertEqual(du["verify"]["ran"], False)
        self.assertEqual(du["verify"]["ok"], False)
        self.assertIn("sealed", du["verify"]["detail"])
        self.assertFalse((t_uns / "scratch" / "pwn1.txt").exists())

        # 2. Tampered loom.toml -> refuses verify_cmd, never runs it.
        t_tamp = self.make_thread("t_vj_tamp")
        (t_tamp / "loom.toml").write_text(
            self.limits + '[cycle]\nverify_cmd = "touch scratch/pwn2.txt"\n',
            encoding="utf-8",
        )
        code_t, out_t = self.run_loom("check", "--home", str(t_tamp), "--verify", "--json")
        self.assertEqual(code_t, 1, out_t)
        dt = json.loads(out_t)
        self.assertFalse(dt["ok"])
        self.assertEqual(dt["sealed"], "changed")
        self.assertEqual(dt["verify"]["ran"], False)
        self.assertEqual(dt["verify"]["ok"], False)
        self.assertFalse((t_tamp / "scratch" / "pwn2.txt").exists())

        # 3. Sealed with NO verify_cmd configured -> verify.ok is None.
        t_none = self.make_thread("t_vj_none")
        code_n, out_n = self.run_loom("check", "--home", str(t_none), "--verify", "--json")
        self.assertEqual(code_n, 0, out_n)
        dn = json.loads(out_n)
        self.assertTrue(dn["ok"])
        self.assertEqual(dn["verify"]["ran"], False)
        self.assertIsNone(dn["verify"]["ok"])
        self.assertIn("No verify_cmd", dn["verify"]["detail"])

        # 4. Sealed with passing verify_cmd -> read-only on .loom/, ok=True, verify.ok=True.
        t_pass = self.make_thread(
            "t_vj_pass",
            config_text=self.limits + (
                f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, "-c", "print(\'OK_STDOUT\')"]\n'
            ),
        )
        store = loom.Thread(str(t_pass)).store
        before = {p.name: p.read_bytes() for p in store.iterdir() if p.is_file()}
        code_p, out_p = self.run_loom("check", "--home", str(t_pass), "--verify", "--json")
        self.assertEqual(code_p, 0, out_p)
        dp = json.loads(out_p)
        self.assertTrue(dp["ok"])
        self.assertEqual(dp["verify"]["ran"], True)
        self.assertEqual(dp["verify"]["ok"], True)
        after = {p.name: p.read_bytes() for p in store.iterdir() if p.is_file()}
        self.assertEqual(before, after)

        # 5. LOOM_IN_VERIFY=1 recursion guard -> refuses cleanly in JSON mode.
        os.environ["LOOM_IN_VERIFY"] = "1"
        try:
            code_r, out_r = self.run_loom("check", "--home", str(t_pass), "--verify", "--json")
        finally:
            os.environ.pop("LOOM_IN_VERIFY", None)
        self.assertEqual(code_r, 1, out_r)
        dr = json.loads(out_r)
        self.assertFalse(dr["ok"])
        self.assertEqual(dr["verify"]["ran"], False)
        self.assertEqual(dr["verify"]["ok"], False)
        self.assertIn("already running inside cycle.verify_cmd", dr["verify"]["detail"])

        # 6. Passing verify_cmd with budget problem -> exit 1, ok=False, verify.ok=True.
        for i in range(13):
            (t_pass / f"b{i}.py").write_text("x = 1\n", encoding="utf-8")
        code_pb, out_pb = self.run_loom("check", "--home", str(t_pass), "--verify", "--json")
        self.assertEqual(code_pb, 1, out_pb)
        dpb = json.loads(out_pb)
        self.assertFalse(dpb["ok"])
        self.assertEqual(dpb["verify"]["ran"], True)
        self.assertEqual(dpb["verify"]["ok"], True)
        self.assertTrue(dpb["untidy"])

        # 7. Failing verify_cmd -> exit 1, ok=False, verify.ran=True, verify.ok=False, detail captures error.
        t_fail = self.make_thread(
            "t_vj_fail",
            config_text=self.limits + (
                f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, "-c", '
                '"import sys; print(\'BAD_LOSS_NAN\'); sys.exit(2)"]\n'
            ),
        )
        code_f, out_f = self.run_loom("check", "--home", str(t_fail), "--verify", "--json")
        self.assertEqual(code_f, 1, out_f)
        df = json.loads(out_f)
        self.assertFalse(df["ok"])
        self.assertEqual(df["verify"]["ran"], True)
        self.assertEqual(df["verify"]["ok"], False)
        self.assertIn("BAD_LOSS_NAN", df["verify"]["detail"])


class TestVersionV10(LoomTestBase):
    def test_version_is_1_0_0(self):
        semver = tuple(int(p) for p in loom.__version__.split("."))
        self.assertGreaterEqual(semver, (1, 0, 0))
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), f"loom {loom.__version__}")


class TestStrictConfigValidation(LoomTestBase):
    def test_config_template_places_ignore_at_top_level_and_seals_cleanly(self):
        parsed = tomllib.loads(loom.CONFIG_TEMPLATE)
        self.assertIn("ignore", parsed)
        self.assertIsInstance(parsed["ignore"], list)
        self.assertNotIn("ignore", parsed.get("resources", {}))

        # Default `loom init` + filled charter seals cleanly under strict validation.
        t = self.make_thread("t_default_tpl", config_text=None, seal=True)
        cfg = loom.Thread(str(t)).config()
        self.assertIn("data", cfg["ignore"])

    def test_strict_validation_rejects_unknown_sections_and_keys_with_helpful_hints(self):
        cases = (
            (
                '[resources]\nignore = ["data"]\n',
                "unknown key resources.ignore",
                "did you mean top-level ignore = [...] before [budget]?",
            ),
            (
                '[cycle]\nverify = "pytest -q"\n',
                "unknown key cycle.verify",
                "did you mean cycle.verify_cmd?",
            ),
            (
                "[budgets]\nfiles = 8\n",
                "unknown top-level key 'budgets'",
                "did you mean [budget]?",
            ),
            (
                "[budget]\nmax_files = 10\n",
                "unknown key budget.max_files",
                "did you mean budget.files?",
            ),
            (
                "[cycle]\nstep_back_evry = 4\n",
                "unknown key cycle.step_back_evry",
                "did you mean cycle.step_back_every?",
            ),
            (
                "[budget]\nverify_cmd = 'true'\n",
                "unknown key budget.verify_cmd",
                "did you mean cycle.verify_cmd?",
            ),
            (
                "files = 10\n",
                "unknown top-level key 'files'",
                "did you mean [budget] files = ...?",
            ),
            (
                "mystery_setting = 42\n",
                "unknown top-level key 'mystery_setting'",
                "valid top-level keys:",
            ),
        )
        for idx, (toml_body, expected_key, expected_hint) in enumerate(cases):
            t = self.make_thread(f"t_bad_{idx}", config_text=toml_body, seal=False)
            code, out = self.run_loom("seal", "--home", str(t))
            self.assertEqual(code, 2, f"case {idx} should fail with exit 2: {out}")
            self.assertIn(expected_key, out, f"case {idx}: {out}")
            self.assertIn(expected_hint, out, f"case {idx}: {out}")

    def test_agents_table_remains_open_for_custom_user_aliases(self):
        cfg_text = (
            'ignore = ["data", "results"]\n'
            "[budget]\nfiles = 10\ndepth = 2\nstate_lines = 120\n"
            "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"
            "[agents]\n"
            'work = "my_fast_alias"\n'
            'stepback = "my_reasoning_alias"\n'
            'my_fast_alias = "gpt-4o@openai"\n'
            "[agents.my_reasoning_alias]\n"
            'kind = "api"\n'
            'api_base = "https://api.openai.com/v1"\n'
            'model = "o3-mini"\n'
            'api_key_env = "OPENAI_API_KEY"\n'
            "max_tokens = 4096\n"
        )
        t = self.make_thread("t_custom_agents", config_text=cfg_text, seal=True)
        cfg = loom.Thread(str(t)).config()
        self.assertIn("my_fast_alias", cfg["agents"])
        self.assertIn("my_reasoning_alias", cfg["agents"])
        self.assertEqual(cfg["agents"]["my_reasoning_alias"]["model"], "o3-mini")


class TestVersionV101(LoomTestBase):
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


class TestFormatDiffAndLiteralAutoCommit(LoomTestBase):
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


class TestVersionCurrent(LoomTestBase):
    def test_version_is_1_2_8_in_cli_and_plugin_manifest(self):
        self.assertEqual(loom.__version__, "1.2.8")
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), "loom 1.2.8")
        plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(plugin["version"], "1.2.8")


class TestBriefErgonomicsAndSharedPrimitives(LoomTestBase):
    def test_brief_modes_are_unambiguous_and_suppress_idle_gpu_nudge_outside_work(self):
        cfg = (
            "[budget]\nfiles = 2\ndepth = 1\nstate_lines = 40\n"
            "[cycle]\nstep_back_every = 5\ndetail_streak = 2\n"
            "[resources]\ndisk_clean_at = 80\ndisk_stop_at = 90\ngpu = \"0\"\n"
        )
        t = self.make_thread("t_brief", config_text=cfg)
        loom.gpus = lambda: [{"index": "0", "busy": 0, "used": 0, "total": 24 * 2 ** 30}]

        # work mode: explicit Forbidden rules + idle GPU start nudge
        work_brief = self.ok("brief", "--home", str(t))
        self.assertIn("## This cycle: one step of work", work_brief)
        self.assertIn("Forbidden:", work_brief)
        self.assertIn("GPU 0  idle. Start the next experiment on it.", work_brief)

        # cleanup (over budget)
        for idx in range(3):
            (t / f"f{idx}.py").write_text("x = 1\n", encoding="utf-8")
        cleanup_brief = self.ok("brief", "--home", str(t))
        self.assertIn("## This cycle: clean up\n", cleanup_brief)
        self.assertIn("Forbidden:", cleanup_brief)
        self.assertIn('done cleanup "<what you removed>"', cleanup_brief)
        self.assertIn("- GPU 0  idle\n", cleanup_brief)
        self.assertNotIn("Start the next experiment on it.", cleanup_brief)
        for idx in range(3):
            (t / f"f{idx}.py").unlink()

        # disk-warn & disk-stop
        loom.disk = lambda _p: (85, 20 * 2 ** 30)
        warn_brief = self.ok("brief", "--home", str(t))
        self.assertIn("## This cycle: clean up\n", warn_brief)
        self.assertNotIn("Start the next experiment on it.", warn_brief)

        loom.disk = lambda _p: (95, 5 * 2 ** 30)
        stop_brief = self.ok("brief", "--home", str(t))
        self.assertIn("## This cycle: clean up (disk stop)", stop_brief)
        self.assertIn("Stop writing.", stop_brief)
        self.assertNotIn("Start the next experiment on it.", stop_brief)
        loom.disk = lambda _p: (40, 500 * 2 ** 30)

        # stepback (2 details in a row)
        for _ in range(2):
            self.set_state(t)
            self.ok("done", "--home", str(t), "detail", "Added a small helper option.")
        sb_brief = self.ok("brief", "--home", str(t))
        self.assertIn("## This cycle: step back", sb_brief)
        self.assertIn("Forbidden:", sb_brief)
        self.assertIn("- GPU 0  idle\n", sb_brief)
        self.assertNotIn("Start the next experiment on it.", sb_brief)

        # waiting mode
        self.set_state(t, asks="Approve larger batch size?")
        self.ok("done", "--home", str(t), "waiting", "Need researcher approval on batch size.")
        wait_brief = self.ok("brief", "--home", str(t))
        self.assertIn("## This cycle: waiting on the researcher", wait_brief)
        self.assertIn("Forbidden:", wait_brief)
        self.assertIn("loom answer", wait_brief)
        self.assertNotIn("one step of work", wait_brief)
        self.assertNotIn("Start the next experiment on it.", wait_brief)

        # finished mode
        self.set_state(t, next_step="None.", asks="Nothing.")
        self.ok("done", "--home", str(t), "finished", "All charter criteria satisfied cleanly.")
        fin_brief = self.ok("brief", "--home", str(t))
        self.assertIn("## This cycle: finished", fin_brief)
        self.assertNotIn("one step of work", fin_brief)
        self.assertNotIn("Start the next experiment on it.", fin_brief)

    def test_shared_lock_and_atomic_write_primitives_hardened_across_modules(self):
        # hooks._open_hook_lock uses O_NOFOLLOW via shared pool._open_lockfile
        outside = self.env_dir / "outside_hook.lock"
        outside.write_text("do not touch\n", encoding="utf-8")
        store = self.root / ".loom_hook_test"
        store.mkdir()
        (store / "hook_session.lock").symlink_to(outside)
        with self.assertRaises(OSError):
            hooks_mod._open_hook_lock(store)

        # agents._read_cooldown_entries handles UTF-8 BOM cleanly
        cd_file = self.env_dir / "bom_cooldown.json"
        cd_file.write_bytes(b"\xef\xbb\xbf" + json.dumps({"openai": {"until": 9999999999.0}}).encode("utf-8"))
        entries = agents_mod._read_cooldown_entries(cd_file)
        self.assertIn("openai", entries)


class TestFifoSnapshotSafety(LoomTestBase):
    def test_fifo_in_thread_never_hangs_snapshot_or_done(self):
        if not hasattr(os, "mkfifo"):
            self.skipTest("os.mkfifo unavailable")
        t = self.make_thread(self.root / "t_fifo")
        fifo_path = t / "ipc.fifo"
        os.mkfifo(fifo_path)
        (t / "STATE.md").write_text(
            STATE_TPL.format(big="Testing FIFO safety.", next="Step 2.", asks="Nothing."),
            encoding="utf-8",
        )
        t0 = time.monotonic()
        snap = loom.take_snapshot(loom.Thread(str(t)), cache_text=True)
        self.assertIn("ipc.fifo", snap["files"])
        self.assertIsNone(snap["files"]["ipc.fifo"]["lines"])
        self.ok("done", "--home", str(t), "principle", "Closed cycle cleanly with FIFO present.")
        self.assertLess(time.monotonic() - t0, 5.0)


class TestChmod000DirectorySafety(LoomTestBase):
    def test_unreadable_subdir_never_crashes_check_done_report_or_watch(self):
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root bypasses chmod 000")
        pf = self.root / "pf_perm"
        pf.mkdir()
        t = self.make_thread(
            pf / "t_perm",
            config_text=self.limits + "thread_gb = 1\n",
        )
        locked_inside = t / "locked_inside"
        locked_inside.mkdir()
        (locked_inside / "secret.py").write_text("x = 1\n", encoding="utf-8")

        locked_sibling = pf / "locked_sibling"
        locked_sibling.mkdir()
        (locked_sibling / "CHARTER.md").write_text("# Charter\n", encoding="utf-8")

        os.chmod(locked_inside, 0o000)
        os.chmod(locked_sibling, 0o000)
        try:
            self.ok("check", "--home", str(t))
            (t / "STATE.md").write_text(
                STATE_TPL.format(big="Locked dir test.", next="Step 2.", asks="Nothing."),
                encoding="utf-8",
            )
            self.ok("done", "--home", str(t), "principle", "Completed cycle despite unreadable subdir.")

            rc_rep, out_rep = self.run_loom("report", str(pf), "--json")
            self.assertEqual(rc_rep, 0, out_rep)
            rep = json.loads(out_rep)
            self.assertEqual([r["thread"] for r in rep["threads"]], ["t_perm"])

            rc_w, out_w = self.run_loom("watch", str(pf), "--once", "--json")
            self.assertEqual(rc_w, 0, out_w)
            w = json.loads(out_w)
            self.assertEqual([r["name"] for r in w["threads"]], ["t_perm"])
        finally:
            os.chmod(locked_inside, 0o755)
            os.chmod(locked_sibling, 0o755)


class TestLastRunCorruptUtf8(LoomTestBase):
    def test_corrupt_utf8_last_run_json_returns_none_and_never_crashes_report(self):
        t = self.make_thread(self.root / "t_lr_utf8")
        (t / ".loom" / "last_run.json").write_bytes(b"\xff\xfe\x00invalid")
        self.assertIsNone(loom.load_last_run(loom.Thread(str(t))))
        rc_rep, out_rep = self.run_loom("report", str(t), "--json")
        self.assertEqual(rc_rep, 0, out_rep)
        rep = json.loads(out_rep)
        self.assertEqual(rep["threads"][0]["status"], "idle")
        rc_w, out_w = self.run_loom("watch", str(t), "--once", "--json")
        self.assertEqual(rc_w, 0, out_w)


class TestUtf8BomSupport(LoomTestBase):
    def test_utf8_bom_in_toml_charter_state_and_sections(self):
        t = self.make_thread(self.root / "t_bom", seal=False)
        charter = re.sub(r"<[^>]+>", "BOM charter test.", loom.CHARTER_TEMPLATE)
        (t / "CHARTER.md").write_bytes(("\ufeff" + charter).encode("utf-8"))
        (t / "loom.toml").write_bytes(("\ufeff" + self.limits).encode("utf-8"))
        # Line 1 starts directly with BOM + "## Big picture".
        bom_state = "\ufeff## Big picture\nBOM state works.\n\n## Next\nRun step 1.\n\n## Waiting on the researcher\nNothing.\n"
        (t / "STATE.md").write_bytes(bom_state.encode("utf-8"))

        # Direct sections() call with leading BOM parses line-1 heading cleanly.
        sec = loom.sections(bom_state)
        self.assertEqual(sec.get("big picture"), "BOM state works.")
        self.assertEqual(sec.get("next"), "Run step 1.")

        self.ok("seal", "--home", str(t))
        self.ok("check", "--home", str(t))
        self.ok("done", "--home", str(t), "principle", "Verified UTF-8 BOM handling in config and state.")


class TestSymlinkDirLoopWalkTree(LoomTestBase):
    def test_symlink_dir_loops_never_register_as_child_threads(self):
        t = self.make_thread(self.root / "t_symloop")
        (t / "loop_self").symlink_to(".")
        (t / "sub").mkdir()
        (t / "sub" / "loop_parent").symlink_to("..")
        (t / "real_child").mkdir()
        (t / "real_child" / "CHARTER.md").write_text("# Child\n", encoding="utf-8")

        thread = loom.Thread(str(t))
        files, children = thread._walk_tree()
        self.assertEqual(children, ["real_child"])
        self.assertNotIn("loop_self", children)
        self.assertNotIn("sub/loop_parent", children)
        self.assertEqual(files, [])

        # `folder_size`, `check`, and `done` complete cleanly with symlink loops present.
        self.assertGreaterEqual(loom.folder_size(t), 0)
        self.ok("check", "--home", str(t))
        (t / "STATE.md").write_text(
            STATE_TPL.format(big="Symlink loop safe.", next="Step 2.", asks="Nothing."),
            encoding="utf-8",
        )
        self.ok("done", "--home", str(t), "principle", "Verified symlink loop pruning in walk tree.")


class TestKernelThreadRootContainment(LoomOpsTestBase):
    def test_malicious_scratch_and_ignore_config_rejected(self):
        t = self.make_thread("t_cfg", seal=False)
        bad_scratches = [
            "/", "../..", "../outside", ".", "./", "./.", ".loom", ".loom/",
            ".loom/sub", ".LOOM/cache", ".git", ".git/hooks", "a/../b",
            "~/tmp", "scratch\\\\..\\\\x", "CHARTER.md", "STATE.md", "loom.toml",
            "", "   ",
        ]
        for bad in bad_scratches:
            (t / "loom.toml").write_text(f'[resources]\nscratch = "{bad}"\n', encoding="utf-8")
            with self.assertRaises(loom.LoomError, msg=f"scratch={bad!r} must be rejected"):
                loom.Thread(str(t)).config()

        bad_ignores = ["/", "../..", "a/../b", "~/data", ".", "./", "a\\\\b"]
        for bad in bad_ignores:
            (t / "loom.toml").write_text(f'ignore = ["{bad}"]\n' + self.limits, encoding="utf-8")
            with self.assertRaises(loom.LoomError, msg=f"ignore=[{bad!r}] must be rejected"):
                loom.Thread(str(t)).config()

        # Valid trailing slash and nested relative paths remain accepted.
        (t / "loom.toml").write_text(
            'ignore = ["data/", "runs/cache"]\n[resources]\nscratch = "tmp/work"\n'
            'disk_clean_at = 101\ndisk_stop_at = 101\n',
            encoding="utf-8",
        )
        cfg = loom.Thread(str(t)).config()
        self.assertEqual(cfg["resources"]["scratch"], "tmp/work")

        # Runtime defense-in-depth: _safe_scratch_dir rejects reserved roots even if config validation is bypassed.
        (t / ".git").mkdir(exist_ok=True)
        for reserved in (".git", ".loom", "CHARTER.md", "STATE.md", "loom.toml"):
            self.assertIsNone(
                loom._safe_scratch_dir(loom.Thread(str(t)), config={"resources": {"scratch": reserved}}),
                f"_safe_scratch_dir must reject reserved root {reserved!r}",
            )

    def test_clean_scratch_and_auto_clean_never_traverse_symlinks(self):
        outside = self.env_dir / "outside_precious"
        outside.mkdir()
        victim = outside / "keep.txt"
        victim.write_text("precious", encoding="utf-8")

        # 1. Direct symlink scratch -> outside
        t1 = self.make_thread("t_sym_direct", seal=False)
        (t1 / "scratch").rmdir()
        (t1 / "scratch").symlink_to(outside)
        (t1 / "loom.toml").write_text(
            "[resources]\ndisk_clean_at = 80\ndisk_stop_at = 90\nauto_clean_scratch = true\n",
            encoding="utf-8",
        )
        self.ok("seal", "--home", str(t1))
        self.assertEqual(loom.clean_scratch(loom.Thread(str(t1))), 0)
        self.assertTrue(victim.is_file())

        # Disk full auto_clean_scratch in cmd_run also skips symlinked scratch safely.
        loom.disk = lambda _p: (95, 2 ** 30)
        code, out, _ = self.run_loom("run", "--home", str(t1), "--pause", "0", "--max-cycles", "1", "--", "true")
        self.assertEqual(code, 1, out)
        self.assertTrue(victim.is_file())
        loom.disk = lambda _p: (40, 500 * 2 ** 30)

        # 2. Ancestor symlink pointing outside (sub -> outside, scratch = "sub/inner")
        inner = outside / "inner"
        inner.mkdir()
        inner_victim = inner / "keep2.txt"
        inner_victim.write_text("precious2", encoding="utf-8")
        t2 = self.make_thread(
            "t_sym_anc_out",
            config_text='[resources]\nscratch = "sub/inner"\ndisk_clean_at = 101\ndisk_stop_at = 101\n',
        )
        (t2 / "sub").symlink_to(outside)
        self.assertEqual(loom.clean_scratch(loom.Thread(str(t2))), 0)
        self.assertTrue(inner_victim.is_file())

        # 3. Ancestor symlink pointing INSIDE thread to code dir (sub -> src, scratch = "sub/mod")
        t3 = self.make_thread(
            "t_sym_anc_in",
            config_text='[resources]\nscratch = "sub/mod"\ndisk_clean_at = 101\ndisk_stop_at = 101\n',
        )
        (t3 / "src" / "mod").mkdir(parents=True)
        code_victim = t3 / "src" / "mod" / "core.py"
        code_victim.write_text("x = 1\n", encoding="utf-8")
        (t3 / "sub").symlink_to(t3 / "src")
        self.assertEqual(loom.clean_scratch(loom.Thread(str(t3))), 0)
        self.assertTrue(code_victim.is_file())

        # 4. Ancestor symlink in ignore = ["sub/data"] is skipped safely by _ignored_folder_stats
        t4 = self.make_thread(
            "t_ign_anc",
            config_text='ignore = ["sub/inner"]\n' + self.limits,
        )
        (t4 / "sub").symlink_to(outside)
        folders, total, _ = loom._ignored_folder_stats(loom.Thread(str(t4)), loom.Thread(str(t4)).config())
        self.assertEqual(folders, {})
        self.assertEqual(total, 0)

        # 5. Legitimate nested dir inside scratch/ is recursively deleted by clean_scratch,
        # and is_code_file detects #!/bin/sh shebang inside .txt prose files.
        t5 = self.make_thread("t_clean_real")
        nested = t5 / "scratch" / "nested_sub"
        nested.mkdir(parents=True)
        (nested / "big.bin").write_bytes(b"x" * 1024)
        (t5 / "scratch" / "keep_link").symlink_to(victim)
        freed = loom.clean_scratch(loom.Thread(str(t5)))
        self.assertGreaterEqual(freed, 1024)
        self.assertFalse(nested.exists())
        self.assertFalse((t5 / "scratch" / "keep_link").is_symlink())
        self.assertTrue(victim.is_file())
        (t5 / "notes.txt").write_text("plain prose\n", encoding="utf-8")
        (t5 / "script.txt").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        self.assertFalse(loom.is_code_file(t5, Path("notes.txt")))
        self.assertTrue(loom.is_code_file(t5, Path("script.txt")))

        # Extensionless shebang or executable (+x) files are code; plain non-exec extensionless files are not.
        (t5 / "plain_note").write_text("just notes\n", encoding="utf-8")
        (t5 / "shebang_tool").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        exec_tool = t5 / "exec_tool"
        exec_tool.write_text("compiled-or-exec payload\n", encoding="utf-8")
        os.chmod(exec_tool, 0o755)
        self.assertFalse(loom.is_code_file(t5, Path("plain_note")))
        self.assertTrue(loom.is_code_file(t5, Path("shebang_tool")))
        self.assertTrue(loom.is_code_file(t5, Path("exec_tool")))

    def test_store_symlinks_snapshot_cache_and_log_rotation_containment(self):
        outside = self.env_dir / "outside_store"
        outside.mkdir()
        ext_txt = outside / ("a" * 64 + ".txt")
        ext_txt.write_text("do not delete", encoding="utf-8")

        # 1. Symlinked .loom is refused by Thread and start_thread.
        t_bad = self.root / "t_bad_store"
        t_bad.mkdir()
        (t_bad / "CHARTER.md").write_text("# Charter\n", encoding="utf-8")
        (t_bad / ".loom").symlink_to(outside)
        with self.assertRaises(loom.LoomError):
            loom.Thread(str(t_bad))
        with self.assertRaises(loom.LoomError):
            loom.start_thread(t_bad)

        # 2. Dangling symlink CHARTER.md in start_thread never creates outside file.
        t_dang = self.root / "t_dangling"
        t_dang.mkdir()
        dangling_target = outside / "should_not_be_created.md"
        (t_dang / "CHARTER.md").symlink_to(dangling_target)
        with self.assertRaises(loom.LoomError):
            loom.start_thread(t_dang)
        self.assertFalse(dangling_target.exists())

        # 3. Symlinked .loom/snapshot_cache never deletes external .txt files during prune.
        t = self.make_thread("t_cache")
        cache_link = t / ".loom" / "snapshot_cache"
        if cache_link.is_dir():
            for f in list(cache_link.iterdir()):
                f.unlink()
            cache_link.rmdir()
        cache_link.symlink_to(outside)
        loom._prune_snapshot_cache(loom.Thread(str(t)), {"files": {}})
        self.assertTrue(ext_txt.is_file())
        cache_link.unlink()

        # Symlinked .loom/snapshot_cache pointing to an IN-THREAD directory is also refused by _safe_cache_dir.
        in_thread_dir = t / "in_thread_notes"
        in_thread_dir.mkdir()
        in_thread_txt = in_thread_dir / ("b" * 64 + ".txt")
        in_thread_txt.write_text("keep in-thread file", encoding="utf-8")
        cache_link.symlink_to(in_thread_dir)
        self.assertIsNone(loom._safe_cache_dir(loom.Thread(str(t))))
        loom._prune_snapshot_cache(loom.Thread(str(t)), {"files": {}})
        self.assertTrue(in_thread_txt.is_file())
        cache_link.unlink()

        # 4. Tampered snapshot.json sha256 & rel_str cannot escape .loom/snapshot_cache or thread.root.
        evil_snap = {
            "files": {
                "../../outside_store/keep.txt": {"sha256": "../../escaped", "bytes": 10, "lines": 1},
                "ok.py": {"sha256": "../seal", "bytes": 10, "lines": 1},
            }
        }
        loom._cache_snapshot_texts(loom.Thread(str(t)), evil_snap)
        self.assertFalse((t / ".loom" / "seal.txt").exists())
        self.assertFalse((t / "escaped.txt").exists())

        # 5. Symlinked run.log / run.log.1 (or directory run.log.1) is never rotated.
        ext_log = outside / "real.log"
        ext_log.write_text("x" * 2048, encoding="utf-8")
        (t / ".loom" / "run.log").symlink_to(ext_log)
        self.assertFalse(loom._rotate_run_log(loom.Thread(str(t)), 10, in_process=False))
        self.assertTrue(ext_log.is_file())
        (t / ".loom" / "run.log").unlink()

        real_log = t / ".loom" / "run.log"
        real_log.write_text("y" * 2048, encoding="utf-8")
        backup_path = t / ".loom" / "run.log.1"
        backup_target = outside / "backup_target.log"
        backup_target.write_text("precious-backup", encoding="utf-8")
        backup_path.symlink_to(backup_target)
        self.assertFalse(loom._rotate_run_log(loom.Thread(str(t)), 10, in_process=False))
        self.assertTrue(backup_path.is_symlink())
        self.assertEqual(backup_target.read_text(encoding="utf-8"), "precious-backup")
        backup_path.unlink()

        backup_path.mkdir()
        self.assertFalse(loom._rotate_run_log(loom.Thread(str(t)), 10, in_process=False))
        self.assertTrue(backup_path.is_dir())
        backup_path.rmdir()

    def test_discover_threads_blocks_symlink_loops_and_external_symlinks(self):
        ws = self.root / "ws_disc"
        ws.mkdir()
        t_in = self.make_thread("t_in", parent=ws)
        ext_parent = self.env_dir / "ext_ws"
        ext_parent.mkdir()
        t_ext = self.make_thread("t_ext", parent=ext_parent)
        (ws / "ext_link").symlink_to(t_ext)
        (t_in / "loop_self").symlink_to(".")

        found_ws = loom.discover_threads([str(ws)])
        self.assertEqual(found_ws, [t_in])
        found_in = loom.discover_threads([str(t_in)])
        self.assertEqual(found_in, [t_in])


class TestKernelCoreEdgeCases(LoomOpsTestBase):

    def test_partial_cycles_jsonl_chmod000_status_corrupt_lock_stop_isolation_and_zero_disk(self):
        ws = self.root / "ws_edge"
        ws.mkdir()
        t_ok = self.make_thread("t_ok", parent=ws)
        # Write a partial dict into cycles.jsonl (missing n/ts/note).
        loom.append_jsonl(t_ok / ".loom" / "cycles.jsonl", {"kind": "detail"})
        self.ok("threads", str(t_ok))
        self.ok("watch", "--once", str(t_ok))
        self.ok("brief", "--home", str(t_ok))
        self.ok("report", str(t_ok), "--json")

        # Corrupt non-UTF-8 run.lock never crashes running_info.
        (t_ok / ".loom" / "run.lock").write_bytes(b"\xff\xfe\x00")
        self.assertIsNone(loom.running_info(loom.Thread(str(t_ok))))

        # Zero-total disk never raises ZeroDivisionError.
        real_disk = self._probes[0]
        with mock.patch("shutil.disk_usage", return_value=mock.Mock(total=0, used=0, free=0)):
            self.assertEqual(real_disk(t_ok), (0, 0))

        # cmd_stop isolates a thread with symlinked .loom and still stops healthy sibling.
        t_broken = ws / "t_broken"
        t_broken.mkdir()
        (t_broken / "CHARTER.md").write_text("# Charter\n", encoding="utf-8")
        (t_broken / ".loom").symlink_to(self.env_dir)
        rc_stop, out_stop, _ = self.run_loom("stop", str(ws))
        self.assertEqual(rc_stop, 1, out_stop)
        self.assertTrue((t_ok / ".loom" / "STOP").is_file())

        # cmd_status and is_code_file tolerate chmod 000 subdirectories.
        if os.geteuid() != 0:
            secret_dir = t_ok / "unreadable_dir"
            secret_dir.mkdir()
            (secret_dir / "file.bin").write_bytes(b"abc")
            os.chmod(secret_dir, 0o000)
            try:
                self.ok("status", "--home", str(t_ok), "--json")
                self.assertIsInstance(loom.is_code_file(t_ok, Path("unreadable_dir/file.bin")), bool)
            finally:
                os.chmod(secret_dir, 0o700)


class TestTortureCoreAudit(LoomTestBase):

    def test_cleanup_code_bytes_increase_guard_and_exact_equal_boundary(self):
        t = self.make_thread(
            "t_cb_guard",
            config_text="[budget]\nfiles = 2\ndepth = 2\nstate_lines = 120\n"
                        "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t / "m0.py").write_text("a = 12345\n", encoding="utf-8")  # 10 bytes
        (t / "m1.py").write_text("b = 67890\n", encoding="utf-8")  # 10 bytes
        (t / "STATE.md").write_text(
            "# State\n\n## Big picture\nLine 1.\nLine 2.\nLine 3.\n\n"
            "## Next\nBaseline step.\n\n## Waiting on the researcher\nNothing.\n",
            encoding="utf-8",
        )
        self.ok("done", "--home", str(t), "principle", "Recorded 20-byte code baseline.")

        # 1. Exact boundary code_bytes == base while shortening STATE.md is accepted (kills > -> >= mutant).
        (t / "STATE.md").write_text(
            "# State\n\n## Big picture\nShort.\n\n## Next\nAfter state trim.\n\n"
            "## Waiting on the researcher\nNothing.\n",
            encoding="utf-8",
        )
        self.ok("done", "--home", str(t), "cleanup", "Trimmed STATE.md with equal code bytes.")

        # 2. Deleting m1.py (zero added files, file_count drops 2->1) while growing m0.py to 21 bytes
        # (base + 1) MUST be refused by the `code_bytes > base` guard.
        (t / "m1.py").unlink()
        (t / "m0.py").write_text("a = '123456789012345'\n", encoding="utf-8")  # 22 > 20 bytes
        code_grow, out_grow = self.run_loom(
            "done", "--home", str(t), "cleanup", "Deleted m1.py while bloating m0.py.",
        )
        self.assertEqual(code_grow, 1, out_grow)
        self.assertIn("Cleanup cannot increase code size", out_grow)

        # 3. Trimming m0.py back to exact 20 bytes (== base) while keeping m1.py deleted succeeds.
        (t / "m0.py").write_text("a = '1234567890123'\n", encoding="utf-8")  # 20 == 20 bytes
        self.ok("done", "--home", str(t), "cleanup", "Merged m1.py into m0.py at equal size.")

    def test_state_md_fences_crlf_bom_trailing_ws_empty_sections_and_120_line_boundary(self):
        t = self.make_thread("t_state_edge")

        # 1. Fenced code blocks (3-backtick, 4-backtick nested, tilde ~~~) + inline triple-backtick
        #    + UTF-8 BOM + Windows CRLF + title containing `## ` + trailing whitespace + no EOF newline.
        tricky = (
            "\ufeff# State — notes ## draft\r\n\r\n"
            "## Big picture   \t\r\n"
            "Inline ```python -c 'x'``` stays inline.\r\n"
            "````markdown\r\n"
            "```text\r\n"
            "## Next\r\n"
            "FAKE NEXT INSIDE 4-BACKTICK\r\n"
            "```\r\n"
            "## Waiting on the researcher\r\n"
            "FAKE ASK INSIDE 4-BACKTICK\r\n"
            "````\r\n"
            "Real summary after fence.\r\n\r\n"
            "## Next  \t\r\n"
            "Real next step.\r\n\r\n"
            "## Waiting on the researcher   \r\n"
            "Nothing.\r\n\r\n"
            "## Notes\r\n"
            "~~~markdown\r\n"
            "## Next\r\n"
            "HIJACKED TILDE NEXT\r\n"
            "## Waiting on the researcher\r\n"
            "HIJACKED TILDE ASK\r\n"
            "~~~"
        )
        parsed = loom.sections(tricky)
        self.assertIn("Real summary after fence.", parsed["big picture"])
        self.assertEqual(parsed["next"], "Real next step.")
        self.assertEqual(parsed["waiting on the researcher"], "Nothing.")

        (t / "STATE.md").write_bytes(tricky.encode("utf-8"))
        brief = self.ok("brief", "--home", str(t))
        self.assertNotIn("\r", brief)
        self.assertNotIn("### draft", brief)
        self.assertIn("```text\n## Next\nFAKE NEXT INSIDE 4-BACKTICK", brief)
        self.assertIn("~~~markdown\n## Next\nHIJACKED TILDE NEXT", brief)
        self.assertIn("### Next\nReal next step.", brief)

        ck_code, ck_out = self.run_loom("check", "--home", str(t), "--json")
        self.assertEqual(ck_code, 0, ck_out)
        self.assertTrue(json.loads(ck_out)["ok"])
        self.ok("done", "--home", str(t), "principle", "Closed cycle with fenced STATE.md headings.")

        # 1b. Inline triple backticks starting at col 0-3 must NOT open a fenced code block.
        col0_inline = (
            "# State\n\n## Big picture\n```python -c 'print(1)'```\n"
            "  ```inline indented```\n\n## Next\nReal next after col-0 inline backticks.\n\n"
            "## Waiting on the researcher\nNothing.\n"
        )
        col0_parsed = loom.sections(col0_inline)
        self.assertEqual(col0_parsed.get("next"), "Real next after col-0 inline backticks.")

        # 2. Empty sections are cleanly detected as blocking.
        (t / "STATE.md").write_text(
            "# State\n\n## Big picture\n\n## Next\n\n## Waiting on the researcher\n",
            encoding="utf-8",
        )
        emp_code, emp_out = self.run_loom("check", "--home", str(t), "--json")
        self.assertEqual(emp_code, 1, emp_out)
        emp_blocking = json.loads(emp_out)["blocking"]
        self.assertTrue(any("## Big picture" in msg for msg in emp_blocking))
        self.assertTrue(any("## Next" in msg for msg in emp_blocking))

        # 3. Exact 120-line budget boundary (LF, CRLF, no trailing newline pass; 121 fails).
        base = ["# State", "## Big picture", "Ok.", "## Next", "Step.", "## Waiting on the researcher", "Nothing."]
        for n_lines, sep, eof, expect_ok in (
            (120, "\n", "\n", True),
            (120, "\r\n", "\r\n", True),
            (120, "\n", "", True),
            (121, "\n", "\n", False),
        ):
            pad = [f"Line {i}" for i in range(n_lines - len(base))]
            raw = sep.join(base[:3] + pad + base[3:]) + eof
            (t / "STATE.md").write_bytes(raw.encode("utf-8"))
            rc, out = self.run_loom("check", "--home", str(t), "--json")
            data = json.loads(out)
            self.assertEqual(data["state_lines"], n_lines)
            self.assertEqual(rc == 0, expect_ok, f"n={n_lines} sep={sep!r} eof={eof!r}: {data}")

    def test_subdir_invocations_and_malformed_cleanup_disk_resilience(self):
        repo = self.root / "subdir_repo"
        repo.mkdir()
        for gargs in (
            ("init", "-q"),
            ("config", "user.name", "Tester"),
            ("config", "user.email", "tester@local"),
        ):
            subprocess.run(["git", "-C", str(repo), *gargs], check=True, capture_output=True)

        cfg = (
            "[budget]\nfiles = 12\ndepth = 3\nstate_lines = 120\n"
            "[cycle]\nauto_commit = true\n"
            'verify_cmd = "python3 -c \'import pathlib; assert pathlib.Path(\\"CHARTER.md\\").is_file()\'"\n'
            "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"
        )
        t = self.make_thread(repo / "t_sub", config_text=cfg)
        sub = t / "sub" / "deep"
        sub.mkdir(parents=True)
        (t / "base.py").write_text("x = 1\n", encoding="utf-8")
        self.set_state(t, next_step="Run from nested subdirectory.")

        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        r_brief_root = subprocess.run([sys.executable, str(LOOM_SCRIPT), "brief"], cwd=t, env=env, capture_output=True, text=True, check=True)
        r_brief_sub = subprocess.run([sys.executable, str(LOOM_SCRIPT), "brief"], cwd=sub, env=env, capture_output=True, text=True, check=True)
        self.assertEqual(r_brief_sub.stdout, r_brief_root.stdout)

        r_chk_root = subprocess.run([sys.executable, str(LOOM_SCRIPT), "check", "--verify", "--json"], cwd=t, env=env, capture_output=True, text=True, check=True)
        r_chk_sub = subprocess.run([sys.executable, str(LOOM_SCRIPT), "check", "--verify", "--json"], cwd=sub, env=env, capture_output=True, text=True, check=True)
        self.assertEqual(r_chk_sub.stdout, r_chk_root.stdout)
        self.assertTrue(json.loads(r_chk_sub.stdout)["verify"]["ok"])

        r_stat_sub = subprocess.run([sys.executable, str(LOOM_SCRIPT), "status", "--json"], cwd=sub, env=env, capture_output=True, text=True, check=True)
        self.assertEqual(Path(json.loads(r_stat_sub.stdout)["root"]).resolve(), t.resolve())

        r_done_sub = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "done", "principle", "Committed cycle from nested subdir."],
            cwd=sub, env=env, capture_output=True, text=True, check=True,
        )
        self.assertIn("[commit ", r_done_sub.stdout)
        self.assertEqual(loom.Thread(str(t)).seal(), "sealed")

        # Verify loom._run_git passes explicit cwd=str(cwd) so unlinked caller CWD never breaks git.
        with mock.patch("subprocess.run") as run_spy:
            loom._run_git("git", t, ["status"])
        self.assertEqual(run_spy.call_args.kwargs.get("cwd"), str(t))

        # Malformed cleanup `disk` types in cycles.jsonl must never trigger TypeError.
        t_mal = self.make_thread("t_mal_disk")
        loom.append_jsonl(t_mal / ".loom" / "cycles.jsonl", {"n": 1, "kind": "cleanup", "disk": "95", "note": None})
        loom.append_jsonl(t_mal / ".loom" / "cycles.jsonl", {"n": 2, "kind": "cleanup", "disk": None, "note": 123})
        self.ok("check", "--home", str(t_mal), "--json")
        self.ok("brief", "--home", str(t_mal))
        self.ok("threads", str(t_mal))
        w_out = self.ok("watch", str(t_mal), "--once", "--json")
        self.assertEqual(json.loads(w_out)["threads"][0]["summary"], "123")

    def test_hours_deadline_clamps_mid_cycle_timeout_and_stop_file_skips_fallback(self):
        # 1. --hours with --timeout 0 (unlimited) clamps invoke() and exits 0 without trying fallback.
        t1 = self.make_thread("t_hours_clamp")
        backup_flag = t1 / "scratch" / "backup_ran.txt"
        slow_script = self.env_dir / "slow_hours_agent.py"
        slow_script.write_text("import time; time.sleep(30)\n", encoding="utf-8")
        backup_script = self.env_dir / "backup_hours_agent.py"
        backup_script.write_text(
            f"import pathlib; pathlib.Path({str(backup_flag)!r}).write_text('ran', encoding='utf-8')\n",
            encoding="utf-8",
        )
        agents_file = self.env_dir / "hours_agents.toml"
        agents_file.write_text(
            f'[slow]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(slow_script))}]\n\n'
            f'[backup]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(backup_script))}]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)
        t0 = time.monotonic()
        rc, out = self.run_loom(
            "run", "--home", str(t1), "--agent", "slow,backup",
            "--gpu", "pool", "--gpu-pool", "0",
            "--timeout", "0", "--hours", "0.00012", "--max-cycles", "1", "--pause", "0",
        )
        elapsed = time.monotonic() - t0
        self.assertEqual(rc, 0, out)
        self.assertIn("hours are up.", out)
        self.assertLess(elapsed, 6.0)
        self.assertFalse(backup_flag.exists(), "fallback ran after --hours expired")
        lr = loom.load_last_run(loom.Thread(str(t1)))
        self.assertEqual(lr["exit_code"], 0)
        self.assertEqual(lr["attempts"], 0)
        self.assertEqual(lr["cycles_closed"], 0)
        self.assertIsNone(loom._pool.pool_status(Path(os.environ["LOOM_GPU_POOL_DIR"]), ["0"])["0"])

        # 2. --hours with a large explicit --timeout (1800s) is also strictly clamped.
        t2 = self.make_thread("t_hours_clamp_1800")
        t0 = time.monotonic()
        rc2, out2 = self.run_loom(
            "run", "--home", str(t2), "--agent", "slow,backup",
            "--timeout", "1800", "--hours", "0.00012", "--max-cycles", "1", "--pause", "0",
        )
        self.assertEqual(rc2, 0, out2)
        self.assertIn("hours are up.", out2)
        self.assertLess(time.monotonic() - t0, 6.0)
        self.assertFalse(backup_flag.exists())

        # 3. .loom/STOP written mid-attempt exits 0 cleanly without trying fallback or burning an attempt.
        t3 = self.make_thread("t_stop_mid")
        stop_trigger = self.env_dir / "stop_mid_agent.py"
        stop_trigger.write_text(
            "import pathlib, sys; pathlib.Path('.loom/STOP').write_text('stop\\n', encoding='utf-8'); sys.exit(1)\n",
            encoding="utf-8",
        )
        agents_file.write_text(
            f'[slow]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(slow_script))}]\n\n'
            f'[stopper]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(stop_trigger))}]\n\n'
            f'[backup]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(backup_script))}]\n',
            encoding="utf-8",
        )
        rc3, out3 = self.run_loom(
            "run", "--home", str(t3), "--agent", "stopper,backup",
            "--max-cycles", "1", "--pause", "0",
        )
        self.assertEqual(rc3, 0, out3)
        self.assertIn(".loom/STOP is present.", out3)
        self.assertFalse(backup_flag.exists(), "fallback ran after .loom/STOP appeared")
        self.assertEqual(loom.load_last_run(loom.Thread(str(t3)))["attempts"], 0)

        # 4. Single-spec runs (no fallback spec to mask post-attempt checks) must also exit 0 with attempts=0.
        t4 = self.make_thread("t_hours_single")
        rc4, out4 = self.run_loom(
            "run", "--home", str(t4), "--agent", "slow",
            "--timeout", "0", "--hours", "0.00012", "--max-cycles", "1", "--pause", "0",
        )
        self.assertEqual(rc4, 0, out4)
        self.assertIn("hours are up.", out4)
        self.assertEqual(loom.load_last_run(loom.Thread(str(t4)))["attempts"], 0)

        t5 = self.make_thread("t_stop_single")
        rc5, out5 = self.run_loom(
            "run", "--home", str(t5), "--agent", "stopper",
            "--max-cycles", "1", "--pause", "0",
        )
        self.assertEqual(rc5, 0, out5)
        self.assertIn(".loom/STOP is present.", out5)
        self.assertEqual(loom.load_last_run(loom.Thread(str(t5)))["attempts"], 0)

        # 5. Direct unit assertions on _effective_attempt_timeout (stop file, expired deadline, clamping).
        sf = t5 / ".loom" / "STOP"
        sf.write_text("stop\n", encoding="utf-8")
        self.assertEqual(loom._effective_attempt_timeout(10.0, sf, None), (None, "stop"))
        sf.unlink()
        self.assertEqual(loom._effective_attempt_timeout(10.0, sf, time.monotonic() - 1.0), (None, "hours"))
        eff_clamped, why_none = loom._effective_attempt_timeout(1800.0, sf, time.monotonic() + 5.0)
        self.assertIsNone(why_none)
        self.assertIsNotNone(eff_clamped)
        self.assertLessEqual(eff_clamped, 5.0)

    def test_sigterm_during_active_run_reaps_child_grandchild_and_releases_locks(self):
        t = self.make_thread("t_sigterm_reap")
        pids_file = t / "scratch" / "pids.json"
        sleeper = self.env_dir / "sigterm_tree_agent.py"
        sleeper.write_text(
            "import json, os, pathlib, signal, subprocess, sys, time\n"
            "grand = subprocess.Popen([\n"
            "    sys.executable, '-c',\n"
            "    'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)',\n"
            "])\n"
            f"pathlib.Path({str(pids_file)!r}).write_text(\n"
            "    json.dumps({'child': os.getpid(), 'grand': grand.pid}), encoding='utf-8'\n"
            ")\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        agents_file = self.env_dir / "sigterm_agents.toml"
        agents_file.write_text(
            f'[sleeper]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(sleeper))}]\n',
            encoding="utf-8",
        )
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "LOOM_AGENTS_FILE": str(agents_file)}
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        proc = subprocess.Popen(
            [
                sys.executable, str(LOOM_SCRIPT), "run", "--home", str(t),
                "--agent", "sleeper", "--gpu", "pool", "--gpu-pool", "0",
                "--max-cycles", "1", "--pause", "0",
            ],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        child_pid = grand_pid = None
        try:
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline and not pids_file.exists():
                time.sleep(0.04)
            self.assertTrue(pids_file.exists(), "agent subprocess never started")
            pids = json.loads(pids_file.read_text(encoding="utf-8"))
            child_pid, grand_pid = pids["child"], pids["grand"]

            # Confirm both ThreadLock and pooled GPU 0 are actively held before SIGTERM.
            self.assertIsNotNone(loom.running_info(loom.Thread(str(t))))
            self.assertIsNotNone(loom._pool.pool_status(pool_dir, ["0"])["0"])

            proc.send_signal(signal.SIGTERM)
            out, _ = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 0, out)
            self.assertIn("received SIGTERM", out)

            # Both child and SIGTERM-ignoring grandchild must already be reaped!
            for label, pid in (("child", child_pid), ("grandchild", grand_pid)):
                with self.assertRaises(ProcessLookupError, msg=f"{label} pid {pid} survived SIGTERM"):
                    os.kill(pid, 0)

            # Both ThreadLock and pooled GPU lease must be released cleanly.
            self.assertIsNone(loom.running_info(loom.Thread(str(t))))
            self.assertIsNone(loom._pool.pool_status(pool_dir, ["0"])["0"])
            lr = loom.load_last_run(loom.Thread(str(t)))
            self.assertEqual(lr["exit_code"], 0)
            self.assertIn("SIGTERM", lr["reason"])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            for pid in (child_pid, grand_pid):
                if pid:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass

    def test_binary_and_non_utf8_snapshot_cache_and_diff_safety(self):
        t = self.make_thread("t_bin_snap")
        (t / "weights.pt").write_bytes(b"\x80\x02PK\x03\x04\x00\x00\xff\xfe")
        (t / "arr.npy").write_bytes(b"\x93NUMPY\x01\x00\x00\x00data\xff")
        (t / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        (t / "bad_utf8.py").write_bytes(b"\xff\xfe\x80\x81\n\xfe\xff\x90\n\xab\xcd\n")
        (t / "rawblob").write_bytes(b"\x80\x81\x82\n\x83\x84\x85\n")
        # Binary file with >4096 ASCII bytes before first NUL byte must NOT be treated as text or cached.
        (t / "late_nul.bin").write_bytes(b"HEADER LINE\n" * 350 + b"\x00\x00\x00\x00BINARY\x00")
        (t / "good.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
        self.set_state(t, next_step="Inspect binary safety.")

        self.ok("check", "--home", str(t))
        self.ok("done", "--home", str(t), "principle", "Added binary artifacts alongside good.py.")

        snap = loom.load_snapshot(loom.Thread(str(t)))
        cache_dir = t / ".loom" / "snapshot_cache"
        for fname in ("weights.pt", "arr.npy", "img.png", "bad_utf8.py", "rawblob", "late_nul.bin"):
            meta = snap["files"][fname]
            self.assertIsNone(meta["lines"], f"{fname} should have lines=None")
            self.assertFalse((cache_dir / f"{meta['sha256']}.txt").exists(), f"{fname} polluted snapshot_cache")
        self.assertEqual(snap["files"]["good.py"]["lines"], 2)
        self.assertTrue((cache_dir / f"{snap['files']['good.py']['sha256']}.txt").is_file())
        thread_obj = loom.Thread(str(t))
        self.assertIsNone(
            loom._read_small_verified_text(thread_obj, "late_nul.bin", snap["files"]["late_nul.bin"]["sha256"])
        )
        self.assertEqual(
            loom._read_small_verified_text(thread_obj, "good.py", snap["files"]["good.py"]["sha256"]),
            "a = 1\nb = 2\n",
        )

        c1 = loom.Thread(str(t)).cycles()[-1]
        self.assertEqual(c1["diff"]["added"], 7)
        self.assertEqual(c1["diff"]["lines_added"], 2)
        self.assertEqual(c1["diff"]["loc_delta"], 2)

        # Modifying binary files and text file together stays crash-free with exact diff metrics.
        (t / "late_nul.bin").write_bytes(b"HEADER LINE\n" * 360 + b"\x00BINARY2\x00")
        (t / "bad_utf8.py").write_bytes(b"\xff\xfe\x99\n")
        (t / "good.py").write_text("a = 1\nb = 3\nc = 4\n", encoding="utf-8")
        self.set_state(t, next_step="Modify binary and text.")
        self.ok("done", "--home", str(t), "detail", "Updated binary blobs and added one text line.")
        c2 = loom.Thread(str(t)).cycles()[-1]
        self.assertEqual(c2["diff"]["modified"], 3)
        self.assertEqual(c2["diff"]["lines_added"], 2)
        self.assertEqual(c2["diff"]["lines_deleted"], 1)
        self.assertEqual(c2["diff"]["loc_delta"], 1)
        self.assertEqual(len(list(cache_dir.glob("*.txt"))), 1)

    def test_all_genuine_cleanup_forms_verify_retry_and_done_lock_race(self):
        # 1. All 4 genuine cleanup forms succeed; fake zero-reduction cleanup is refused.
        t = self.make_thread("t_clean_all")
        (t / "a.py").write_text("x = 12345\n", encoding="utf-8")
        (t / "b.py").write_text("y = 67890\n", encoding="utf-8")
        (t / "del_me.py").write_text("z = 1\n", encoding="utf-8")
        (t / "scratch" / "temp.bin").write_bytes(b"0" * 4096)
        (t / "STATE.md").write_text(
            STATE_TPL.format(big="Line 1.\nLine 2.\nLine 3.\nLine 4.", next="Cleanup step.", asks="Nothing."),
            encoding="utf-8",
        )
        self.ok("done", "--home", str(t), "principle", "Created baseline files and scratch data.")

        # (a) Deleting a file
        (t / "del_me.py").unlink()
        self.ok("done", "--home", str(t), "cleanup", "Deleted redundant del_me.py file.")

        # (b) Merging 2 code files into 1 with identical code_bytes and fewer files
        (t / "b.py").unlink()
        (t / "a.py").write_text("x = 12345\ny = 67890\n", encoding="utf-8")
        self.ok("done", "--home", str(t), "cleanup", "Merged b.py into a.py at equal bytes.")

        # (c) Shortening STATE.md with identical code files/bytes
        (t / "STATE.md").write_text(
            STATE_TPL.format(big="Short summary.", next="After state trim.", asks="Nothing."),
            encoding="utf-8",
        )
        self.ok("done", "--home", str(t), "cleanup", "Shortened STATE.md to fewer lines.")

        # (d) Freeing scratch/ bytes with identical counted files/bytes
        (t / "scratch" / "temp.bin").unlink()
        self.ok("done", "--home", str(t), "cleanup", "Freed temporary scratch binary artifact.")

        # (e) Fake zero-reduction cleanup MUST be refused
        rc_fake, out_fake = self.run_loom("done", "--home", str(t), "cleanup", "Claimed cleanup with zero reduction.")
        self.assertEqual(rc_fake, 1, out_fake)
        self.assertIn("measurably reduce something", out_fake)

        # 2. verify_cmd failure -> fix -> retry finished keeps snapshot, STATE.md, and cycles consistent.
        t_v = self.make_thread(
            "t_verify_retry",
            config_text=self.limits + '[cycle]\nverify_cmd = "python3 -c \'import app; assert app.OK\'"\n',
        )
        (t_v / "app.py").write_text("OK = False\n", encoding="utf-8")
        self.set_state(t_v, next_step="Fix app.")
        self.ok("done", "--home", str(t_v), "principle", "Created initial failing app module.")
        snap_before = (t_v / ".loom" / "snapshot.json").read_text(encoding="utf-8")

        (t_v / "app.py").write_text("OK = False  # broken\n", encoding="utf-8")
        (t_v / "STATE.md").write_text(
            STATE_TPL.format(big="Attempted finish.", next="None.", asks="Nothing."),
            encoding="utf-8",
        )
        state_before = (t_v / "STATE.md").read_text(encoding="utf-8")
        rc_fail, out_fail = self.run_loom("done", "--home", str(t_v), "finished", "Tried finishing before fix.")
        self.assertEqual(rc_fail, 1, out_fail)
        self.assertIn("verify_cmd failed", out_fail)
        self.assertEqual((t_v / ".loom" / "snapshot.json").read_text(encoding="utf-8"), snap_before)
        self.assertEqual((t_v / "STATE.md").read_text(encoding="utf-8"), state_before)
        self.assertEqual(len(loom.Thread(str(t_v)).cycles()), 1)

        (t_v / "app.py").write_text("OK = True\n", encoding="utf-8")
        self.ok("done", "--home", str(t_v), "finished", "Fixed app.py and passed verification gate.")
        cyc_v = loom.Thread(str(t_v)).cycles()
        self.assertEqual(len(cyc_v), 2)
        self.assertEqual(cyc_v[-1]["kind"], "finished")
        self.assertTrue(cyc_v[-1]["verified"])
        self.assertEqual(cyc_v[-1]["diff"]["modified"], 1)

        # 3. Concurrent `loom done principle` processes serialize under done.lock so duplicate Next is refused.
        t_race = self.make_thread("t_done_principle_race")
        (t_race / "m.py").write_text("x = 1\n", encoding="utf-8")
        self.set_state(t_race, next_step="Unique next step for race.")
        barrier = threading.Barrier(2)
        outcomes: list[tuple[int, str]] = []

        def _racer(idx: int) -> None:
            barrier.wait()
            proc = subprocess.run(
                [sys.executable, str(LOOM_SCRIPT), "done", "--home", str(t_race),
                 "principle", f"Concurrent principle close attempt {idx}."],
                capture_output=True, text=True, timeout=15,
            )
            outcomes.append((proc.returncode, proc.stdout + proc.stderr))

        workers = [threading.Thread(target=_racer, args=(i,)) for i in range(2)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=20)
        self.assertEqual(sorted(rc for rc, _ in outcomes), [0, 1], outcomes)
        refused_out = next(out for rc, out in outcomes if rc == 1)
        self.assertIn("same as before this cycle", refused_out)
        self.assertEqual(len(loom.Thread(str(t_race)).cycles()), 1)


class TestV126InitSealConfigHardening(LoomTestBase):
    def test_init_seal_and_check_refuse_symlinked_or_nonregular_core_files(self):
        ext = self.root / "ext_targets"
        ext.mkdir()
        (ext / "CHARTER.md").write_text(
            "# Charter\n\n## Goal\nG.\n\n## Question\nQ?\n\n## Done when\nD.\n\n## Not doing\nN.\n",
            encoding="utf-8",
        )
        (ext / "loom.toml").write_text(self.limits, encoding="utf-8")
        (ext / "STATE.md").write_text(
            STATE_TPL.format(big="External state.", next="External next.", asks="Nothing."),
            encoding="utf-8",
        )

        # 1. `loom init` refuses symlinked or directory CHARTER.md / loom.toml / STATE.md.
        for name in ("CHARTER.md", "loom.toml", "STATE.md"):
            d_sym = self.root / f"init_sym_{name.replace('.', '_')}"
            d_sym.mkdir()
            (d_sym / name).symlink_to(ext / name)
            rc, out = self.run_loom("init", str(d_sym))
            self.assertEqual(rc, 2, f"init should refuse symlinked {name}: {out}")
            self.assertIn("symlink", out)

            d_dir = self.root / f"init_dir_{name.replace('.', '_')}"
            d_dir.mkdir()
            (d_dir / name).mkdir()
            rc_d, out_d = self.run_loom("init", str(d_dir))
            self.assertEqual(rc_d, 2, f"init should refuse directory {name}: {out_d}")
            self.assertIn("regular file", out_d)

        # 2. `loom seal` refuses symlinked CHARTER.md, loom.toml, or STATE.md (including dangling).
        for name in ("CHARTER.md", "loom.toml", "STATE.md"):
            t = self.make_thread(f"seal_sym_{name.replace('.', '_')}", seal=False)
            (t / name).unlink()
            (t / name).symlink_to(ext / name)
            rc, out = self.run_loom("seal", "--home", str(t))
            self.assertEqual(rc, 2, f"seal should refuse symlinked {name}: {out}")
            self.assertIn("symlink", out)
            self.assertFalse((t / ".loom" / "seal.json").exists())

            # Dangling symlink also refused cleanly.
            (t / name).unlink()
            (t / name).symlink_to(ext / f"missing_{name}")
            rc_dang, out_dang = self.run_loom("seal", "--home", str(t))
            self.assertEqual(rc_dang, 2, f"seal should refuse dangling symlink {name}: {out_dang}")
            self.assertIn("symlink", out_dang)

        # 2b. `loom seal` refuses non-regular (directory / FIFO) STATE.md and loom.toml cleanly.
        for name in ("STATE.md", "loom.toml"):
            t_dir = self.make_thread(f"seal_dir_{name.replace('.', '_')}", seal=False)
            (t_dir / name).unlink()
            (t_dir / name).mkdir()
            rc_sd, out_sd = self.run_loom("seal", "--home", str(t_dir))
            self.assertEqual(rc_sd, 2, f"seal should refuse directory {name}: {out_sd}")
            self.assertIn("regular file", out_sd)
            self.assertFalse((t_dir / ".loom" / "seal.json").exists())

        t_fifo = self.make_thread("seal_fifo_state", seal=False)
        (t_fifo / "STATE.md").unlink()
        os.mkfifo(t_fifo / "STATE.md")
        rc_sf, out_sf = self.run_loom("seal", "--home", str(t_fifo))
        self.assertEqual(rc_sf, 2, f"seal should refuse FIFO STATE.md: {out_sf}")
        self.assertIn("regular file", out_sf)
        self.assertFalse((t_fifo / ".loom" / "seal.json").exists())

        # 2c. `CMakeLists.txt` is treated as a code file by `is_code_file` and blocked on `loom done stepback`.
        t_cm = self.make_thread(
            "stepback_cmake",
            config_text="[cycle]\nstep_back_every = 2\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t_cm / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\n", encoding="utf-8")
        self.assertTrue(loom.is_code_file(t_cm, Path("CMakeLists.txt")))
        self.set_state(t_cm, next_step="Step back next.")
        self.ok("done", "--home", str(t_cm), "principle", "Added CMakeLists.txt build definition.")
        (t_cm / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.25)\n", encoding="utf-8")
        self.set_state(t_cm, next_step="After stepback attempt.")
        rc_cm, out_cm = self.run_loom("done", "--home", str(t_cm), "stepback", "Tried editing CMakeLists during stepback.")
        self.assertEqual(rc_cm, 1, out_cm)
        self.assertIn("CMakeLists.txt", out_cm)

        # 3. `loom check` refuses symlinked CHARTER.md / loom.toml (exit 2) and blocks symlinked STATE.md (exit 1);
        #    `Thread.text()` never leaks symlinked STATE.md content into `brief`, `threads`, or `watch`.
        (ext / "STATE.md").write_text(
            STATE_TPL.format(big="LEAKED_BIG", next="LEAKED_NEXT", asks="LEAKED_ASK"),
            encoding="utf-8",
        )
        t_chk = self.make_thread("check_sym_state")
        (t_chk / "STATE.md").unlink()
        (t_chk / "STATE.md").symlink_to(ext / "STATE.md")
        self.assertEqual(loom.Thread(str(t_chk)).text("STATE.md"), "")
        rc_st, out_st = self.run_loom("check", "--home", str(t_chk))
        self.assertEqual(rc_st, 1, out_st)
        self.assertIn("STATE.md must be a regular file, not a symlink", out_st)
        for cmd_args in (
            ("brief", "--home", str(t_chk)),
            ("threads", str(t_chk)),
            ("watch", str(t_chk), "--once"),
        ):
            _, leaked_out = self.run_loom(*cmd_args)
            for secret in ("LEAKED_BIG", "LEAKED_NEXT", "LEAKED_ASK"):
                self.assertNotIn(secret, leaked_out, f"{cmd_args} leaked symlinked STATE.md")
        rc_done, out_done = self.run_loom("done", "--home", str(t_chk), "principle", "Attempt close with symlinked state.")
        self.assertEqual(rc_done, 1, out_done)
        self.assertIn("not a symlink", out_done)

        # 4. `loom up` skips already-running threads BEFORE inspecting `seal.json`.
        t_running = self.make_thread("up_running_corrupt_seal")
        (t_running / ".loom" / "seal.json").write_text("{corrupt", encoding="utf-8")
        lock = loom.ThreadLock(loom.Thread(str(t_running)))
        lock.acquire({"pid": os.getpid(), "agent": "claude", "state": "running", "cycle": 1})
        try:
            rc_up, out_up = self.run_loom("up", str(t_running), "--dry-run", "--agent", "claude")
            self.assertEqual(rc_up, 0, out_up)
            self.assertIn("already running", out_up)
            self.assertIn("skipped 1, failed 0", out_up)
        finally:
            lock.release()

        t_chk_cfg = self.make_thread("check_sym_toml")
        (t_chk_cfg / "loom.toml").unlink()
        (t_chk_cfg / "loom.toml").symlink_to(ext / "loom.toml")
        rc_cfg, out_cfg = self.run_loom("check", "--home", str(t_chk_cfg))
        self.assertEqual(rc_cfg, 2, out_cfg)
        self.assertIn("loom.toml must be a regular file, not a symlink", out_cfg)

    def test_validate_config_numeric_bool_nan_inf_and_disk_bounds(self):
        t = self.make_thread("t_cfg_bounds", seal=False)
        invalid_configs = [
            "[budget]\nfiles = 0\n",
            "[budget]\nfiles = -3\n",
            "[budget]\nfiles = true\n",
            "[budget]\ndepth = -1\n",
            "[budget]\ndepth = false\n",
            "[budget]\nstate_lines = 0\n",
            "[budget]\nstate_lines = -5\n",
            "[budget]\nstate_lines = 9\n",
            "[budget]\nstate_lines = true\n",
            "[cycle]\nstep_back_every = 0\n",
            "[cycle]\nstep_back_every = -2\n",
            "[cycle]\nstep_back_every = 1\n",
            "[cycle]\nstep_back_every = true\n",
            "[cycle]\ndetail_streak = 0\n",
            "[cycle]\ndetail_streak = -1\n",
            "[cycle]\ndetail_streak = true\n",
            "[cycle]\ntimeout_seconds = -1\n",
            "[cycle]\ntimeout_seconds = nan\n",
            "[cycle]\ntimeout_seconds = inf\n",
            "[cycle]\ntimeout_seconds = -inf\n",
            "[cycle]\ntimeout_seconds = true\n",
            "[cycle]\nverify_timeout_seconds = -0.5\n",
            "[cycle]\nverify_timeout_seconds = nan\n",
            "[cycle]\nverify_timeout_seconds = inf\n",
            "[cycle]\nverify_timeout_seconds = false\n",
            '[cycle]\nverify_cmd = "echo hi\\u0000bad"\n',
            '[cycle]\nverify_cmd = ["echo", "a\\u0000b"]\n',
            "[resources]\ndisk_clean_at = 0\n",
            "[resources]\ndisk_clean_at = -10\n",
            "[resources]\ndisk_clean_at = 102\n",
            "[resources]\ndisk_clean_at = true\n",
            "[resources]\ndisk_stop_at = 0\n",
            "[resources]\ndisk_stop_at = 102\n",
            "[resources]\ndisk_stop_at = 500\n",
            "[resources]\ndisk_stop_at = false\n",
            "[resources]\ndisk_clean_at = 95\ndisk_stop_at = 80\n",
            "[resources]\nthread_gb = -0.1\n",
            "[resources]\nthread_gb = nan\n",
            "[resources]\nthread_gb = inf\n",
            "[resources]\nthread_gb = true\n",
            "[resources]\nlog_max_mb = -1\n",
            "[resources]\nlog_max_mb = nan\n",
            "[resources]\nlog_max_mb = inf\n",
            "[resources]\nlog_max_mb = false\n",
            "[resources]\ngpu_wait_seconds = -1\n",
            "[resources]\ngpu_wait_seconds = nan\n",
            "[resources]\ngpu_wait_seconds = inf\n",
            "[resources]\ngpu_wait_seconds = true\n",
        ]
        for cfg in invalid_configs:
            with self.subTest(cfg=cfg):
                (t / "loom.toml").write_text(cfg, encoding="utf-8")
                rc, out = self.run_loom("seal", "--home", str(t))
                self.assertEqual(rc, 2, f"expected seal exit 2 for {cfg!r}, got {rc}: {out}")

        # Boundary valid values (including 100 and 101 sentinel) seal cleanly.
        for valid_cfg in (
            "[budget]\nfiles = 1\ndepth = 0\nstate_lines = 10\n"
            "[cycle]\nstep_back_every = 2\ndetail_streak = 1\ntimeout_seconds = 0\nverify_timeout_seconds = 0\n"
            "[resources]\ndisk_clean_at = 1\ndisk_stop_at = 100\nthread_gb = 0\nlog_max_mb = 0\ngpu_wait_seconds = 0\n",
            "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        ):
            (t / "loom.toml").write_text(valid_cfg, encoding="utf-8")
            self.ok("seal", "--home", str(t))


class TestStopSymlinkAndConfigAgentsHardening(LoomOpsTestBase):
    def test_stop_file_and_run_log_symlink_containment_and_agents_config(self):
        ws = self.root / "ws_stop_sec"
        ws.mkdir()
        t_bad = self.make_thread("ws_stop_sec/a_bad")
        t_ok = self.make_thread("ws_stop_sec/b_ok")
        outside = self.env_dir / "outside_stop_target.txt"
        outside.write_text("UNTOUCHED\n", encoding="utf-8")

        # 1. Symlinked .loom/STOP -> external file: refused by stop (with portfolio isolation), run, and doctor.
        bad_stop = t_bad / ".loom" / "STOP"
        bad_stop.symlink_to(outside)
        rc_s, out_s, _ = self.run_loom("stop", str(ws))
        self.assertEqual(rc_s, 1, out_s)
        self.assertIn("must not be a symlink", out_s)
        self.assertTrue((t_ok / ".loom" / "STOP").is_file())
        self.assertTrue(bad_stop.is_symlink())
        self.assertEqual(outside.read_text(encoding="utf-8"), "UNTOUCHED\n")

        rc_r, _out_r, err_r = self.run_loom("run", "--home", str(t_bad), "--max-cycles", "1", "--", "true")
        self.assertEqual(rc_r, 2, err_r)
        self.assertIn("must not be a symlink", err_r)
        rc_dr, _out_dr, err_dr = self.run_loom("run", "--home", str(t_bad), "--dry-run", "--", "true")
        self.assertEqual(rc_dr, 2, err_dr)
        self.assertIn("must not be a symlink", err_dr)
        rc_bg_s, _out_bg_s, err_bg_s = self.run_loom("run", "--home", str(t_bad), "--bg", "--", "true")
        self.assertEqual(rc_bg_s, 2, err_bg_s)
        self.assertIn("must not be a symlink", err_bg_s)
        self.assertFalse((t_bad / ".loom" / "run.log").exists())
        self.assertTrue(bad_stop.is_symlink())
        self.assertEqual(outside.read_text(encoding="utf-8"), "UNTOUCHED\n")

        # Symlinked .loom/STOP must NOT bypass hooks.handle_stop (only regular .loom/STOP allows stop).
        (t_bad / "new_code.py").write_text("x = 1\n", encoding="utf-8")
        stop_rc_sym, stop_out_sym = loom._hooks.handle_stop({"cwd": str(t_bad)}, client="claude")
        self.assertEqual(stop_rc_sym, 0)
        self.assertIn("block", stop_out_sym)
        bad_stop.unlink()
        bad_stop.write_text("real stop\n", encoding="utf-8")
        stop_rc_reg, stop_out_reg = loom._hooks.handle_stop({"cwd": str(t_bad)}, client="claude")
        self.assertEqual(stop_rc_reg, 0)
        self.assertEqual(stop_out_reg, "")
        bad_stop.unlink()
        (t_bad / "new_code.py").unlink()
        bad_stop.symlink_to(outside)

        rc_d, jdoc, _ = self.run_loom("doctor", str(t_bad), "--json")
        self.assertEqual(rc_d, 1, jdoc)
        self.assertEqual({c["name"]: c for c in json.loads(jdoc)["checks"]}["thread_lock"]["status"], "fail")
        bad_stop.unlink()

        # 2. Broken symlink and directory at .loom/STOP both fail closed in stop, run, and doctor.
        for kind, maker in (
            ("broken_symlink", lambda p: p.symlink_to(self.env_dir / "missing_outside")),
            ("dir", lambda p: p.mkdir()),
        ):
            with self.subTest(kind=kind):
                maker(bad_stop)
                rc1, out1, _ = self.run_loom("stop", str(t_bad))
                self.assertEqual(rc1, 1, out1)
                rc2, _, err2 = self.run_loom("run", "--home", str(t_bad), "--max-cycles", "1", "--", "true")
                self.assertEqual(rc2, 2, err2)
                rc3, j3, _ = self.run_loom("doctor", str(t_bad), "--json")
                self.assertEqual(rc3, 1, j3)
                self.assertEqual({c["name"]: c for c in json.loads(j3)["checks"]}["thread_lock"]["status"], "fail")
                if bad_stop.is_dir() and not bad_stop.is_symlink():
                    bad_stop.rmdir()
                else:
                    bad_stop.unlink()

        # 3. _clear_stale_stop refuses symlink swap without unlinking or touching target.
        bad_stop.symlink_to(outside)
        st_ext = outside.stat()
        with self.assertRaises(loom.LoomError):
            loom._clear_stale_stop(bad_stop, (st_ext.st_dev, st_ext.st_ino, st_ext.st_mtime_ns))
        self.assertTrue(bad_stop.is_symlink())
        self.assertEqual(outside.read_text(encoding="utf-8"), "UNTOUCHED\n")
        bad_stop.unlink()

        # 4. Symlinked, FIFO, and directory .loom/run.log all refuse `loom run --bg` cleanly without hanging.
        ext_log = self.env_dir / "outside_run.log"
        ext_log.write_text("LOG_SAFE\n", encoding="utf-8")
        bad_log = t_bad / ".loom" / "run.log"
        for kind, maker, expected in (
            ("symlink", lambda p: p.symlink_to(ext_log), "must not be a symlink"),
            ("fifo", lambda p: os.mkfifo(p), "must be a regular file"),
            ("dir", lambda p: p.mkdir(), "must be a regular file"),
        ):
            with self.subTest(run_log=kind):
                maker(bad_log)
                t0 = time.monotonic()
                rc_bg, _, err_bg = self.run_loom("run", "--home", str(t_bad), "--bg", "--max-cycles", "1", "--", "true")
                self.assertEqual(rc_bg, 2, err_bg)
                self.assertIn(expected, err_bg)
                self.assertLess(time.monotonic() - t0, 2.0)
                if bad_log.is_dir() and not bad_log.is_symlink():
                    bad_log.rmdir()
                else:
                    bad_log.unlink()
        self.assertEqual(ext_log.read_text(encoding="utf-8"), "LOG_SAFE\n")

        # 5. loom.toml [agents] rejects empty strings, NUL, empty lists, and non-string list entries on seal;
        #    non-bool cycle.auto_commit is rejected on seal; directory loom.toml fails Thread.config() and `loom check`.
        for bad_cfg in (
            self.limits + '[agents]\nwork = ""\n',
            self.limits + '[agents]\nwork = "   "\n',
            self.limits + '[agents]\nwork = "a\\u0000b"\n',
            self.limits + "[agents]\nwork = []\n",
            self.limits + '[agents]\nwork = ["claude", 123]\n',
            self.limits + '[cycle]\nauto_commit = "false"\n',
            self.limits + "[cycle]\nauto_commit = 1\n",
        ):
            (t_bad / "loom.toml").write_text(bad_cfg, encoding="utf-8")
            rc_c, _, err_c = self.run_loom("seal", "--home", str(t_bad))
            self.assertEqual(rc_c, 2, f"{bad_cfg!r}: {err_c}")

        # 6. Directory loom.toml raises LoomError directly in Thread.config() and `loom check` (never silent defaults).
        t_cfg_dir = self.make_thread("t_cfg_dir")
        (t_cfg_dir / "loom.toml").unlink()
        (t_cfg_dir / "loom.toml").mkdir()
        with self.assertRaises(loom.LoomError):
            loom.Thread(str(t_cfg_dir)).config()
        rc_chk, _, err_chk = self.run_loom("check", "--home", str(t_cfg_dir))
        self.assertEqual(rc_chk, 2, err_chk)
        self.assertIn("regular file", err_chk)

        # 7. _clear_stale_stop preserves a concurrently replaced regular .loom/STOP (mismatched inode/mtime).
        t_stale = self.make_thread("t_stale_preserve")
        stop_p = t_stale / ".loom" / "STOP"
        loom.atomic_write(stop_p, "old stop\n")
        st_old = os.lstat(stop_p)
        stale_sig = (st_old.st_dev, st_old.st_ino, st_old.st_mtime_ns)
        loom.atomic_write(stop_p, "fresh stop\n")
        st_new = os.lstat(stop_p)
        # Ensure distinct sig even on coarse-mtime filesystems if inode was reused.
        distinct_sig = stale_sig if (st_new.st_dev, st_new.st_ino, st_new.st_mtime_ns) != stale_sig else (
            st_new.st_dev, st_new.st_ino, st_new.st_mtime_ns - 1,
        )
        loom._clear_stale_stop(stop_p, distinct_sig)
        self.assertTrue(stop_p.is_file())
        self.assertEqual(stop_p.read_text(encoding="utf-8"), "fresh stop\n")
        loom._clear_stale_stop(stop_p, (st_new.st_dev, st_new.st_ino, st_new.st_mtime_ns))
        self.assertFalse(stop_p.exists())


class TestV128CoreSurfaceHardening(LoomOpsTestBase):
    def test_status_threads_init_brief_check_symlink_fifo_and_nonregular_hardening(self):
        # 1. `loom status` refuses regular-file/FIFO --home and never swallows symlink/FIFO CHARTER.md or .loom.
        plain_file = self.root / "not_a_dir.txt"
        plain_file.write_text("hi\n", encoding="utf-8")
        rc_sf, _, err_sf = self.run_loom("status", "--home", str(plain_file))
        self.assertEqual(rc_sf, 2, err_sf)
        self.assertIn("not a directory", err_sf)

        t_fifo_ch = self.make_thread("t_status_fifo_ch")
        (t_fifo_ch / "CHARTER.md").unlink()
        os.mkfifo(t_fifo_ch / "CHARTER.md")
        rc_sch, _, err_sch = self.run_loom("status", "--home", str(t_fifo_ch))
        self.assertEqual(rc_sch, 2, err_sch)
        self.assertIn("regular file", err_sch)

        t_dang_ch = self.make_thread("t_status_dang_ch")
        (t_dang_ch / "CHARTER.md").unlink()
        (t_dang_ch / "CHARTER.md").symlink_to(self.env_dir / "missing_ch.md")
        rc_sd, _, err_sd = self.run_loom("status", "--home", str(t_dang_ch))
        self.assertEqual(rc_sd, 2, err_sd)
        self.assertIn("symlink", err_sd)

        t_file_store = self.make_thread("t_file_store")
        shutil.rmtree(t_file_store / ".loom")
        (t_file_store / ".loom").write_text("not a dir\n", encoding="utf-8")
        rc_st, _, err_st = self.run_loom("status", "--home", str(t_file_store))
        self.assertEqual(rc_st, 2, err_st)
        self.assertIn("directory", err_st)

        # 2. `loom init` refuses symlinked root (valid & dangling) and stays atomic if STATE.md is a FIFO.
        outside_init = self.env_dir / "outside_init_dir"
        outside_init.mkdir()
        link_init = self.root / "init_link_dir"
        link_init.symlink_to(outside_init)
        rc_li, _, err_li = self.run_loom("init", str(link_init))
        self.assertEqual(rc_li, 2, err_li)
        self.assertIn("symlink", err_li)
        self.assertFalse((outside_init / "CHARTER.md").exists())

        dang_init = self.root / "init_dang_link"
        dang_target = self.env_dir / "never_create_me"
        dang_init.symlink_to(dang_target)
        rc_di, _, err_di = self.run_loom("init", str(dang_init))
        self.assertEqual(rc_di, 2, err_di)
        self.assertIn("symlink", err_di)
        self.assertFalse(dang_target.exists())

        atomic_dir = self.root / "init_atomic_fifo"
        atomic_dir.mkdir()
        os.mkfifo(atomic_dir / "STATE.md")
        rc_ai, _, err_ai = self.run_loom("init", str(atomic_dir))
        self.assertEqual(rc_ai, 2, err_ai)
        self.assertIn("regular file", err_ai)
        self.assertFalse((atomic_dir / "CHARTER.md").exists())
        self.assertFalse((atomic_dir / "loom.toml").exists())
        self.assertFalse((atomic_dir / ".loom").exists())

        # 3. `loom check` & `loom brief` distinguish FIFO/dir STATE.md without blocking, and refuse
        #    symlinked/FIFO seal.json, snapshot.json, cycles.jsonl, and NUL-byte text files.
        t_chk = self.make_thread("t_chk_v128")
        (t_chk / "STATE.md").unlink()
        os.mkfifo(t_chk / "STATE.md")
        t0 = time.monotonic()
        rc_c, out_c, err_c = self.run_loom("check", "--home", str(t_chk))
        self.assertEqual(rc_c, 1, out_c + err_c)
        self.assertIn("STATE.md must be a regular file.", out_c)
        self.assertLess(time.monotonic() - t0, 2.0)

        t1 = time.monotonic()
        brief_out = self.ok("brief", "--home", str(t_chk))
        self.assertLess(time.monotonic() - t1, 2.0)
        self.assertIn("STATE.md must be a regular file.", brief_out)
        (t_chk / "STATE.md").unlink()
        self.set_state(t_chk, big="Ok.", next_step="Next.", asks="Nothing.")

        # Symlinked / FIFO seal.json & snapshot.json refused cleanly; symlinked / FIFO last_run.json safely ignored.
        ext_json = self.env_dir / "ext_fake.json"
        ext_json.write_text('{"sha": "00", "files": {}, "exit_code": 99}\n', encoding="utf-8")
        for store_file in ("seal.json", "snapshot.json"):
            sp = t_chk / ".loom" / store_file
            orig = sp.read_bytes()
            for kind, maker, expected in (
                ("symlink", lambda p: p.symlink_to(ext_json), "symlink"),
                ("fifo", lambda p: os.mkfifo(p), "regular file"),
            ):
                sp.unlink(missing_ok=True)
                maker(sp)
                with self.assertRaises(loom.LoomError) as cm:
                    if store_file == "seal.json":
                        loom.Thread(str(t_chk)).seal()
                    else:
                        loom.load_snapshot(loom.Thread(str(t_chk)))
                self.assertIn(expected, str(cm.exception))
                sp.unlink()
            sp.write_bytes(orig)

        lr = t_chk / ".loom" / "last_run.json"
        lr.symlink_to(ext_json)
        self.assertIsNone(loom.load_last_run(loom.Thread(str(t_chk))))
        lr.unlink()
        os.mkfifo(lr)
        self.assertIsNone(loom.load_last_run(loom.Thread(str(t_chk))))
        lr.unlink()

        # append_jsonl refuses symlinked and FIFO cycles.jsonl (exact EINVAL / regular-file check).
        cyc_p = t_chk / ".loom" / "cycles.jsonl"
        cyc_p.symlink_to(ext_json)
        with self.assertRaises(OSError):
            loom.append_jsonl(cyc_p, {"n": 1})
        cyc_p.unlink()
        os.mkfifo(cyc_p)
        with self.assertRaises(OSError) as fifo_cm:
            loom.append_jsonl(cyc_p, {"n": 1})
        self.assertEqual(fifo_cm.exception.errno, errno.EINVAL)
        self.assertIn("regular file", str(fifo_cm.exception))
        cyc_p.unlink()

        # Direct _read_regular_text reject_nul=True vs False, symlinked .loom, _parse_utc date-only,
        # AUTO_COMMIT_EXCLUDED_NAMES .git, direct start_thread(symlink), and atomic init on file scratch/.loom.
        nul_probe = self.root / "nul_probe.txt"
        nul_probe.write_bytes(b"hello\x00world\n")
        self.assertEqual(loom._read_regular_text(nul_probe, reject_nul=False), "hello\x00world\n")
        with self.assertRaises(loom.LoomError) as nul_cm:
            loom._read_regular_text(nul_probe, reject_nul=True)
        self.assertIn("contains NUL bytes", str(nul_cm.exception))

        t_sym_store = self.make_thread("t_sym_store_msg")
        shutil.rmtree(t_sym_store / ".loom")
        ext_store = self.env_dir / "ext_store_dir"
        ext_store.mkdir()
        (t_sym_store / ".loom").symlink_to(ext_store)
        with self.assertRaises(loom.LoomError) as sym_store_cm:
            loom.Thread(str(t_sym_store))
        self.assertIn("symlink", str(sym_store_cm.exception))

        self.assertIsNone(loom._parse_utc("2026-01-01"))
        self.assertIsNotNone(loom._parse_utc("2026-01-01T00:00:00Z"))
        self.assertTrue(loom._path_is_excluded_for_commit(".git/config", loom.Thread(str(t_chk)), loom.Thread(str(t_chk)).config()))

        with self.assertRaises(loom.LoomError) as direct_sym_cm:
            loom.start_thread(link_init)
        self.assertIn("symlink", str(direct_sym_cm.exception))

        for bad_sub in ("scratch", ".loom"):
            fdir = self.root / f"init_file_{bad_sub.strip('.')}"
            fdir.mkdir()
            (fdir / bad_sub).write_text("file\n", encoding="utf-8")
            rc_fs, _, err_fs = self.run_loom("init", str(fdir))
            self.assertEqual(rc_fs, 2, err_fs)
            self.assertIn("must be a directory", err_fs)
            self.assertFalse((fdir / "CHARTER.md").exists())
            self.assertFalse((fdir / "STATE.md").exists())
            self.assertFalse((fdir / "loom.toml").exists())

        # NUL bytes in CHARTER.md / STATE.md refused cleanly.
        t_nul = self.make_thread("t_nul_v128")
        (t_nul / "STATE.md").write_bytes(b"## Big picture\nok\x00bad\n")
        rc_nul, _, err_nul = self.run_loom("check", "--home", str(t_nul))
        self.assertEqual(rc_nul, 2, err_nul)
        self.assertIn("NUL", err_nul)

        # 4. `loom threads` & `loom watch --once --json` isolate FIFO/dangling/file-store threads without traceback.
        pf = self.root / "pf_threads_v128"
        pf.mkdir()
        self.make_thread("t_ok", parent=pf)
        bad_fifo = self.make_thread("t_bad_fifo", parent=pf)
        (bad_fifo / "CHARTER.md").unlink()
        os.mkfifo(bad_fifo / "CHARTER.md")
        bad_dang = self.make_thread("t_bad_dang", parent=pf)
        (bad_dang / "CHARTER.md").unlink()
        (bad_dang / "CHARTER.md").symlink_to(self.env_dir / "nope.md")
        bad_store = self.make_thread("t_bad_store", parent=pf)
        shutil.rmtree(bad_store / ".loom")
        (bad_store / ".loom").write_text("file\n", encoding="utf-8")

        rc_th, out_th, err_th = self.run_loom("threads", str(pf))
        self.assertEqual(rc_th, 1, out_th + err_th)
        self.assertIn("t_ok:", out_th)
        for bad_n in ("t_bad_fifo", "t_bad_dang", "t_bad_store"):
            self.assertIn(f"{bad_n}: ERROR", out_th)
        self.assertNotIn("Traceback", out_th + err_th)

        watch_data = json.loads(self.ok("watch", str(pf), "--once", "--json"))
        w_states = {r["name"]: r["state"] for r in watch_data["threads"]}
        self.assertEqual(w_states["t_ok"], "IDLE")
        for bad_n in ("t_bad_fifo", "t_bad_dang", "t_bad_store"):
            self.assertEqual(w_states[bad_n], "ERROR")

        # 5. Falsy integer gpu=0 in live runner metadata is tracked in _record_live_gpu_owners,
        #    and SKILL.md documents synced v1.2.8 CLI flags and defaults.
        owners: dict[str, list[str]] = {}
        loom._record_live_gpu_owners({"gpu": 0}, "t_zero", owners)
        self.assertEqual(owners, {"0": ["t_zero"]})

        skill = (REPO_ROOT / "skills" / "loom" / "SKILL.md").read_text(encoding="utf-8")
        for expected_tok in ("--cleanup-agent", "--max-parallel", "SessionStart", "--csv", "1800s", "0 = all"):
            self.assertIn(expected_tok, skill)


if __name__ == "__main__":
    unittest.main()
