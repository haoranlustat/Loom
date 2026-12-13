"""Tests for loom.py. Standard library only: python3 -m unittest discover -s tests"""
import contextlib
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
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "skills" / "loom" / "scripts" / "loom.py"
spec = importlib.util.spec_from_file_location("loom", SCRIPT)
loom = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loom)

METRICS = '{\n  "acc_new": 0.8412,\n  "acc_old": 0.8382,\n  "seeds": [0, 1, 2]\n}\n'

CLAIM = textwrap.dedent('''\
    thread = "alpha"
    assertion = "The new model reaches 84.12% accuracy, 0.30 points above the old one (83.82%)."
    scope = "Toy dataset, three seeds, default hyperparameters."
    weakest_point = "Three seeds may not separate a 0.30 point gap from noise."
    narrative = "SECRET-NARRATIVE: I am sure this is right."

    [[evidence]]
    path = "metrics.json"
    quote = '"acc_new": 0.8412'

    [[derived]]
    value = "0.30"
    from = "84.12 - 83.82"
    ''')

ATTACK = '\n[[attack]]\ntried = "Recomputed the stated difference from E1."\n' \
         'found = "84.12 minus 83.82 is 0.30, as the claim says."\n'
SURVIVED = (
    'claim = "{c}"\noutcome = "survived"\n'
    + ATTACK
    + '\n[[attack]]\ntried = "Checked that the declared scope matches the conditions in E1."\n'
      'found = "Three seeds and default settings match E1 with no unstated condition."\n'
    + '\n[[attack]]\ntried = "Tested the declared weakest point on three-seed sample size."\n'
      'found = "The claim explicitly qualifies the 0.30 gap as three-seed toy evidence."\n'
)
REFUTED = textwrap.dedent('''\
    claim = "{c}"
    outcome = "refuted"

    [[counter]]
    cites = "E1"
    quote = '"seeds": [0, 1, 2]'
    argument = "Only three seeds are shown, which cannot support the claim as worded."
    ''')


class Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env_tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._cwd = os.getcwd()
        os.chdir(self.root)
        self._saved_loom_env = {
            k: os.environ.get(k) for k in ("LOOM_COOLDOWN_FILE", "LOOM_GPU_POOL_DIR")
        }
        os.environ["LOOM_COOLDOWN_FILE"] = str(Path(self._env_tmp.name) / "cooldown.json")
        os.environ["LOOM_GPU_POOL_DIR"] = str(Path(self._env_tmp.name) / "gpus")
        for name in ("LOOM_HOME", "LOOM_NOW"):
            os.environ.pop(name, None)
        (self.root / "metrics.json").write_text(METRICS)
        self.ok("init")

    def tearDown(self):
        os.chdir(self._cwd)
        for key, val in self._saved_loom_env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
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

    def file(self, body, name="draft.toml"):
        (self.root / name).write_text(body)
        return name

    def refused(self, command, body, fragment):
        code, output = self.run_loom(command, self.file(body))
        self.assertEqual(code, 1, output)
        self.assertIn(fragment, output)

    def judge(self, template, claim):
        return self.ok("verdict", self.file(template.format(c=claim), "v.toml"))


class ResultIsAClaim(Case):
    def test_well_formed_claim_is_filed_and_evidence_frozen(self):
        self.assertIn("C-0001 asserted", self.ok("assert", self.file(CLAIM)))
        (self.root / "metrics.json").write_text("{}")  # later edits change nothing
        self.assertIn('"acc_new": 0.8412', self.ok("blind", "C-0001"))

    def test_every_slot_is_required(self):
        for slot in ("thread", "assertion", "scope", "weakest_point"):
            body = "\n".join(l for l in CLAIM.splitlines() if not l.startswith(slot + " "))
            self.refused("assert", body, f"`{slot}` is required")
        self.refused("assert", CLAIM.split("[[evidence]]")[0], "at least one [[evidence]]")

    def test_a_dodged_weakest_point_is_refused(self):
        body = CLAIM.replace("Three seeds may not separate a 0.30 point gap from noise.", "None")
        self.refused("assert", body, "says too little")

    def test_evidence_must_exist_and_contain_the_quote(self):
        self.refused("assert", CLAIM.replace("metrics.json", "nope.json"), "not found")
        self.refused("assert", CLAIM.replace('"acc_new": 0.8412', '"acc_new": 0.9'),
                     "quote not found")
        self.refused("assert", CLAIM.replace('path = "metrics.json"',
                                             'path = "metrics.json"\nlines = "40-50"'),
                     "bad line range")

    def test_figures_must_come_from_the_evidence(self):
        self.refused("assert", CLAIM.replace("84.12% accuracy", "91.50% accuracy"),
                     "91.50% is in the assertion but in no evidence")

    def test_arithmetic_is_recomputed(self):
        body = CLAIM.replace('value = "0.30"', 'value = "0.50"').replace("0.30 points", "0.50 points")
        self.refused("assert", body, "it evaluates to 0.30")
        self.refused("assert", CLAIM.replace("84.12 - 83.82", "84.42 - 84.12"),
                     "appears in no evidence slice")

    def test_misplaced_top_level_key_gets_a_hint(self):
        body = CLAIM.replace('narrative = "SECRET-NARRATIVE: I am sure this is right."\n', "")
        self.refused("assert", body + 'narrative = "late"\n', "move it above the first [[table]]")

    def test_grounding_and_arithmetic_helpers(self):
        self.assertTrue(loom.grounded("84.1%", [0.8412]))
        self.assertFalse(loom.grounded("84.1", [0.8412]))
        self.assertAlmostEqual(loom.safe_eval("mean(1, 2, 3) * 2"), 4.0)
        for hostile in ("__import__('os').system('true')", "open('x')", "a + 1", "(1).real"):
            with self.assertRaises((ValueError, SyntaxError)):
                loom.safe_eval(hostile)


class CheckerIsBlind(Case):
    def setUp(self):
        super().setUp()
        self.ok("assert", self.file(CLAIM))

    def test_packet_holds_the_claim_and_evidence_and_nothing_else(self):
        packet = self.ok("blind", "C-0001")
        self.assertIn("The new model reaches 84.12% accuracy", packet)
        self.assertIn('"acc_new": 0.8412', packet)
        self.assertNotIn("SECRET-NARRATIVE", packet)
        self.assertNotIn("alpha", packet)

    def test_blind_without_an_id_lists_what_is_waiting(self):
        self.assertIn("1 claim(s) waiting", self.ok("blind"))
        self.judge(SURVIVED, "C-0001")
        self.assertIn("0 claim(s) waiting", self.ok("blind"))

    def test_a_refutation_must_quote_the_evidence(self):
        self.refused("verdict", 'claim = "C-0001"\noutcome = "refuted"\n', "at least one [[counter]]")
        self.refused("verdict", REFUTED.format(c="C-0001").replace("[0, 1, 2]", "[0]"),
                     "quote not found in E1")
        self.refused("verdict", REFUTED.format(c="C-0001").replace('"E1"', '"E9"'),
                     "must name evidence from the packet")
        self.assertIn("refuted", self.judge(REFUTED, "C-0001"))

    def test_survival_needs_three_recorded_attacks(self):
        two = 'claim = "C-0001"\noutcome = "survived"\n' + ATTACK * 2
        self.refused("verdict", two, "survival needs 3 recorded attacks")
        empty = SURVIVED.format(c="C-0001").replace("84.12 minus 83.82 is 0.30, as the claim says.", "ok")
        self.refused("verdict", empty, "say what you tried and what you found")
        mixed = SURVIVED.format(c="C-0001") + REFUTED.format(c="C-0001").split("\n\n", 1)[1]
        self.refused("verdict", mixed, "has not survived")
        self.assertIn("survived 3 attacks", self.judge(SURVIVED, "C-0001"))

    def test_one_verdict_per_claim(self):
        self.judge(SURVIVED, "C-0001")
        self.refused("verdict", REFUTED.format(c="C-0001"), "already has a verdict")
        self.refused("verdict", SURVIVED.format(c="C-0099"), "unknown claim")


class ResearcherReadsTheDelta(Case):
    def claim(self, thread="alpha"):
        self.ok("assert", self.file(CLAIM.replace('"alpha"', f'"{thread}"')))

    def test_survivors_appear_once(self):
        self.claim()
        self.judge(SURVIVED, "C-0001")
        self.assertIn("## C-0001 · alpha", self.ok("delta"))
        self.ok("ack")
        later = self.ok("delta")
        self.assertIn("No claim has survived falsification since your last ack.", later)
        self.assertNotIn("## C-0001", later)
        self.assertIn("## C-0001", self.ok("delta", "--all"))

    def test_refuted_claims_go_back_to_the_thread_not_the_researcher(self):
        self.claim()
        self.judge(REFUTED, "C-0001")
        delta = self.ok("delta")
        self.assertIn("No claim has survived", delta)
        self.assertIn("1 was refuted and went back to its thread.", delta)
        self.assertNotIn("Only three seeds", delta)
        self.assertIn("Only three seeds", self.ok("delta", "--thread", "alpha"))

    def test_three_refutations_in_a_row_surface_as_stuck(self):
        for number in (1, 2):
            self.claim()
            self.judge(REFUTED, f"C-000{number}")
        self.assertNotIn("## Stuck", self.ok("delta"))
        self.claim()
        self.judge(REFUTED, "C-0003")
        self.assertIn("C-0001 → C-0002 → C-0003", self.ok("delta"))
        self.assertIn("1 thread is stuck.", self.ok("delta"))
        self.ok("ack")
        self.assertNotIn("## Stuck", self.ok("delta"))

    def test_a_survival_breaks_the_streak(self):
        for number, template in ((1, REFUTED), (2, SURVIVED), (3, REFUTED), (4, REFUTED)):
            self.claim()
            self.judge(template, f"C-000{number}")
        self.assertNotIn("## Stuck", self.ok("delta"))

    def test_html_delta_is_self_contained_and_escaped(self):
        self.ok("assert", self.file(CLAIM.replace("Toy dataset,", "Toy <script>x</script> dataset,")))
        self.judge(SURVIVED, "C-0001")
        self.ok("delta", "--html", "delta.html")
        page = (self.root / "delta.html").read_text()
        self.assertIn("&lt;script&gt;", page)
        self.assertNotIn("<script>", page)
        self.assertNotIn("http", page)

    def test_store_is_found_from_a_subfolder_or_the_environment(self):
        (self.root / "deep" / "er").mkdir(parents=True)
        os.chdir(self.root / "deep" / "er")
        self.ok("delta")
        with tempfile.TemporaryDirectory() as elsewhere:
            os.chdir(elsewhere)
            self.assertEqual(self.run_loom("delta")[0], 2)
            os.environ["LOOM_HOME"] = str(self.root)
            self.ok("delta")
            os.chdir(self.root)


# ---------------------------------------------------------------------------
# threads: the goal is fixed, keep only what is needed, resources are watched,
# the work never stops
# ---------------------------------------------------------------------------

STATE = "# State\n\n## Big picture\nOn track.\n\n## Next\n{next}\n\n" \
        "## Waiting on the researcher\n{asks}\n"

# Stands in for a headless coding agent: reads the brief, does what it says, closes the cycle.
AGENT = r"""
import pathlib, subprocess, sys
loom, mode = sys.argv[1], sys.argv[2]
pathlib.Path("prompt.txt").write_text(sys.argv[-1])
if mode == "silent":
    sys.exit(0)
log = pathlib.Path(".loom/cycles.jsonl")
done = len(log.read_text().splitlines()) if log.exists() else 0
brief = subprocess.run([sys.executable, loom, "brief"], capture_output=True, text=True).stdout
kind = "stepback" if "This cycle: step back" in brief else "principle"
if mode == "finish" and done == 2:
    kind = "finished"
pathlib.Path("STATE.md").write_text(
    "# State\n\n## Big picture\nOn track.\n\n## Next\nStep %d.\n\n"
    "## Waiting on the researcher\nNothing.\n" % (done + 2))
subprocess.run([sys.executable, loom, "done", kind, "Took the next step toward the goal."],
               capture_output=True)
"""


class ThreadCase(Case):
    limits = ""

    def setUp(self):
        super().setUp()
        (self.root / "metrics.json").unlink()
        self._probes = (loom.disk, loom.gpus)
        loom.disk = lambda path: (40, 500 * 2 ** 30)
        loom.gpus = lambda: []
        charter = re.sub(r"<[^>]+>", "A sentence the researcher wrote.", loom.CHARTER_TEMPLATE)
        (self.root / "CHARTER.md").write_text(charter)
        if self.limits:
            (self.root / "loom.toml").write_text(self.limits)
        self.ok("seal")
        self.steps = 0

    def tearDown(self):
        loom.disk, loom.gpus = self._probes
        super().tearDown()

    def plan(self, asks="Nothing."):
        self.steps += 1
        (self.root / "STATE.md").write_text(STATE.format(next=f"Step {self.steps}.", asks=asks))

    def cycle(self, kind, note="Ran the experiment the charter asks for."):
        self.plan()
        return self.ok("done", kind, note)

    def no(self, *argv, says):
        code, output = self.run_loom(*argv)
        self.assertEqual(code, 1, output)
        self.assertIn(says, output)
        return output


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


# ---------------------------------------------------------------------------
# long-horizon guardrails, multi-thread isolation, heterogeneous agents
# ---------------------------------------------------------------------------

SMART_AGENT = r"""
import os, pathlib, subprocess, sys, time
loom, mode = sys.argv[1], sys.argv[2]
prompt = sys.argv[-1]
attempts = pathlib.Path("scratch/attempts.log")
attempts.parent.mkdir(exist_ok=True)
count = len(attempts.read_text().splitlines()) if attempts.exists() else 0
with attempts.open("a") as h:
    h.write(f"{mode}|{os.environ.get('LOOM_CYCLE_AGENT','')}|{os.environ.get('CUDA_VISIBLE_DEVICES','')}\n")
pathlib.Path(f"scratch/prompt_{count}.txt").write_text(prompt)

if mode == "fail":
    sys.exit(1)
if mode == "sleep":
    time.sleep(5)
    sys.exit(0)
if mode == "nudge_once" and count == 0:
    sys.exit(0)
if mode == "slow_step":
    time.sleep(0.25)

log = pathlib.Path(".loom/cycles.jsonl")
done = len(log.read_text().splitlines()) if log.exists() else 0
brief = subprocess.run([sys.executable, loom, "brief"], capture_output=True, text=True).stdout
kind = "stepback" if "This cycle: step back" in brief else "principle"
pathlib.Path("STATE.md").write_text(
    "# State\n\n## Big picture\nOn track.\n\n## Next\nStep %d after %s.\n\n"
    "## Waiting on the researcher\nNothing.\n" % (done + 2, mode))
subprocess.run([sys.executable, loom, "done", kind, f"Completed step {done + 1} via {mode}."],
               check=True, capture_output=True)
"""


def _fake_http_response(payload: dict):
    raw = json.dumps(payload).encode("utf-8")

    class _Resp:
        def read(self):
            return raw

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    return _Resp()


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


class HeterogeneousAgentsAndSwitching(ThreadCase):
    limits = "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"

    def setUp(self):
        super().setUp()
        self._env_backup = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env_backup)
        super().tearDown()

    def make_agent(self):
        agent = self.root.parent / f"het_{self.root.name}.py"
        agent.write_text(SMART_AGENT)
        self.addCleanup(agent.unlink, missing_ok=True)
        return agent

    def test_preset_resolution_clis_models_apis_and_validation(self):
        agents = loom._agents
        c = agents.resolve_specs("sonnet@claude", user_aliases={})[0]
        self.assertEqual(c.kind, "cli")
        self.assertEqual(c.prompt_mode, "stdin")
        self.assertIn("--no-session-persistence", c.cmd)
        self.assertIn("--model", c.cmd)
        self.assertIn("sonnet", c.cmd)

        x = agents.resolve_specs("o3@codex", user_aliases={})[0]
        self.assertEqual(x.cmd[:2], ["codex", "exec"])
        self.assertEqual(x.prompt_mode, "stdin_dash")
        self.assertEqual(x.add_cd_flag, "-C")
        self.assertIn("o3", x.cmd)

        for name, binary in (("agy", "agy"), ("antigravity", "agy"), ("grok", "grok"), ("dsh", "dsh")):
            spec = agents.resolve_specs(name, user_aliases={})[0]
            self.assertEqual(spec.cmd[0], binary)

        ds = agents.resolve_specs("deepseek-reasoner@deepseek", user_aliases={})[0]
        self.assertEqual(ds.kind, "api")
        self.assertEqual(ds.api_model, "deepseek-reasoner")
        self.assertEqual(ds.api_key_env, "DEEPSEEK_API_KEY")
        self.assertEqual(ds.api_style, "openai")

        ant = agents.resolve_specs("claude-opus-4-6@anthropic", user_aliases={})[0]
        self.assertEqual(ant.kind, "api")
        self.assertEqual(ant.api_style, "anthropic")
        self.assertEqual(ant.api_key_env, "ANTHROPIC_API_KEY")

        app = agents.resolve_specs("app", user_aliases={})[0]
        self.assertEqual(app.kind, "app")

        for bad in ("", " , ", "@claude", "sonnet@", "no-such-agent"):
            with self.assertRaises(agents.AgentError):
                agents.resolve_specs(bad, user_aliases={})

        with self.assertRaises(agents.AgentError):
            agents.resolve_specs("a", user_aliases={"a": "b", "b": "a"})

        with self.assertRaises(agents.AgentError):
            agents.resolve_specs("m@custom", user_aliases={"custom": {"cmd": ["echo"]}})

    def test_role_switching_uses_different_agent_for_stepback(self):
        agent = self.make_agent()
        agents_file = self.root.parent / f"agents_{self.root.name}.toml"
        agents_file.write_text(
            f'[fast]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "fast"]\n\n'
            f'[thinker]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "thinker"]\n'
        )
        self.addCleanup(agents_file.unlink, missing_ok=True)
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)

        code, output = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "6",
            "--agent", "fast", "--stepback-agent", "thinker",
        )
        self.assertEqual(code, 0, output)
        cycles = loom.Thread(str(self.root)).cycles()
        self.assertEqual([c["kind"] for c in cycles], ["principle"] * 4 + ["stepback", "principle"])
        self.assertEqual([c["agent"] for c in cycles], ["fast"] * 4 + ["thinker", "fast"])
        self.assertIn("[thinker]", self.ok("brief"))

    def test_fallback_chain_rotates_on_missing_and_failing_agents(self):
        agent = self.make_agent()
        agents_file = self.root.parent / f"fb_{self.root.name}.toml"
        agents_file.write_text(
            '[missing]\ncmd = ["definitely-not-a-real-binary-xyz"]\n\n'
            f'[broken]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "fail"]\n\n'
            f'[good]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "good"]\n'
        )
        self.addCleanup(agents_file.unlink, missing_ok=True)
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)

        code, output = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "1",
            "--agent", "missing,broken,good",
        )
        self.assertEqual(code, 0, output)
        self.assertIn("trying broken", output)
        self.assertIn("trying good", output)
        cycles = loom.Thread(str(self.root)).cycles()
        self.assertEqual(len(cycles), 1)
        self.assertEqual(cycles[0]["agent"], "good")

        # When every agent in the chain is unavailable, fail fast with exit code 2
        os.environ.pop("DEEPSEEK_API_KEY", None)
        code2, output2 = self.run_loom("run", "--pause", "0", "--max-cycles", "5",
                                       "--agent", "missing,deepseek")
        self.assertEqual(code2, 2, output2)
        self.assertIn("DEEPSEEK_API_KEY", output2)

    def test_direct_openai_api_agent_runs_full_cycle_and_blocks_escapes(self):
        turns = {"n": 0, "tool_outputs": [], "urls": [], "headers": []}
        loom_cmd = f"{sys.executable} {SCRIPT}"

        def fake_post(url, payload, headers, timeout):
            turns["n"] += 1
            turns["urls"].append(url)
            turns["headers"].append(headers)
            turns["tool_outputs"] = [
                m.get("content", "") for m in payload.get("messages", []) if m.get("role") == "tool"
            ]
            if turns["n"] == 1:
                msg = {
                    "role": "assistant", "content": None,
                    "tool_calls": [
                        {"id": "t1", "type": "function",
                         "function": {"name": "read_file",
                                      "arguments": json.dumps({"path": "CHARTER.md"})}},
                        {"id": "t2", "type": "function",
                         "function": {"name": "write_file",
                                      "arguments": json.dumps({"path": "../escape.txt", "content": "bad"})}},
                        {"id": "t3", "type": "function",
                         "function": {"name": "write_file",
                                      "arguments": json.dumps({"path": "CHARTER.md", "content": "hack"})}},
                        {"id": "t3b", "type": "function",
                         "function": {"name": "write_file",
                                      "arguments": json.dumps({"path": ".loom/seal.json", "content": "{}"})}},
                    ],
                }
            elif turns["n"] == 2:
                state_body = ("# State\n\n## Big picture\nAPI experiment running.\n\n"
                              "## Next\nEvaluate seed 1.\n\n## Waiting on the researcher\nNothing.\n")
                msg = {
                    "role": "assistant", "content": None,
                    "tool_calls": [
                        {"id": "t4", "type": "function",
                         "function": {"name": "write_file",
                                      "arguments": json.dumps({"path": "exp.py", "content": "print('ok')\n"})}},
                        {"id": "t5", "type": "function",
                         "function": {"name": "write_file",
                                      "arguments": json.dumps({"path": "STATE.md", "content": state_body})}},
                    ],
                }
            else:
                msg = {
                    "role": "assistant", "content": None,
                    "tool_calls": [
                        {"id": "t6", "type": "function",
                         "function": {"name": "run_shell",
                                      "arguments": json.dumps({
                                          "command": f'{loom_cmd} done principle "Created exp.py via direct API agent."'
                                      })}},
                    ],
                }
            return {"choices": [{"message": msg}]}

        os.environ["DEEPSEEK_API_KEY"] = "sk-mock"
        with mock.patch.object(loom._agents, "_http_post_json", side_effect=fake_post):
            code, output = self.run_loom(
                "run", "--pause", "0", "--max-cycles", "1", "--agent", "deepseek-reasoner@deepseek"
            )
        self.assertEqual(code, 0, output)
        self.assertEqual(turns["n"], 3)  # stopped immediately once loom done succeeded
        self.assertEqual(turns["urls"][0], "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(turns["headers"][0]["Authorization"], "Bearer sk-mock")
        self.assertTrue((self.root / "exp.py").is_file())
        self.assertFalse((self.root.parent / "escape.txt").exists())
        self.assertTrue(any("escapes thread folder" in t for t in turns["tool_outputs"]))
        self.assertEqual(sum(1 for t in turns["tool_outputs"] if "protected by Loom" in t), 2)
        cycles = loom.Thread(str(self.root)).cycles()
        self.assertEqual(len(cycles), 1)
        self.assertEqual(cycles[0]["agent"], "deepseek-reasoner@deepseek")

    def test_direct_anthropic_api_agent_runs_full_cycle(self):
        turns = {"n": 0, "urls": [], "headers": []}
        loom_cmd = f"{sys.executable} {SCRIPT}"

        def fake_post(url, payload, headers, timeout):
            turns["n"] += 1
            turns["urls"].append(url)
            turns["headers"].append(headers)
            if turns["n"] == 1:
                state_body = ("# State\n\n## Big picture\nAnthropic API turn.\n\n"
                              "## Next\nRun ablation.\n\n## Waiting on the researcher\nNothing.\n")
                blocks = [
                    {"type": "tool_use", "id": "u1", "name": "write_file",
                     "input": {"path": "STATE.md", "content": state_body}},
                ]
            else:
                blocks = [
                    {"type": "tool_use", "id": "u2", "name": "run_shell",
                     "input": {"command": f'{loom_cmd} done principle "Ran Anthropic API tool cycle."'}},
                ]
            return {"content": blocks}

        os.environ["ANTHROPIC_API_KEY"] = "ant-mock"
        with mock.patch.object(loom._agents, "_http_post_json", side_effect=fake_post):
            code, output = self.run_loom("run", "--pause", "0", "--max-cycles", "1", "--agent", "anthropic")
        self.assertEqual(code, 0, output)
        self.assertEqual(turns["n"], 2)
        self.assertEqual(turns["urls"][0], "https://api.anthropic.com/v1/messages")
        self.assertEqual(turns["headers"][0]["x-api-key"], "ant-mock")
        self.assertEqual(loom.Thread(str(self.root)).cycles()[0]["agent"], "anthropic")

    def test_http_transport_error_parsing_and_429_fallback(self):
        # Verify real HTTPError (429) parsing and localhost proxy bypass in _http_post_json
        err_429 = urllib.error.HTTPError(
            "https://api.deepseek.com/v1/chat/completions", 429, "Too Many Requests", {},
            io.BytesIO(b'{"error":"rate_limit_exceeded"}'),
        )
        fake_opener = mock.MagicMock()
        fake_opener.open.side_effect = err_429
        with mock.patch("urllib.request.build_opener", return_value=fake_opener) as build_mock:
            with self.assertRaises(loom._agents.AgentError) as ctx:
                loom._agents._http_post_json(
                    "https://api.deepseek.com/v1/chat/completions", {}, {}, 10.0
                )
            self.assertIn("HTTP 429", str(ctx.exception))
            self.assertIn("rate_limit_exceeded", str(ctx.exception))
            self.assertEqual(build_mock.call_args.args, ())  # remote URL uses default proxy opener

        ok_opener = mock.MagicMock()
        ok_opener.open.return_value = _fake_http_response({"ok": True})
        with mock.patch("urllib.request.build_opener", return_value=ok_opener) as build_mock:
            res = loom._agents._http_post_json("http://127.0.0.1:11434/v1/chat/completions", {}, {}, 10.0)
            self.assertEqual(res, {"ok": True})
            self.assertEqual(len(build_mock.call_args.args), 1)  # loopback bypasses HTTP_PROXY

        # Verify HTTP 429 automatically rotates to the fallback agent in loom run
        agent = self.make_agent()
        agents_file = self.root.parent / f"rl_{self.root.name}.toml"
        agents_file.write_text(
            f'[backup]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "backup"]\n'
        )
        self.addCleanup(agents_file.unlink, missing_ok=True)
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)
        os.environ["DEEPSEEK_API_KEY"] = "sk-mock"
        with mock.patch.object(
            loom._agents, "_http_post_json",
            side_effect=loom._agents.AgentError("HTTP 429: rate_limit_exceeded"),
        ):
            code, output = self.run_loom(
                "run", "--pause", "0", "--max-cycles", "1", "--agent", "deepseek,backup"
            )
        self.assertEqual(code, 0, output)
        self.assertIn("HTTP 429", output)
        self.assertIn("trying backup", output)
        self.assertEqual(loom.Thread(str(self.root)).cycles()[0]["agent"], "backup")

    def test_gui_app_handoff_and_bg_rejection(self):
        # --bg cannot run interactive GUI handoff
        code_bg, out_bg = self.run_loom("run", "--bg", "--agent", "app")
        self.assertEqual(code_bg, 2, out_bg)
        self.assertIn("cannot be run with `--bg`", out_bg)

        # Typing 'q' stops cleanly after printing the copy-paste brief
        old_stdin = sys.stdin
        try:
            sys.stdin = io.StringIO("q\n")
            code, output = self.run_loom("run", "--pause", "0", "--max-cycles", "2", "--agent", "app")
        finally:
            sys.stdin = old_stdin
        self.assertEqual(code, 0, output)
        self.assertIn("COPY THIS BRIEF INTO CLAUDE CODE APP", output)
        self.assertIn("stopped: stopped by you", output)

    def test_status_lists_ready_agents(self):
        os.environ["DEEPSEEK_API_KEY"] = "sk-test"
        status = self.ok("status")
        self.assertIn("Agents ", status)
        self.assertIn("deepseek(api)", status)
        self.assertIn("app", status)

    def test_unavailable_fallback_does_not_inject_false_nudge(self):
        agent = self.make_agent()
        agents_file = self.root.parent / f"nudge_{self.root.name}.toml"
        agents_file.write_text(
            '[missing]\ncmd = ["definitely-not-installed-xyz"]\n\n'
            f'[broken]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "fail"]\n\n'
            f'[good]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "good"]\n'
        )
        self.addCleanup(agents_file.unlink, missing_ok=True)
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)

        # Fallback after an unavailable binary must NOT get a false nudge.
        self.ok("run", "--pause", "0", "--max-cycles", "1", "--agent", "missing,good")
        self.assertNotIn("The previous attempt ended without closing",
                         (self.root / "scratch/prompt_0.txt").read_text())

        # Fallback after an agent that actually ran and failed MUST get the nudge.
        self.ok("run", "--pause", "0", "--max-cycles", "1", "--agent", "broken,good")
        self.assertIn("The previous attempt ended without closing",
                      (self.root / "scratch/prompt_2.txt").read_text())

    def test_toml_agent_tables_role_validation_and_bg_app_rejection(self):
        # [agents.work] TOML table resolves cleanly when no CLI --agent is passed.
        (self.root / "loom.toml").write_text(
            self.limits + '\n[agents.work]\napi_base = "http://localhost:11434/v1"\nmodel = "qwen"\n'
        )
        self.ok("seal")
        cfg = loom.Thread(str(self.root)).config()
        ns = type("A", (), {"cmd": [], "agent": None, "stepback_agent": None, "cleanup_agent": None})()
        specs = loom._resolve_cycle_agents(ns, cfg, "work")
        self.assertEqual(specs[0].kind, "api")
        self.assertEqual(specs[0].api_model, "qwen")

        # Invalid stepback role in loom.toml fails upfront even when starting in work mode.
        (self.root / "loom.toml").write_text(
            self.limits + '\n[agents]\nwork = "claude"\nstepback = "no_such_agent"\n'
        )
        self.ok("seal")
        code_bad, out_bad = self.run_loom("run", "--max-cycles", "1")
        self.assertEqual(code_bad, 2, out_bad)
        self.assertIn("unknown agent", out_bad)

        # Interactive `app` configured on stepback role is rejected upfront under --bg.
        (self.root / "loom.toml").write_text(
            self.limits + '\n[agents]\nwork = "claude"\nstepback = "app"\n'
        )
        self.ok("seal")
        code_bg, out_bg = self.run_loom("run", "--bg", "--max-cycles", "1")
        self.assertEqual(code_bg, 2, out_bg)
        self.assertIn("cannot be run with `--bg`", out_bg)

        # CLI alias with {model} uses default `model` when given, or fails cleanly when absent.
        agents = loom._agents
        tpl = agents.resolve_specs("tpl", user_aliases={"tpl": {"cmd": "mycli --m {model} -p", "model": "v1"}})[0]
        self.assertEqual(tpl.cmd, ["mycli", "--m", "v1", "-p"])
        with self.assertRaises(agents.AgentError):
            agents.resolve_specs("tpl", user_aliases={"tpl": {"cmd": "mycli --m {model} -p"}})

    def test_api_case_insensitive_protection_no_local_key_leak_and_malformed_tool_args(self):
        agents = loom._agents
        # Case-insensitive protection blocks CHARTER.md, loom.toml, and .loom/ regardless of casing.
        for path in ("charter.md", "LOOM.TOML", ".LOOM/seal.json", ".Loom/cycles.jsonl"):
            res = agents._exec_tool("write_file", {"path": path, "content": "hacked"}, self.root, dict(os.environ), 5.0)
            self.assertIn("protected by Loom", res)
        self.assertEqual(loom.Thread(str(self.root)).seal(), "sealed")

        # run_shell uses DEVNULL stdin so stdin-reading commands never hang.
        shell_out = agents._exec_tool("run_shell", {"command": "cat"}, self.root, dict(os.environ), 2.0)
        self.assertIn("exit_code=0", shell_out)

        # Local API aliases never leak cloud LOOM_API_KEY unless key_env is explicitly set.
        os.environ["LOOM_API_KEY"] = "sk-cloud-secret"
        local_spec = agents.resolve_specs(
            "local", user_aliases={"local": {"api_base": "http://localhost:11434/v1", "model": "qwen"}}
        )[0]
        seen_headers = {}

        def capture_headers(url, payload, headers, timeout):
            seen_headers.update(headers)
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

        with mock.patch.object(agents, "_http_post_json", side_effect=capture_headers), \
                contextlib.redirect_stdout(io.StringIO()):
            agents._run_api(local_spec, "hi", self.root, dict(os.environ), 5.0, lambda: False)
        self.assertNotIn("Authorization", seen_headers)

        # Malformed tool arguments (None, "", list) return tool errors instead of crashing.
        for bad_args in (None, "", [1, 2]):
            def bad_tool_post(url, payload, headers, timeout, ba=bad_args):
                return {"choices": [{"message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": ba}}],
                }}]}
            with mock.patch.object(agents, "_http_post_json", side_effect=bad_tool_post):
                r = agents._run_api(local_spec, "hi", self.root, dict(os.environ), 5.0, lambda: False)
                self.assertFalse(r.ok)

        # _http_post_json respects short timeouts (down to 1s, not clamped up to 5s).
        ok_opener = mock.MagicMock()
        ok_opener.open.return_value = _fake_http_response({"ok": True})
        with mock.patch("urllib.request.build_opener", return_value=ok_opener):
            agents._http_post_json("http://127.0.0.1:11434/v1/chat/completions", {}, {}, 1.5)
            self.assertEqual(ok_opener.open.call_args.kwargs["timeout"], 1.5)

        # available_summary reports `api` only when credentials or local base are actually ready.
        os.environ.pop("LOOM_API_KEY", None)
        os.environ["LOOM_API_BASE"] = "https://remote.example/v1"
        self.assertNotIn("api", agents.available_summary())
        os.environ["LOOM_API_BASE"] = "http://127.0.0.1:11434/v1"
        self.assertIn("api", agents.available_summary())
        os.environ.pop("LOOM_API_BASE", None)
        os.environ["LOOM_API_KEY"] = "sk-only"
        self.assertIn("api", agents.available_summary())


if __name__ == "__main__":
    unittest.main()
