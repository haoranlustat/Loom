"""Tests for loom.py. Standard library only: python3 -m unittest discover -s tests"""
import contextlib
import importlib.util
import io
import os
import re
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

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
SURVIVED = 'claim = "{c}"\noutcome = "survived"\n' + ATTACK * 3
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
        self.root = Path(self._tmp.name)
        self._cwd = os.getcwd()
        os.chdir(self.root)
        for name in ("LOOM_HOME", "LOOM_NOW"):
            os.environ.pop(name, None)
        (self.root / "metrics.json").write_text(METRICS)
        self.ok("init")

    def tearDown(self):
        os.chdir(self._cwd)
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


if __name__ == "__main__":
    unittest.main()
