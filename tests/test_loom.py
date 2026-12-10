"""Tests for loom.py. Standard library only: python3 -m unittest discover -s tests"""
import contextlib
import importlib.util
import io
import os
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


if __name__ == "__main__":
    unittest.main()
