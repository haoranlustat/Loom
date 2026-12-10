"""Tests for the Loom reference implementation. Standard library only: `python3 -m unittest`."""
import contextlib
import importlib.util
import io
import json
import os
import tempfile
import textwrap
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "skills" / "loom" / "scripts" / "loom.py"
spec = importlib.util.spec_from_file_location("loom", SCRIPT)
loom = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loom)

METRICS = textwrap.dedent("""\
    {
      "acc_new": 0.8412,
      "acc_old": 0.8382,
      "seeds": [0, 1, 2],
      "dataset": "toy"
    }
    """)

GOOD_CLAIM = textwrap.dedent('''\
    thread = "alpha"
    assertion = "The new model reaches 84.12% accuracy, 0.30 points above the old one (83.82%)."
    scope = "Toy dataset, three seeds, default hyperparameters."
    weakest_point = "Three seeds may not separate a 0.30 point gap from noise."
    narrative = "SECRET-NARRATIVE: I am sure this is right because of my prior."

    [[evidence]]
    path = "metrics.json"
    quote = '"acc_new": 0.8412'

    [[derived]]
    value = "0.30"
    from = "84.12 - 83.82"
    ''')

SURVIVED = textwrap.dedent('''\
    claim = "{claim}"
    outcome = "survived"

    [[attack]]
    angle = "recompute"
    tried = "Recomputed the difference between the two accuracies."
    found = "84.12 minus 83.82 is 0.30, as stated in the claim."

    [[attack]]
    angle = "noise"
    target = "weakest_point"
    tried = "Checked whether the evidence shows per-seed spread."
    found = "No per-seed values are cited, but the claim does not assert significance."

    [[attack]]
    angle = "scope"
    tried = "Compared the scope with the dataset and seed fields."
    found = "Dataset toy and three seeds are both present in the evidence."
    ''')

REFUTED = textwrap.dedent('''\
    claim = "{claim}"
    outcome = "refuted"

    [[counter]]
    kind = "overreach"
    cites = "E1"
    quote = '"seeds": [0, 1, 2]'
    argument = "Only three seeds are shown, which cannot support the claim as it is worded here."
    ''')


class LoomCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._cwd = os.getcwd()
        os.chdir(self.root)
        os.environ.pop("LOOM_HOME", None)
        os.environ.pop("LOOM_NOW", None)
        os.environ.pop("LOOM_AGENT", None)
        (self.root / "metrics.json").write_text(METRICS)
        self.run_ok("init")

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def run_loom(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = loom.main(list(argv))
        return code, out.getvalue() + err.getvalue()

    def run_ok(self, *argv):
        code, output = self.run_loom(*argv)
        self.assertEqual(code, 0, output)
        return output

    def write(self, name, body):
        path = self.root / name
        path.write_text(body)
        return str(path)

    def assert_claim(self, body=GOOD_CLAIM, name="claim.toml", by="worker"):
        return self.run_ok("assert", self.write(name, body), "--by", by)

    def rejected(self, command, body, code_fragment):
        code, output = self.run_loom(command, self.write("draft.toml", body))
        self.assertEqual(code, 1, output)
        self.assertIn(code_fragment, output)
        return output


class ClaimTypeChecks(LoomCase):
    def test_good_claim_is_filed_and_evidence_frozen(self):
        self.assertIn("C-0001 asserted", self.assert_claim())
        frozen = self.root / ".loom" / "evidence" / "C-0001" / "E1.txt"
        self.assertIn('"acc_new": 0.8412', frozen.read_text())
        # evidence is a snapshot: later edits to the source do not change the record
        (self.root / "metrics.json").write_text("{}")
        self.assertIn("0.8412", self.run_ok("blind", "C-0001"))

    def test_missing_slots_are_rejected(self):
        for slot in ("assertion", "scope", "weakest_point", "thread"):
            lines = [l for l in GOOD_CLAIM.splitlines() if not l.startswith(slot + " ")]
            self.rejected("assert", "\n".join(lines), "L001")

    def test_missing_evidence_is_rejected(self):
        body = GOOD_CLAIM.split("[[evidence]]")[0]
        self.rejected("assert", body, "at least one [[evidence]]")

    def test_dodged_weakest_point_is_rejected(self):
        body = GOOD_CLAIM.replace(
            'weakest_point = "Three seeds may not separate a 0.30 point gap from noise."',
            'weakest_point = "None"')
        self.rejected("assert", body, "L002")

    def test_unknown_field_is_rejected(self):
        self.rejected("assert", 'confidence = "high"\n' + GOOD_CLAIM, "L012")

    def test_missing_file_and_bad_lines(self):
        self.rejected("assert", GOOD_CLAIM.replace("metrics.json", "nope.json"), "L003")
        body = GOOD_CLAIM.replace('path = "metrics.json"', 'path = "metrics.json"\nlines = "40-50"')
        self.rejected("assert", body, "L004")

    def test_quote_must_appear_in_slice(self):
        body = GOOD_CLAIM.replace('"acc_new": 0.8412', '"acc_new": 0.9412')
        self.rejected("assert", body, "L005")

    def test_ungrounded_figure_is_rejected(self):
        body = GOOD_CLAIM.replace("84.12% accuracy", "91.50% accuracy")
        self.rejected("assert", body, "L007")

    def test_wrong_arithmetic_is_rejected(self):
        body = GOOD_CLAIM.replace('value = "0.30"', 'value = "0.50"').replace("0.30 points", "0.50 points")
        output = self.rejected("assert", body, "L008")
        self.assertIn("evaluates to 0.30", output)

    def test_ungrounded_operand_is_rejected(self):
        body = GOOD_CLAIM.replace("84.12 - 83.82", "84.42 - 84.12")
        self.rejected("assert", body, "L009")

    def test_declared_constant_is_exempt(self):
        body = GOOD_CLAIM.replace("84.12% accuracy", "84.12% accuracy at p < 0.05")
        self.rejected("assert", body, "L007")
        self.assert_claim(body.replace('thread = "alpha"', 'thread = "alpha"\nconstants = ["0.05"]'))

    def test_oversized_evidence_needs_lines(self):
        (self.root / "big.log").write_text("x = 0.8412\n" * 20000)
        body = GOOD_CLAIM.replace('path = "metrics.json"', 'path = "big.log"') \
                         .replace("quote = '\"acc_new\": 0.8412'", "")
        self.rejected("assert", body, "L006")

    def test_top_level_key_below_a_table_gets_a_useful_hint(self):
        body = GOOD_CLAIM.replace('narrative = "SECRET-NARRATIVE: I am sure this is right because of my prior."\n', "")
        output = self.rejected("assert", body + 'narrative = "late"\n', "L008")
        self.assertIn("move it above the first [[evidence]]", output)

    def test_check_does_not_file(self):
        output = self.run_ok("check", self.write("claim.toml", GOOD_CLAIM))
        self.assertIn("well-formed claim", output)
        self.assertEqual(list((self.root / ".loom" / "claims").glob("*.json")), [])

    def test_percent_grounding_accepts_proportions(self):
        self.assertTrue(loom.grounded("84.1%", [0.8412]))
        self.assertTrue(loom.grounded("0.84", [0.8412]))
        self.assertFalse(loom.grounded("84.1", [0.8412]))
        self.assertFalse(loom.grounded("85.0%", [0.8412]))

    def test_safe_eval_refuses_code(self):
        self.assertAlmostEqual(loom.safe_eval("mean(1, 2, 3) * 2"), 4.0)
        for hostile in ("__import__('os').system('true')", "open('x')", "a + 1", "(1).real"):
            with self.assertRaises((ValueError, SyntaxError)):
                loom.safe_eval(hostile)


class BlindPacket(LoomCase):
    def test_packet_withholds_narrative_author_and_thread(self):
        self.assert_claim(by="worker-seven")
        packet = self.run_ok("blind", "C-0001")
        self.assertIn("The new model reaches 84.12% accuracy", packet)
        self.assertIn('"acc_new": 0.8412', packet)
        for hidden in ("SECRET-NARRATIVE", "worker-seven", "alpha"):
            self.assertNotIn(hidden, packet)

    def test_revision_packet_carries_the_earlier_refutation(self):
        self.assert_claim()
        self.run_ok("verdict", self.write("v.toml", REFUTED.format(claim="C-0001")), "--by", "f")
        self.assert_claim(GOOD_CLAIM.replace('thread = "alpha"',
                                             'thread = "alpha"\nsupersedes = "C-0001"'))
        self.assertIn("Only three seeds are shown", self.run_ok("blind", "C-0002"))


class Verdicts(LoomCase):
    def setUp(self):
        super().setUp()
        self.assert_claim()

    def test_survival_needs_distinct_attacks_and_the_weakest_point(self):
        full = SURVIVED.format(claim="C-0001")
        two = full.split("[[attack]]\nangle = \"scope\"")[0]
        self.rejected("verdict", two, "V005")
        self.rejected("verdict", full.replace('target = "weakest_point"\n', ""), "V005")
        self.rejected("verdict", full.replace('angle = "noise"', 'angle = "recompute"'), "V005")
        self.assertIn("survived 3 attacks", self.run_ok("verdict", self.write("v.toml", full)))

    def test_refutation_must_quote_real_evidence(self):
        body = REFUTED.format(claim="C-0001")
        self.rejected("verdict", body.replace('"seeds": [0, 1, 2]', '"seeds": [0]'), "V004")
        self.rejected("verdict", body.replace('cites = "E1"', 'cites = "E9"'), "V004")
        numeric = body.replace('kind = "overreach"', 'kind = "numeric_mismatch"') \
                      .replace("quote = '\"seeds\": [0, 1, 2]'\n", "")
        self.rejected("verdict", numeric, "V003")
        self.assertIn("refuted", self.run_ok("verdict", self.write("v.toml", body)))

    def test_refutation_without_counter_and_survival_with_counter(self):
        self.rejected("verdict", 'claim = "C-0001"\noutcome = "refuted"\n', "V003")
        mixed = SURVIVED.format(claim="C-0001") + REFUTED.format(claim="C-0001").split("\n\n", 1)[1]
        self.rejected("verdict", mixed, "V006")

    def test_author_cannot_judge_own_claim(self):
        draft = self.write("v.toml", SURVIVED.format(claim="C-0001"))
        code, output = self.run_loom("verdict", draft, "--by", "worker")
        self.assertEqual(code, 1, output)
        self.assertIn("V007", output)
        self.rejected("verdict", 'by = "worker"\n' + SURVIVED.format(claim="C-0001"), "V007")
        self.run_ok("verdict", draft, "--by", "someone-else")

    def test_one_verdict_per_claim(self):
        self.run_ok("verdict", self.write("v.toml", SURVIVED.format(claim="C-0001")))
        self.rejected("verdict", REFUTED.format(claim="C-0001"), "V001")

    def test_unknown_claim(self):
        self.rejected("verdict", SURVIVED.format(claim="C-0099"), "V001")


class StatesAndDelta(LoomCase):
    def refute(self, claim):
        self.run_ok("verdict", self.write("v.toml", REFUTED.format(claim=claim)), "--by", "f")

    def survive(self, claim):
        self.run_ok("verdict", self.write("v.toml", SURVIVED.format(claim=claim)), "--by", "f")

    def revise(self, previous):
        self.assert_claim(GOOD_CLAIM.replace('thread = "alpha"',
                                             f'thread = "alpha"\nsupersedes = "{previous}"'))

    def test_supersedes_must_name_a_refuted_claim(self):
        self.assert_claim()
        body = GOOD_CLAIM.replace('thread = "alpha"', 'thread = "alpha"\nsupersedes = "C-0001"')
        self.rejected("assert", body, "L010")
        self.rejected("assert", body.replace("C-0001", "C-0042"), "L010")

    def test_delta_shows_survivors_once(self):
        self.assert_claim()
        self.survive("C-0001")
        first = self.run_ok("delta")
        self.assertIn("### C-0001 · alpha", first)
        self.assertIn("1 newly survived", first)
        self.run_ok("ack")
        second = self.run_ok("delta")
        self.assertIn("0 newly survived", second)
        self.assertNotIn("### C-0001", second)
        self.assertIn("### C-0001", self.run_ok("delta", "--all"))

    def test_refuted_claims_do_not_reach_the_researcher(self):
        self.assert_claim()
        self.refute("C-0001")
        delta = self.run_ok("delta")
        self.assertIn("0 newly survived", delta)
        self.assertIn("Refuted, awaiting revision (1): C-0001", delta)
        self.assertIn("overreach", self.run_ok("inbox", "alpha"))

    def test_three_refutations_make_a_thread_stuck(self):
        self.assert_claim()
        self.refute("C-0001")
        self.revise("C-0001")
        self.refute("C-0002")
        self.assertNotIn("### Stuck", self.run_ok("delta"))
        self.revise("C-0002")
        self.refute("C-0003")
        delta = self.run_ok("delta")
        self.assertIn("### Stuck · alpha", delta)
        self.assertIn("C-0001 → C-0002 → C-0003", delta)
        self.run_ok("resolve", "C-0003", "--continue", "-m", "one more round")
        self.assertNotIn("### Stuck", self.run_ok("delta"))

    def test_conflict_puts_both_claims_in_front_of_the_researcher(self):
        self.assert_claim()
        self.survive("C-0001")
        self.assert_claim(GOOD_CLAIM.replace('thread = "alpha"', 'thread = "beta"'), by="other")
        conflict = textwrap.dedent('''\
            claim = "C-0002"
            outcome = "refuted"

            [[counter]]
            kind = "conflict"
            conflicts_with = "C-0001"
            argument = "Both claims cannot hold at once given how each one is worded here."
            ''')
        self.run_ok("verdict", self.write("v.toml", conflict), "--by", "f")
        delta = self.run_ok("delta")
        self.assertIn("### Conflict · C-0002 (beta) vs C-0001 (alpha)", delta)
        status = json.loads(self.run_ok("status", "--json"))
        self.assertEqual(status["counts"]["conflict"], 2)
        self.run_ok("resolve", "C-0001", "--uphold")
        self.run_ok("resolve", "C-0002", "--retract")
        self.assertNotIn("### Conflict", self.run_ok("delta"))

    def test_flags_and_directives(self):
        self.run_ok("flag", "gamma", "Stop at 1.5 or sweep further?")
        self.assertIn("### Flag · gamma · F-0001", self.run_ok("delta"))
        self.run_ok("direct", "gamma", "Sweep two more values.", "--closes", "F-0001")
        self.assertNotIn("### Flag", self.run_ok("delta"))
        self.assertIn("Sweep two more values.", self.run_ok("inbox", "gamma"))

    def test_html_delta_is_self_contained_and_escaped(self):
        body = GOOD_CLAIM.replace("Toy dataset,", "Toy <script>alert(1)</script> dataset,")
        self.assert_claim(body)
        self.survive("C-0001")
        target = self.root / "delta.html"
        self.run_ok("delta", "--html", str(target))
        page = target.read_text()
        self.assertIn("<!doctype html>", page)
        self.assertNotIn("<script>alert(1)</script>", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertNotIn("http://", page)
        self.assertNotIn("https://", page)

    def test_pending_and_show(self):
        self.assert_claim()
        self.assertIn("C-0001", self.run_ok("pending"))
        shown = self.run_ok("show", "C-0001")
        self.assertIn("SECRET-NARRATIVE", shown)  # the researcher may read the narrative
        self.survive("C-0001")
        self.assertIn("No claims are waiting", self.run_ok("pending"))

    def test_store_is_found_from_a_subdirectory_and_via_env(self):
        nested = self.root / "threads" / "alpha"
        nested.mkdir(parents=True)
        os.chdir(nested)
        self.run_ok("status")
        with tempfile.TemporaryDirectory() as elsewhere:
            os.chdir(elsewhere)
            code, output = self.run_loom("status")
            self.assertEqual(code, 2)
            os.environ["LOOM_HOME"] = str(self.root)
            try:
                self.run_ok("status")
            finally:
                os.environ.pop("LOOM_HOME")
                os.chdir(self.root)


if __name__ == "__main__":
    unittest.main()
