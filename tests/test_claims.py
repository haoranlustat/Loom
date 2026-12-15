"""Tests for Loom's optional claims verification store (`skills/loom/scripts/claims.py`).

Standard library only (Python 3.11+):
  PYTHONDONTWRITEBYTECODE=1 python3 -W default -m unittest tests/test_claims.py -v

Covers claim filing, evidence freezing, arithmetic/grounding anti-cheat (`[[derived]]`),
blind checking (`[[attack]]` uniqueness, verdicts), delta/HTML views, atomic/FD-safe
writes, `ack`, and strict store isolation.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from _helpers import (
    ClaimCase,
    LoomOpsTestBase,
    LoomTestBase,
    REPO_ROOT,
    claims_mod,
    loom,
)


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


class ResultIsAClaim(ClaimCase):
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


class CheckerIsBlind(ClaimCase):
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


class ResearcherReadsTheDelta(ClaimCase):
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


class TestClaimsAtomicityAndExamples(LoomTestBase):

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


V101_METRICS = '{\n  "acc_new": 0.8412,\n  "acc_old": 0.8382,\n  "std": 0.0077,\n  "hits": 3,\n  "total": 4\n}\n'

BASE_CLAIM = textwrap.dedent('''\
    thread = "alpha"
    assertion = "The new model reaches 84.12% accuracy, 0.30 points above the old one (83.82%)."
    scope = "Toy dataset, three seeds, default hyperparameters."
    weakest_point = "Three seeds may not separate a 0.30 point gap from noise."

    [[evidence]]
    path = "metrics.json"
    quote = '"acc_new": 0.8412'

    [[derived]]
    value = "0.30"
    from = "84.12 - 83.82"
    ''')

DISTINCT_SURVIVED = textwrap.dedent('''\
    claim = "{c}"
    outcome = "survived"

    [[attack]]
    tried = "Recomputed the stated accuracy difference directly from E1."
    found = "84.12 minus 83.82 equals 0.30 percentage points, matching the assertion."

    [[attack]]
    tried = "Checked whether the declared scope omits any condition present in E1."
    found = "The dataset, seed count, and default hyperparameters match E1 with no extra claim."

    [[attack]]
    tried = "Evaluated the author's weakest point on whether 0.30 points exceeds run variance."
    found = "The stated 0.30 gap is faithfully reported alongside the 0.0077 std without overclaiming."
    ''')


class TestClaimsHardening(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env_tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.env_dir = Path(self._env_tmp.name)
        self._cwd = os.getcwd()
        self._env_backup = dict(os.environ)
        os.chdir(self.root)
        for key in ("LOOM_HOME", "LOOM_NOW", "LOOM_GPU", "LOOM_GPU_POOL", "LOOM_AGENTS_FILE"):
            os.environ.pop(key, None)
        os.environ["LOOM_COOLDOWN_FILE"] = str(self.env_dir / "cooldown.json")
        os.environ["LOOM_GPU_POOL_DIR"] = str(self.env_dir / "gpus")
        (self.root / "metrics.json").write_text(V101_METRICS, encoding="utf-8")
        self.ok("init")

    def tearDown(self):
        os.chdir(self._cwd)
        os.environ.clear()
        os.environ.update(self._env_backup)
        self._env_tmp.cleanup()
        self._tmp.cleanup()

    def run_loom(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = loom.main(list(argv))
        return code, out.getvalue()

    def ok(self, *argv: str) -> str:
        code, output = self.run_loom(*argv)
        self.assertEqual(code, 0, output)
        return output

    def write_file(self, body: str, name: str = "draft.toml") -> str:
        (self.root / name).write_text(body, encoding="utf-8")
        return name

    def claim_with_derived(self, assertion_num: str, value: str, expr: str) -> str:
        return textwrap.dedent(f'''\
            thread = "alpha"
            assertion = "The new model achieves {assertion_num} on the evaluation split."
            scope = "Toy dataset, three seeds, default hyperparameters."
            weakest_point = "Three seeds may not separate a small accuracy gap from noise."

            [[evidence]]
            path = "metrics.json"
            quote = '"acc_new": 0.8412'

            [[derived]]
            value = "{value}"
            from = "{expr}"
            ''')

    # ------------------------------------------------------------------
    # P1 #2: arithmetic gate (NaN, Inf, OverflowError, literal fabrication)
    # ------------------------------------------------------------------

    def test_p1_2_blocks_nan_inf_overflow_complex_and_pure_literal_fabrication(self):
        bad_cases = [
            ("nan_bypass", "99.9%", "99.9%", "1e308 * 10 - 1e308 * 10", "cannot evaluate"),
            ("inf_result", "99.9%", "inf", "1e308 * 10", "cannot evaluate"),
            ("nan_target", "84.12%", "nan", "84.12", "finite"),
            ("inf_target", "84.12%", "1e500", "84.12", "finite"),
            ("int_pow_overflow", "99.9%", "99.9%", "10000000000000000000000000000000000000000 ** 10",
             "cannot evaluate"),
            ("float_pow_overflow", "99.9%", "99.9%", "1e308 ** 2", "cannot evaluate"),
            ("complex_power", "99.9%", "99.9%", "(-1) ** 0.5", "cannot evaluate"),
            ("pure_integer_ratio", "99.9%", "99.9%", "999 / 10", "references no number from any evidence slice"),
            ("scientific_smuggle", "99.9%", "99.9%", "999e-1", "appears in no evidence slice"),
            ("unit_mul_no_rounding_cheat", "99.9%", "99.9%", "999 / 10 * 1",
             "references no number from any evidence slice"),
        ]
        for label, assertion_num, value, expr, expected_msg in bad_cases:
            with self.subTest(case=label):
                draft = self.write_file(self.claim_with_derived(assertion_num, value, expr), f"{label}.toml")
                code, out = self.run_loom("assert", draft)
                self.assertEqual(code, 1, f"{label} should be rejected (exit 1), got {code}: {out}")
                self.assertIn(expected_msg, out, f"{label} missing expected error fragment: {out}")

        # Standalone safe_eval checks
        with self.assertRaises(ValueError):
            claims_mod.safe_eval("1e308 * 10 - 1e308 * 10")
        with self.assertRaises(ValueError):
            claims_mod.safe_eval("1e308 * 10")
        with self.assertRaises(OverflowError):
            claims_mod.safe_eval("10000000000000000000000000000000000000000 ** 10")
        self.assertAlmostEqual(claims_mod.safe_eval("mean(1, 2, 3) * 2"), 4.0)

    def test_p1_2_allows_legitimate_evidence_grounded_derived_expressions(self):
        # Decimal grounded + scaling constant (100)
        draft_scale = self.write_file(self.claim_with_derived("0.77 points", "0.77", "0.0077 * 100"), "scale.toml")
        self.assertIn("C-0001 asserted", self.ok("assert", draft_scale))

        # Integer ratio where BOTH integers (3 and 4) are actually present in evidence
        draft_ratio = self.write_file(self.claim_with_derived("75.0%", "75.0%", "3 / 4 * 100"), "ratio.toml")
        self.assertIn("C-0002 asserted", self.ok("assert", draft_ratio))

    # ------------------------------------------------------------------
    # P1 #3: duplicate [[attack]] rejection in cmd_verdict
    # ------------------------------------------------------------------

    def test_p1_3_rejects_duplicate_and_near_duplicate_attacks(self):
        self.ok("assert", self.write_file(BASE_CLAIM, "claim.toml"))

        # Exact copy-paste x3
        dup_attack = (
            '\n[[attack]]\n'
            'tried = "Recomputed the stated accuracy difference from E1."\n'
            'found = "84.12 minus 83.82 is 0.30 percentage points as stated."\n'
        )
        exact_dup = 'claim = "C-0001"\noutcome = "survived"\n' + dup_attack * 3
        code, out = self.run_loom("verdict", self.write_file(exact_dup, "v_exact.toml"))
        self.assertEqual(code, 1, out)
        self.assertIn("duplicates attack #1", out)

        # Case + extra whitespace + trailing punctuation disguise
        disguised_dup = textwrap.dedent('''\
            claim = "C-0001"
            outcome = "survived"

            [[attack]]
            tried = "Recomputed the stated accuracy difference from E1."
            found = "84.12 minus 83.82 is 0.30 percentage points as stated."

            [[attack]]
            tried = "recomputed   THE stated accuracy difference from e1"
            found = "Checked once more and still got 0.30 percentage points."

            [[attack]]
            tried = "Verified that the declared scope matches the metrics file E1."
            found = "All conditions listed in scope appear inside E1 without overreach."
            ''')
        code, out = self.run_loom("verdict", self.write_file(disguised_dup, "v_disguised.toml"))
        self.assertEqual(code, 1, out)
        self.assertIn("duplicates attack #1", out)

        # 3 genuinely distinct attacks succeed
        out = self.ok("verdict", self.write_file(DISTINCT_SURVIVED.format(c="C-0001"), "v_ok.toml"))
        self.assertIn("C-0001 survived 3 attacks", out)

    # ------------------------------------------------------------------
    # P1 #4: corrupt / non-dict / non-UTF-8 claim, verdict, log, seen JSON
    # ------------------------------------------------------------------

    def test_p1_4_corrupt_claim_verdict_log_and_seen_return_clean_error(self):
        self.ok("assert", self.write_file(BASE_CLAIM, "claim.toml"))
        self.ok("verdict", self.write_file(DISTINCT_SURVIVED.format(c="C-0001"), "v_ok.toml"))

        claim_file = self.root / ".loom" / "claims" / "C-0001.json"
        verdict_file = self.root / ".loom" / "verdicts" / "C-0001.json"
        log_file = self.root / ".loom" / "log.jsonl"
        seen_file = self.root / ".loom" / "seen.json"

        orig_claim = claim_file.read_bytes()
        orig_verdict = verdict_file.read_bytes()
        orig_log = log_file.read_bytes()

        # 1. Corrupt claim JSON variants: invalid JSON, non-dict, missing keys, invalid UTF-8, empty while referenced
        for label, raw, frag in (
            ("claim_invalid_json", b"{corrupt", "corrupted"),
            ("claim_non_dict", b"[]", "expected a json object"),
            ("claim_missing_keys", b'{"id": "C-0001"}', "missing or invalid claim fields"),
            ("claim_bad_utf8", b"\xff\xfe", "corrupted"),
            ("claim_empty_orphan", b"", "missing or corrupt claim/verdict"),
        ):
            with self.subTest(case=label):
                try:
                    claim_file.write_bytes(raw)
                    code, out = self.run_loom("delta")
                    self.assertEqual(code, 2, f"{label} expected exit 2, got {code}: {out}")
                    self.assertIn("loom:", out.lower())
                    self.assertIn(frag, out.lower())
                finally:
                    claim_file.write_bytes(orig_claim)

        # 2. Corrupt verdict JSON variants: invalid JSON, non-dict, missing keys, invalid UTF-8
        for label, raw, frag in (
            ("verdict_invalid_json", b"{corrupt", "corrupted"),
            ("verdict_non_dict", b"[]", "expected a json object"),
            ("verdict_missing_keys", b'{"claim": "C-0001"}', "missing or invalid verdict fields"),
            ("verdict_bad_utf8", b"\xff\xfe", "corrupted"),
        ):
            with self.subTest(case=label):
                try:
                    verdict_file.write_bytes(raw)
                    code, out = self.run_loom("delta")
                    self.assertEqual(code, 2, f"{label} expected exit 2, got {code}: {out}")
                    self.assertIn("loom:", out.lower())
                    self.assertIn(frag, out.lower())
                finally:
                    verdict_file.write_bytes(orig_verdict)

        # 3. Corrupt log.jsonl variants: non-dict JSONL line, invalid UTF-8
        for label, raw, frag in (
            ("log_non_dict_line", b"[]\n", "expected a json object"),
            ("log_bad_utf8", b"\xff\xfe\n", "corrupted"),
        ):
            with self.subTest(case=label):
                try:
                    log_file.write_bytes(raw)
                    code, out = self.run_loom("delta")
                    self.assertEqual(code, 2, f"{label} expected exit 2, got {code}: {out}")
                    self.assertIn("loom:", out.lower())
                    self.assertIn(frag, out.lower())
                finally:
                    log_file.write_bytes(orig_log)

        # 4. Corrupt seen.json variants: bool seq, non-dict, invalid UTF-8
        for label, raw, frag in (
            ("seen_bool_seq", b'{"seq": true}\n', "corrupted"),
            ("seen_non_dict", b"[]\n", "corrupted"),
            ("seen_bad_utf8", b"\xff\xfe", "corrupted"),
        ):
            with self.subTest(case=label):
                try:
                    seen_file.write_bytes(raw)
                    code, out = self.run_loom("delta")
                    self.assertEqual(code, 2, f"{label} expected exit 2, got {code}: {out}")
                    self.assertIn("loom:", out.lower())
                    self.assertIn(frag, out.lower())
                finally:
                    seen_file.unlink(missing_ok=True)

        # 5. Non-UTF-8 draft TOML cleanly reports ClaimError (exit 2)
        bad_toml = self.root / "bad_utf8.toml"
        bad_toml.write_bytes(b"\xff\xfe")
        code, out = self.run_loom("assert", str(bad_toml))
        self.assertEqual(code, 2, out)
        self.assertIn("loom: cannot read", out.lower())

        # Restored store still works cleanly
        self.assertIn("## C-0001 · alpha", self.ok("delta"))

    # ------------------------------------------------------------------
    # P2 #1a: cmd_assert cleans up reserved claim file if evidence copy fails
    # ------------------------------------------------------------------

    def test_p2_1a_cmd_assert_cleans_up_reserved_claim_on_binary_copy_failure(self):
        binary_file = self.root / "plot.bin"
        binary_file.write_bytes(b"\x89PNG\r\n\x1a\n\xff\x00\xfe")
        draft = self.write_file(textwrap.dedent('''\
            thread = "alpha"
            assertion = "The diagnostic plot confirms smooth convergence across runs."
            scope = "Toy dataset, three seeds, default hyperparameters."
            weakest_point = "Visual inspection alone does not quantify tail variance."

            [[evidence]]
            path = "plot.bin"
            '''), "bin_claim.toml")

        with mock.patch.object(claims_mod.shutil, "copyfile", side_effect=OSError("simulated disk full")):
            code, out = self.run_loom("assert", draft)

        self.assertEqual(code, 2, out)
        self.assertIn("simulated disk full", out)
        self.assertEqual(list((self.root / ".loom" / "claims").glob("C-*.json")), [])
        self.assertFalse((self.root / ".loom" / "evidence" / "C-0001").exists())

        # Retry succeeds cleanly and reclaims C-0001
        self.assertIn("C-0001 asserted", self.ok("assert", draft))
        self.assertTrue((self.root / ".loom" / "claims" / "C-0001.json").is_file())

    # ------------------------------------------------------------------
    # P2 #1b: cmd_ack uses max event seq so blank lines in log.jsonl do not stall delta
    # ------------------------------------------------------------------

    def test_p2_1b_cmd_ack_handles_blank_lines_in_log_jsonl(self):
        self.ok("assert", self.write_file(BASE_CLAIM, "claim.toml"))
        log_file = self.root / ".loom" / "log.jsonl"
        # Inject two blank lines before the verdict event so verdict lands at seq=4 while len(events)==2
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write("\n\n")
        self.ok("verdict", self.write_file(DISTINCT_SURVIVED.format(c="C-0001"), "v_ok.toml"))

        events = claims_mod.ClaimStore(str(self.root)).events()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[-1]["seq"], 4)

        self.assertIn("## C-0001 · alpha", self.ok("delta"))
        self.ok("ack")

        seen = json.loads((self.root / ".loom" / "seen.json").read_text(encoding="utf-8"))
        self.assertEqual(seen["seq"], 4)

        after_ack = self.ok("delta")
        self.assertIn("No claim has survived falsification since your last ack.", after_ack)
        self.assertNotIn("## C-0001", after_ack)
        self.assertIn("## C-0001 · alpha", self.ok("delta", "--all"))


class TestClaimsStoreIsolation(LoomOpsTestBase):

    def test_claims_never_hijacks_home_dot_loom_and_handles_bom_and_portable_html(self):
        # Create global ~/.loom/gpus (like Loom itself does in production).
        (self.fake_home / ".loom" / "gpus").mkdir(parents=True)
        elsewhere = self.fake_home / "random_project"
        elsewhere.mkdir()
        os.chdir(elsewhere)
        with self.assertRaises(claims_mod.ClaimError):
            claims_mod.ClaimStore()
        os.chdir(self.root)

        # Symlinked .loom rejected by ClaimStore and ensure_store.
        bad_proj = self.root / "bad_claim_proj"
        bad_proj.mkdir()
        (bad_proj / ".loom").symlink_to(self.env_dir)
        with self.assertRaises(claims_mod.ClaimError):
            claims_mod.ClaimStore(str(bad_proj))
        with self.assertRaises(claims_mod.ClaimError):
            claims_mod.ensure_store(bad_proj)

        # UTF-8 BOM TOML draft + portable HTML rendering.
        t = self.make_thread("t_claim_bom")
        (t / "eval.txt").write_text("accuracy = 91.50%\n", encoding="utf-8")
        draft = t / "draft.toml"
        draft.write_bytes((
            '\ufeffthread = "t_claim_bom"\n'
            'assertion = "Model reaches 91.50% accuracy on eval."\n'
            'scope = "Single dev evaluation split with fixed seed."\n'
            'weakest_point = "Single seed may overstate true stability across runs."\n'
            '[[evidence]]\n'
            f'path = "{t / "eval.txt"}"\n'
        ).encode("utf-8"))
        self.ok("assert", "--home", str(t), str(draft))
        html_out = claims_mod.render_html({
            "generated": "2026-04-05T09:30:00Z", "all": True,
            "survived": [], "stuck": [], "count": {"asserted": 1, "refuted": 0, "survived": 0},
        })
        self.assertIn("5 April 2026, 09:30 UTC", html_out)

        # safe_eval exponent cap (<= 10) and short-scope/weakest_point dodge rejection.
        self.assertEqual(claims_mod.safe_eval("2 ** 10"), 1024.0)
        with self.assertRaises(ValueError):
            claims_mod.safe_eval("2 ** 11")
        probs, _ = claims_mod.check_claim({
            "thread": "t1", "assertion": "Accuracy is 91.50%.",
            "scope": "too short", "weakest_point": "short",
            "evidence": [{"path": str(t / "eval.txt")}],
        })
        self.assertTrue(any("says too little" in p for p in probs), probs)


if __name__ == "__main__":
    unittest.main()
