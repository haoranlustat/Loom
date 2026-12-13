"""Regression tests for Loom v1.0.1 claims hardening in `skills/loom/scripts/claims.py`.

Standard library only (Python 3.11+):
  python3 -W default -m unittest tests/test_v101_claims.py -v

Covers all v1.0.1 Fix Track B findings:
  - P1 #2: IEEE-754 NaN/Inf bypass, OverflowError crash, complex result, scientific-notation
           smuggling, and pure-literal ratio fabrication (`999 / 10`) in `check_claim` / `safe_eval`
  - P1 #3: Duplicate normalized `[[attack]]` rejection in `cmd_verdict`
  - P1 #4: Corrupt / non-dict / invalid-UTF-8 / missing-field claim, verdict, log, and seen JSON
           handling in `ClaimStore` and `build_view` (clean `ClaimError` exit 2, never KeyError/TypeError)
  - P2 #1a: `cmd_assert` cleanup of reserved `C-XXXX.json` and `evidence/C-XXXX/` on copy failure
  - P2 #1b: `cmd_ack` recording max event `seq` rather than `len(events)` when `log.jsonl` has blank lines
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v101_claims_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")
claims_mod = loom._claims

METRICS = '{\n  "acc_new": 0.8412,\n  "acc_old": 0.8382,\n  "std": 0.0077,\n  "hits": 3,\n  "total": 4\n}\n'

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


class TestV101ClaimsHardening(unittest.TestCase):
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
        (self.root / "metrics.json").write_text(METRICS, encoding="utf-8")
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


if __name__ == "__main__":
    unittest.main()
