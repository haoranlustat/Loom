"""End-to-end tests for Loom v0.7.0 Ops & Docs slice: token telemetry, doctor aliases, and docs sync.

Standard library only (Python 3.11+):
    python3 -W default -m unittest tests/test_v07_ops.py -v
"""
from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v07_ops_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")


class V07OpsBase(unittest.TestCase):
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
            "LOOM_CYCLE_MODE", "LOOM_CYCLE_TOKENS_IN", "LOOM_CYCLE_TOKENS_OUT",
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

    def make_thread(self, name: str, *, config_text: str | None = None, seal: bool = True) -> Path:
        folder = self.root / name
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


class TestTokenTelemetryReportAndHistory(V07OpsBase):
    def test_report_token_columns_csv_order_coercion_and_summary_footer(self):
        t1 = self.make_thread("t_tok")
        for rec in (
            {
                "n": 1, "ts": "2026-12-13T01:00:00Z", "kind": "principle",
                "note": "API cycle 1.", "disk": 40, "next": "n1",
                "agent": "deepseek", "duration_s": 5.0, "gpu": "0",
                "tokens_in": 1200, "tokens_out": 350,
            },
            {
                "n": 2, "ts": "2026-12-13T01:01:00Z", "kind": "detail",
                "note": "API cycle 2 with string int and zero.", "disk": 40, "next": "n2",
                "agent": "anthropic", "tokens_in": "800", "tokens_out": 0,
            },
            {
                "n": 3, "ts": "2026-12-13T01:02:00Z", "kind": "stepback",
                "note": "Malformed token values ignored.", "disk": 40, "next": "n3",
                "tokens_in": True, "tokens_out": -50,
            },
            {
                "n": 4, "ts": "2026-12-13T01:03:00Z", "kind": "detail",
                "note": "More malformed values ignored.", "disk": 40, "next": "n4",
                "tokens_in": 12.5, "tokens_out": "not-int",
            },
        ):
            loom.append_jsonl(t1 / ".loom" / "cycles.jsonl", rec)

        t2 = self.make_thread("t_notok")
        loom.append_jsonl(t2 / ".loom" / "cycles.jsonl", {
            "n": 1, "ts": "2026-12-13T01:00:00Z", "kind": "principle",
            "note": "Legacy CLI cycle without tokens.", "disk": 40, "next": "m1",
        })

        # JSON report
        jdata = json.loads(self.ok("report", str(self.root), "--json"))
        by_name = {r["thread"]: r for r in jdata["threads"]}
        self.assertEqual(by_name["t_tok"]["total_tokens_in"], 2000)
        self.assertEqual(by_name["t_tok"]["total_tokens_out"], 350)
        self.assertEqual(by_name["t_notok"]["total_tokens_in"], 0)
        self.assertEqual(by_name["t_notok"]["total_tokens_out"], 0)
        self.assertEqual(jdata["summary"]["total_tokens_in"], 2000)
        self.assertEqual(jdata["summary"]["total_tokens_out"], 350)

        # CSV column order: total_tokens_in, total_tokens_out appended strictly at end
        csv_text = self.ok("report", str(self.root), "--csv")
        reader = csv.DictReader(io.StringIO(csv_text))
        self.assertEqual(reader.fieldnames[-2:], ["total_tokens_in", "total_tokens_out"])
        self.assertEqual(reader.fieldnames[-3], "total_gpu_seconds")
        self.assertEqual(reader.fieldnames[0], "thread")
        csv_by_name = {r["thread"]: r for r in reader}
        self.assertEqual(csv_by_name["t_tok"]["total_tokens_in"], "2000")
        self.assertEqual(csv_by_name["t_tok"]["total_tokens_out"], "350")
        self.assertEqual(csv_by_name["t_notok"]["total_tokens_in"], "0")
        self.assertEqual(csv_by_name["t_notok"]["total_tokens_out"], "0")

        # Text footer prints token totals when > 0, and omits cleanly when 0
        table_with = self.ok("report", str(self.root))
        self.assertIn("2000/350 tokens (in/out)", table_with)
        table_zero = self.ok("report", str(t2))
        self.assertNotIn("tokens (in/out)", table_zero)

    def test_report_corrupt_thread_includes_zero_token_columns(self):
        t_bad = self.make_thread("t_corrupt")
        (t_bad / "loom.toml").write_text("bad = [toml\n", encoding="utf-8")
        code, stdout, _err = self.run_loom("report", str(t_bad), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertEqual(data["threads"][0]["status"], "error")
        self.assertEqual(data["threads"][0]["total_tokens_in"], 0)
        self.assertEqual(data["threads"][0]["total_tokens_out"], 0)
        self.assertEqual(data["summary"]["total_tokens_in"], 0)
        self.assertEqual(data["summary"]["total_tokens_out"], 0)

    def test_history_and_log_format_tok_tag_cleanly(self):
        t = self.make_thread("t_hist")
        for rec in (
            {
                "n": 1, "ts": "2026-12-13T02:00:00Z", "kind": "principle",
                "note": "Both tokens present.", "disk": 40, "next": "a1",
                "agent": "deepseek", "duration_s": 4.2, "gpu": "0",
                "tokens_in": 1500, "tokens_out": 420,
            },
            {
                "n": 2, "ts": "2026-12-13T02:01:00Z", "kind": "detail",
                "note": "Only tokens_in present.", "disk": 40, "next": "a2",
                "tokens_in": 500,
            },
            {
                "n": 3, "ts": "2026-12-13T02:02:00Z", "kind": "detail",
                "note": "Only tokens_out present.", "disk": 40, "next": "a3",
                "tokens_out": 77,
            },
            {
                "n": 4, "ts": "2026-12-13T02:03:00Z", "kind": "stepback",
                "note": "Invalid or missing tokens.", "disk": 40, "next": "a4",
                "tokens_in": False, "tokens_out": -1,
            },
        ):
            loom.append_jsonl(t / ".loom" / "cycles.jsonl", rec)

        out = self.ok("history", "--home", str(t), "--last", "0")
        log_out = self.ok("log", "--home", str(t), "--last", "0")
        self.assertEqual(out, log_out)
        lines = [ln for ln in out.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 4)
        self.assertIn("tok:1500/420", lines[0])
        self.assertIn("[4.2s]", lines[0])
        self.assertIn("gpu:0", lines[0])
        self.assertIn("tok:500/0", lines[1])
        self.assertIn("tok:0/77", lines[2])
        self.assertNotIn("tok:", lines[3])


class TestDoctorUserAliasesAndDocsSync(V07OpsBase):
    def test_doctor_user_aliases_lists_sorted_names_without_leaking_secrets(self):
        t = self.make_thread("t_doc")

        # Absent agents.toml -> aliases == []
        data_missing = json.loads(self.ok("doctor", str(t), "--json"))
        ua_missing = {c["name"]: c for c in data_missing["checks"]}["user_aliases"]
        self.assertEqual(ua_missing["status"], "ok")
        self.assertEqual(ua_missing["aliases"], [])

        # Valid agents.toml with secret api_key -> sorted aliases listed, zero secret leaks
        agents_file = Path(os.environ["LOOM_AGENTS_FILE"])
        agents_file.write_text(
            '[zeta]\napi_base = "https://example.invalid/v1"\n'
            'model = "m-z"\napi_key = "sk-zeta-secret-99999"\n\n'
            '[alpha]\ncmd = "echo alpha"\n',
            encoding="utf-8",
        )
        jout = self.ok("doctor", str(t), "--json")
        tout = self.ok("doctor", str(t))
        for secret_frag in ("sk-zeta-secret-99999", "sk-zeta"):
            self.assertNotIn(secret_frag, jout)
            self.assertNotIn(secret_frag, tout)
        ua_ok = {c["name"]: c for c in json.loads(jout)["checks"]}["user_aliases"]
        self.assertEqual(ua_ok["status"], "ok")
        self.assertEqual(ua_ok["aliases"], ["alpha", "zeta"])
        self.assertIn("alpha, zeta", ua_ok["detail"])

        # Corrupt agents.toml -> fail and aliases == []
        agents_file.write_text('api_key = "sk-broken-42\n', encoding="utf-8")
        code, jerr, _stderr = self.run_loom("doctor", str(t), "--json")
        self.assertEqual(code, 1)
        self.assertNotIn("sk-broken-42", jerr)
        ua_bad = {c["name"]: c for c in json.loads(jerr)["checks"]}["user_aliases"]
        self.assertEqual(ua_bad["status"], "fail")
        self.assertEqual(ua_bad["aliases"], [])

    def test_plugin_manifest_070_and_readme_invariants(self):
        plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        parts = tuple(int(p) for p in plugin["version"].split("."))
        self.assertGreaterEqual(parts, (0, 7, 0))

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
        self.assertIn("loom run --dry-run", readme)
        self.assertIn("--mode accept-edits", readme)


if __name__ == "__main__":
    unittest.main()
