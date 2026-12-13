"""Unit and integration tests for Loom v1.0.0 Core & CI Track.

Standard library only (Python 3.11+): python3 -W default -m unittest tests/test_v10_core.py -v
Covers:
  1. Version bump to 1.0.0
  2. Strict `loom.toml` unknown top-level/section key rejection with actionable hints
     (resources.ignore, cycle.verify, [budgets], budget.max_files, fuzzy typos,
     misplaced keys, CONFIG_TEMPLATE top-level ignore, while keeping [agents] open)
  3. OpenAI reasoning/new-gen model `max_completion_tokens` (`o1`/`o3`/`o4`/`gpt-5`)
     vs standard `max_tokens` (`gpt-4o`, DeepSeek, xAI, local endpoints)
  4. `.github/workflows/ci.yml` Linux+macOS matrix and automated hygiene gate
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"
LOOM_SCRIPT = SCRIPTS / "loom.py"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v10_core_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")
agents_mod = loom._agents


class V10CoreBase(unittest.TestCase):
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
            "LOOM_CYCLE_MODE", "LOOM_CYCLE_TOKENS_IN", "LOOM_CYCLE_TOKENS_OUT",
            "LOOM_API_RETRY_DELAY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
            "DEEPSEEK_API_KEY", "XAI_API_KEY", "GEMINI_API_KEY", "LOOM_API_KEY",
        ):
            os.environ.pop(key, None)
        os.environ["LOOM_COOLDOWN_FILE"] = str(self.env_dir / "cooldown.json")
        os.environ["LOOM_GPU_POOL_DIR"] = str(self.env_dir / "gpus")
        os.environ["LOOM_AGENTS_FILE"] = str(self.env_dir / "empty_agents.toml")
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
        if config_text is not None:
            (folder / "loom.toml").write_text(config_text, encoding="utf-8")
        if seal:
            self.ok("seal", "--home", str(folder))
        return folder


class TestVersionV10(V10CoreBase):
    def test_version_is_1_0_0(self):
        semver = tuple(int(p) for p in loom.__version__.split("."))
        self.assertGreaterEqual(semver, (1, 0, 0))
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), f"loom {loom.__version__}")


class TestStrictConfigValidation(V10CoreBase):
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


class TestOpenAiReasoningMaxCompletionTokens(V10CoreBase):
    def test_uses_max_completion_tokens_classification(self):
        def mk(provider: str, base: str, model: str, max_tokens: int | None = 4096):
            return agents_mod.AgentSpec(
                label=f"{model}@{provider}", kind="api", provider=provider,
                api_base=base, api_model=model, api_key_env="OPENAI_API_KEY",
                api_style="openai", max_tokens=max_tokens, max_turns=4,
            )

        for m in ("o1", "o1-mini", "o1-preview", "o3", "o3-mini", "o3-pro", "o4-mini", "gpt-5", "gpt-5-mini", "gpt-5.1"):
            self.assertTrue(
                agents_mod._uses_max_completion_tokens(mk("openai", "https://api.openai.com/v1", m)),
                f"expected max_completion_tokens for {m}",
            )
        # Custom alias pointing directly to api.openai.com, Azure OpenAI, or explicit openai/ prefix also matches.
        self.assertTrue(
            agents_mod._uses_max_completion_tokens(mk("api", "https://api.openai.com/v1", "o3-mini")),
        )
        self.assertTrue(
            agents_mod._uses_max_completion_tokens(mk("api", "https://demo.openai.azure.com/openai/v1", "o3-mini")),
        )
        self.assertTrue(
            agents_mod._uses_max_completion_tokens(mk("api", "https://demo.openai.azure.com/openai/v1", "gpt-5")),
        )
        self.assertTrue(
            agents_mod._uses_max_completion_tokens(mk("api", "https://openrouter.ai/api/v1", "openai/o3")),
        )
        self.assertTrue(
            agents_mod._uses_max_completion_tokens(mk("api", "https://openrouter.ai/api/v1", "openai/gpt-5")),
        )
        self.assertFalse(
            agents_mod._uses_max_completion_tokens(mk("api", "https://openrouter.ai/api/v1", "openai/gpt-4o")),
        )
        # Non-reasoning OpenAI models and non-OpenAI endpoints keep legacy max_tokens.
        for prov, base, m in (
            ("openai", "https://api.openai.com/v1", "gpt-4o"),
            ("openai", "https://api.openai.com/v1", "gpt-4.1-mini"),
            ("deepseek", "https://api.deepseek.com/v1", "deepseek-reasoner"),
            ("deepseek", "https://api.deepseek.com/v1", "o3-mini"),
            ("xai", "https://api.x.ai/v1", "gpt-5"),
            ("api", "http://127.0.0.1:11434/v1", "o3-mini"),
        ):
            self.assertFalse(
                agents_mod._uses_max_completion_tokens(mk(prov, base, m)),
                f"expected max_tokens for {m}@{prov} ({base})",
            )

    def test_loop_openai_sends_max_completion_tokens_only_for_openai_reasoning_models(self):
        t = self.make_thread("t_oa_tok", config_text=self.limits, seal=True)
        os.environ["OPENAI_API_KEY"] = "sk-test-openai"
        os.environ["DEEPSEEK_API_KEY"] = "sk-test-ds"

        cases = (
            ("openai", "https://api.openai.com/v1", "o3", "OPENAI_API_KEY", 4096, "max_completion_tokens"),
            ("openai", "https://api.openai.com/v1", "o4-mini", "OPENAI_API_KEY", 2048, "max_completion_tokens"),
            ("openai", "https://api.openai.com/v1", "gpt-5", "OPENAI_API_KEY", 8192, "max_completion_tokens"),
            ("api", "https://demo.openai.azure.com/openai/v1", "o3-mini", "OPENAI_API_KEY", 4096, "max_completion_tokens"),
            ("api", "https://openrouter.ai/api/v1", "openai/o3", "OPENAI_API_KEY", 4096, "max_completion_tokens"),
            ("openai", "https://api.openai.com/v1", "gpt-4o", "OPENAI_API_KEY", 4096, "max_tokens"),
            ("deepseek", "https://api.deepseek.com/v1", "deepseek-reasoner", "DEEPSEEK_API_KEY", 4096, "max_tokens"),
            ("openai", "https://api.openai.com/v1", "o3-mini", "OPENAI_API_KEY", None, None),
        )
        for prov, base, model, key_env, max_tok, expected_key in cases:
            spec = agents_mod.AgentSpec(
                label=f"{model}@{prov}", kind="api", provider=prov,
                api_base=base, api_model=model, api_key_env=key_env,
                api_style="openai", max_tokens=max_tok, max_turns=4,
            )
            captured: list[dict] = []

            def fake_post(url, payload, headers, timeout, _cap=captured):
                _cap.append(dict(payload))
                return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

            with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_post), \
                    contextlib.redirect_stdout(io.StringIO()):
                res = agents_mod._run_api(spec, "hi", t, dict(os.environ), 10.0, lambda: False)
            self.assertTrue(res.ok, res.reason)
            self.assertEqual(len(captured), 1)
            req = captured[0]
            if expected_key is None:
                self.assertNotIn("max_tokens", req)
                self.assertNotIn("max_completion_tokens", req)
            else:
                other_key = "max_tokens" if expected_key == "max_completion_tokens" else "max_completion_tokens"
                self.assertEqual(req.get(expected_key), max_tok, f"{model}@{prov}: {req}")
                self.assertNotIn(other_key, req, f"{model}@{prov}: {req}")


class TestCiWorkflowV10(unittest.TestCase):
    def test_ci_workflow_has_linux_macos_matrix_and_hygiene_job(self):
        ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_path.is_file())
        text = ci_path.read_text(encoding="utf-8")
        for needle in (
            "hygiene:",
            "test:",
            "ubuntu-latest",
            "macos-latest",
            '"3.11"',
            '"3.12"',
            '"3.13"',
            "py_compile",
            "feature_version=(3, 11)",
            "stdlib_module_names",
            "bash -n install.sh examples/*/run.sh",
            "# Loom: One Researcher, Ten Agent Research Threads",
            "./examples/thread/run.sh",
            "./examples/claims/run.sh",
            "./examples/portfolio/run.sh",
        ):
            self.assertIn(needle, text, f"missing expected CI check: {needle}")
        # Ensure zero tabs in YAML and zero trailing whitespace.
        self.assertNotIn("\t", text)
        for lineno, line in enumerate(text.splitlines(), 1):
            self.assertEqual(line, line.rstrip(" "), f"ci.yml:{lineno} has trailing spaces")


if __name__ == "__main__":
    unittest.main()
