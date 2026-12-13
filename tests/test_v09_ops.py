"""End-to-end tests for Loom v0.9.0 Track 3: doctor codex_hooks health, manifest 0.9.0, and docs sync.

Standard library only (Python 3.11+):
    python3 -W default -m unittest tests/test_v09_ops.py -v
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v09_ops_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")
hooks_mod = loom._hooks


class V09OpsBase(unittest.TestCase):
    limits = "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env_tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.env_dir = Path(self._env_tmp.name).resolve()
        self._cwd = os.getcwd()
        self._env_backup = dict(os.environ)
        os.chdir(self.root)
        for key in (
            "LOOM_HOME", "LOOM_NOW", "LOOM_GPU", "LOOM_GPU_POOL",
            "LOOM_COOLDOWN_SECONDS", "LOOM_AGENTS_FILE", "LOOM_GPU_IGNORE_UTIL",
            "LOOM_CYCLE_AGENT", "LOOM_CYCLE_STARTED", "LOOM_CYCLE_GPU",
            "LOOM_CYCLE_MODE", "LOOM_CYCLE_TOKENS_IN", "LOOM_CYCLE_TOKENS_OUT",
            "LOOM_API_BASE", "LOOM_API_KEY", "CODEX_HOME",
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


class TestDoctorCodexHooks(V09OpsBase):
    def test_doctor_codex_hooks_uninstalled_healthy_and_stale(self):
        t = self.make_thread("t_codex")

        # 1. Uninstalled -> warn with actionable install hint, exit 0
        with mock.patch("subprocess.run", side_effect=AssertionError("doctor must not spawn subprocesses")):
            j0 = json.loads(self.ok("doctor", str(t), "--json"))
        self.assertTrue(j0["ok"])
        by0 = {c["name"]: c for c in j0["checks"]}
        self.assertIn("claude_hooks", by0)
        self.assertIn("codex_hooks", by0)
        self.assertIn("antigravity_hooks", by0)
        cx0 = by0["codex_hooks"]
        self.assertEqual(cx0["status"], "warn")
        self.assertEqual(cx0["project"], [])
        self.assertEqual(cx0["user"], [])
        self.assertEqual(cx0["stale"], [])
        self.assertIn("loom hooks install --client codex", cx0["detail"])

        # 2. Healthy project install via real CLI -> ok, stale == []
        self.ok("hooks", "install", "--client", "codex", "--scope", "project", "--home", str(t))
        proj_codex = t / ".codex" / "hooks.json"
        self.assertTrue(proj_codex.is_file())
        with mock.patch("subprocess.run", side_effect=AssertionError("doctor must not spawn subprocesses")):
            j1 = json.loads(self.ok("doctor", str(t), "--json"))
        cx1 = {c["name"]: c for c in j1["checks"]}["codex_hooks"]
        self.assertEqual(cx1["status"], "ok")
        self.assertEqual(cx1["project"], ["PreToolUse", "Stop", "SessionStart"])
        self.assertEqual(cx1["stale"], [])

        # 3. Stale script via CODEX_HOME user hooks -> warn + stale populated (even while project hook is healthy!)
        custom_codex_home = self.env_dir / "codex_home"
        os.environ["CODEX_HOME"] = str(custom_codex_home)
        missing_script = str(self.env_dir / "deleted_codex" / "skills" / "loom" / "scripts" / "hooks.py")
        hooks_mod.install_codex_hooks(custom_codex_home / "hooks.json", script_path=Path(missing_script))

        with mock.patch("subprocess.run", side_effect=AssertionError("doctor must not spawn subprocesses")):
            code, j2_raw, stderr = self.run_loom("doctor", str(t), "--json")
            text_out = self.ok("doctor", str(t))
        self.assertEqual(code, 0, stderr)
        j2 = json.loads(j2_raw)
        self.assertTrue(j2["ok"])
        cx2 = {c["name"]: c for c in j2["checks"]}["codex_hooks"]
        self.assertEqual(cx2["status"], "warn")
        self.assertEqual(cx2["stale"], [missing_script])
        self.assertIn("stale hook script missing on disk", cx2["detail"])
        self.assertIn("loom hooks install --client codex", cx2["detail"])
        self.assertIn("codex_hooks", text_out)


class TestV09ManifestAndDocs(unittest.TestCase):
    def test_plugin_manifest_090_and_readme_invariants(self):
        plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        parts = tuple(int(p) for p in plugin["version"].split("."))
        self.assertGreaterEqual(parts, (0, 9, 0))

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
        self.assertIn("--client codex", readme)
        self.assertIn("loom check --verify --json", readme)
        self.assertIn("loom status --json", readme)
        self.assertIn("line-range read_file", readme)

        arch = (REPO_ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
        self.assertIn("Triple-Client", arch)
        self.assertIn("apply_patch", arch)
        self.assertIn("loom check --json", arch)
        self.assertIn("loom status --json", arch)
        self.assertIn("line-range", arch)

        skill = (REPO_ROOT / "skills" / "loom" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("--client codex", skill)
        self.assertIn("line-range read_file", skill)


if __name__ == "__main__":
    unittest.main()
