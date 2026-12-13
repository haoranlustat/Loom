"""End-to-end tests for Loom v0.8.0 Track 2: hook health, stale-hook doctor warnings, and docs sync.

Standard library only (Python 3.11+):
    python3 -W default -m unittest tests/test_v08_ops.py -v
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
    spec = importlib.util.spec_from_file_location(f"_test_v08_ops_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")
hooks_mod = loom._hooks


class V08OpsBase(unittest.TestCase):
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


class TestHooksHealth(V08OpsBase):
    def test_hooks_health_claude_valid_stale_loom_py_and_corrupt(self):
        settings = self.root / ".claude" / "settings.json"
        # Missing file
        self.assertEqual(hooks_mod.hooks_health(settings), {"events": [], "missing_scripts": []})

        # Corrupt JSON fails safely
        settings.parent.mkdir(parents=True, exist_ok=True)
        settings.write_text("{not-json", encoding="utf-8")
        self.assertEqual(hooks_mod.hooks_health(settings), {"events": [], "missing_scripts": []})

        # Healthy installed hooks + unrelated user hook pointing to a missing script (must be ignored!)
        settings.write_text(json.dumps({
            "hooks": {
                "PreToolUse": [{
                    "matcher": "Bash",
                    "hooks": [{"type": "command", "command": "python3 /no/such/other_tool.py"}],
                }],
            },
        }) + "\n", encoding="utf-8")
        hooks_mod.install_claude_hooks(settings)
        with mock.patch("subprocess.run", side_effect=AssertionError("hooks_health must never execute commands")):
            res = hooks_mod.hooks_health(settings, "claude")
        self.assertEqual(res, {"events": ["PreToolUse", "Stop"], "missing_scripts": []})

        # Stale script with spaces + loom.py hook form
        missing_hooks = str(self.env_dir / "moved dir" / "skills" / "loom" / "scripts" / "hooks.py")
        missing_loom = str(self.env_dir / "old_loom" / "loom.py")
        hooks_mod.install_claude_hooks(settings, script_path=Path(missing_hooks))
        data = json.loads(settings.read_text(encoding="utf-8"))
        data["hooks"]["Stop"].append({
            "hooks": [{"type": "command", "command": f"python3 '{missing_loom}' hooks stop"}],
        })
        settings.write_text(json.dumps(data) + "\n", encoding="utf-8")

        res_stale = hooks_mod.hooks_health(settings, client="claude")
        self.assertEqual(res_stale["events"], ["PreToolUse", "Stop"])
        self.assertEqual(res_stale["missing_scripts"], sorted([missing_hooks, missing_loom]))

        # Malformed unclosed quote in command does not crash shlex.split
        data["hooks"]["PreToolUse"][0]["hooks"][0]["command"] = "python3 '/unclosed/scripts/hooks.py pre-tool-use"
        settings.write_text(json.dumps(data) + "\n", encoding="utf-8")
        res_unclosed = hooks_mod.hooks_health(settings)
        self.assertIn("PreToolUse", res_unclosed["events"])

    def test_hooks_health_antigravity_valid_stale_and_disabled(self):
        cfg_path = self.root / ".agents" / "hooks.json"
        self.assertEqual(
            hooks_mod.hooks_health(cfg_path, "antigravity"),
            {"events": [], "missing_scripts": []},
        )

        # Healthy Antigravity install
        hooks_mod.install_antigravity_hooks(cfg_path)
        res_ok = hooks_mod.hooks_health(cfg_path, client="antigravity")
        self.assertEqual(res_ok, {"events": ["PreToolUse", "Stop"], "missing_scripts": []})

        # Stale Antigravity install (moved scripts/hooks.py)
        missing_script = str(self.env_dir / "deleted_repo" / "skills" / "loom" / "scripts" / "hooks.py")
        hooks_mod.install_antigravity_hooks(cfg_path, script_path=Path(missing_script))
        res_stale = hooks_mod.hooks_health(cfg_path, "antigravity")
        self.assertEqual(res_stale["events"], ["PreToolUse", "Stop"])
        self.assertEqual(res_stale["missing_scripts"], [missing_script])

        # Disabled ("enabled": false) reports empty events & empty missing_scripts
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw["loom"]["enabled"] = False
        cfg_path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
        self.assertEqual(
            hooks_mod.hooks_health(cfg_path, "antigravity"),
            {"events": [], "missing_scripts": []},
        )


class TestDoctorStaleHookWarnings(V08OpsBase):
    def test_doctor_warns_on_stale_claude_and_antigravity_hooks(self):
        t = self.make_thread("t_stale")

        # 1. Healthy installs -> both ok with stale == []
        self.ok("hooks", "install", "--client", "claude", "--scope", "project", "--home", str(t))
        self.ok("hooks", "install", "--client", "antigravity", "--scope", "project", "--home", str(t))
        with mock.patch("subprocess.run", side_effect=AssertionError("doctor must not spawn subprocesses")):
            j_ok = json.loads(self.ok("doctor", str(t), "--json"))
        by_ok = {c["name"]: c for c in j_ok["checks"]}
        self.assertEqual(by_ok["claude_hooks"]["status"], "ok")
        self.assertEqual(by_ok["claude_hooks"]["stale"], [])
        self.assertEqual(by_ok["antigravity_hooks"]["status"], "ok")
        self.assertEqual(by_ok["antigravity_hooks"]["stale"], [])

        # 2. Point Claude project hook at missing script -> status == "warn", stale populated
        missing_claude = str(self.env_dir / "gone_claude" / "skills" / "loom" / "scripts" / "hooks.py")
        hooks_mod.install_claude_hooks(t / ".claude" / "settings.json", script_path=Path(missing_claude))

        # 3. Point Antigravity user hook at missing script while project hook is healthy -> STILL warns!
        missing_agy = str(self.env_dir / "gone_agy" / "skills" / "loom" / "scripts" / "hooks.py")
        user_agy = Path(os.environ["HOME"]) / ".gemini" / "config" / "hooks.json"
        hooks_mod.install_antigravity_hooks(user_agy, script_path=Path(missing_agy))

        with mock.patch("subprocess.run", side_effect=AssertionError("doctor must not spawn subprocesses")):
            code, jout, stderr = self.run_loom("doctor", str(t), "--json")
            text_out = self.ok("doctor", str(t))
        self.assertEqual(code, 0, stderr)  # warn, never fail
        data = json.loads(jout)
        self.assertTrue(data["ok"])
        by_name = {c["name"]: c for c in data["checks"]}

        ch = by_name["claude_hooks"]
        self.assertEqual(ch["status"], "warn")
        self.assertEqual(ch["stale"], [missing_claude])
        self.assertIn("stale hook script missing on disk", ch["detail"])
        self.assertIn("loom hooks install", ch["detail"])

        ah = by_name["antigravity_hooks"]
        self.assertEqual(ah["status"], "warn")
        self.assertEqual(ah["stale"], [missing_agy])
        self.assertIn("stale hook script missing on disk", ah["detail"])
        self.assertIn("loom hooks install --client antigravity", ah["detail"])

        self.assertIn("stale hook script missing on disk", text_out)

        # 4. Relative Antigravity script path (resolved from hooks.json parent dir) is healthy,
        # while an unclosed-quote malformed Loom hook command MUST be flagged as stale (never ok).
        rel_dir = self.env_dir / "rel_agy" / ".agents"
        (rel_dir / "scripts").mkdir(parents=True)
        (rel_dir / "scripts" / "hooks.py").write_text("# stub\n", encoding="utf-8")
        rel_hooks = rel_dir / "hooks.json"
        rel_hooks.write_text(json.dumps({
            "loom": {
                "PreToolUse": [{"matcher": "Write", "hooks": [{"type": "command", "command": "python3 ./scripts/hooks.py --client antigravity pre-tool-use"}]}],
                "Stop": [{"type": "command", "command": "python3 ./scripts/hooks.py --client antigravity stop"}],
            }
        }), encoding="utf-8")
        self.assertEqual(
            hooks_mod.hooks_health(rel_hooks, client="antigravity"),
            {"events": ["PreToolUse", "Stop"], "missing_scripts": []},
        )

        bad_quote_hooks = self.env_dir / "bad_quote_hooks.json"
        bad_quote_hooks.write_text(json.dumps({
            "loom": {
                "PreToolUse": [{"matcher": "Write", "hooks": [{"type": "command", "command": "python3 '/nonexistent/hooks.py pre-tool-use"}]}],
                "Stop": [{"type": "command", "command": "python3 '/nonexistent/hooks.py stop"}],
            }
        }), encoding="utf-8")
        bad_res = hooks_mod.hooks_health(bad_quote_hooks, client="antigravity")
        self.assertEqual(bad_res["events"], ["PreToolUse", "Stop"])
        self.assertTrue(len(bad_res["missing_scripts"]) >= 1)


class TestV08ManifestAndDocs(unittest.TestCase):
    def test_plugin_manifest_080_and_readme_invariants(self):
        plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        parts = tuple(int(p) for p in plugin["version"].split("."))
        self.assertGreaterEqual(parts, (0, 8, 0))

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
        self.assertIn("loom check --verify", readme)
        self.assertIn("edit_file", readme)

        arch = (REPO_ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
        self.assertIn("hooks_health", arch)
        self.assertIn("loom check --verify", arch)
        self.assertIn("edit_file", arch)

        skill = (REPO_ROOT / "skills" / "loom" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("loom check --verify", skill)
        self.assertIn("edit_file", skill)


if __name__ == "__main__":
    unittest.main()
