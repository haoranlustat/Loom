"""End-to-end tests for Loom v0.9 OpenAI Codex native hooks and `apply_patch` guard.

Standard library only (Python 3.11+):
  python3 -W default -m unittest tests/test_v09_hooks.py -v

Covers:
  1. Codex `hooks.json` path resolution (project `.codex/hooks.json`, user `~/.codex/hooks.json`,
     and `$CODEX_HOME/hooks.json`)
  2. `show` / `install` / `uninstall` / `status` for `--client codex` (idempotency, preserving
     unrelated user hooks, `PreToolUse` + `Stop` + `SessionStart` wiring)
  3. `hooks_health(..., client="codex")` (healthy, missing script, relative paths against
     `.codex/` and repo root `.codex/..`, unclosed-quote malformed command detection)
  4. `apply_patch` guard in `PreToolUse`: `*** Update File:`, `*** Add File:`, `*** Delete File:`,
     `*** Move to:` across raw string and dict (`patch`/`input`/`raw`/`diff`/`content`) payloads
     against `CHARTER.md`, `loom.toml`, `.loom/`, hardlinks, symlinks, `stepback`, over-budget
     `cleanup`, multi-file patches, parent-workspace fallback, and allowed `STATE.md`
  5. Codex `Stop` (`stop_hook_active`, `apply_patch` baseline tracking) & `SessionStart` CLI
  6. `install.sh codex`, `install.sh codex --hooks`, and `install.sh all --hooks` (all 3 clients)
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"
LOOM_SCRIPT = SCRIPTS / "loom.py"
HOOKS_SCRIPT = SCRIPTS / "hooks.py"
INSTALL_SCRIPT = REPO_ROOT / "install.sh"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v09_hooks_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")
hooks_mod = loom._hooks

STATE_TPL = (
    "# State\n\n## Big picture\n{big}\n\n## Next\n{next}\n\n"
    "## Waiting on the researcher\n{asks}\n"
)


class V09HooksBase(unittest.TestCase):
    limits = "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env_tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.env_dir = Path(self._env_tmp.name)
        self._cwd = os.getcwd()
        self._env_backup = dict(os.environ)
        os.chdir(self.root)
        for key in ("LOOM_HOME", "LOOM_NOW", "LOOM_GPU", "LOOM_GPU_POOL", "LOOM_AGENTS_FILE", "CODEX_HOME"):
            os.environ.pop(key, None)
        os.environ["LOOM_COOLDOWN_FILE"] = str(self.env_dir / "cooldown.json")
        os.environ["LOOM_GPU_POOL_DIR"] = str(self.env_dir / "gpus")
        self._probes = (loom.disk, loom.gpus)
        loom.disk = lambda path: (40, 500 * 2 ** 30)
        loom.gpus = lambda: []
        self.steps = 0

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

    def make_thread(self, name: str | None = None, *, config_text: str | None = None, seal: bool = True) -> Path:
        folder = (self.root / name) if name else self.root
        self.ok("init", str(folder))
        charter = re.sub(r"<[^>]+>", f"Research objective for {folder.name}.", loom.CHARTER_TEMPLATE)
        (folder / "CHARTER.md").write_text(charter, encoding="utf-8")
        (folder / "loom.toml").write_text(self.limits if config_text is None else config_text, encoding="utf-8")
        if seal:
            self.ok("seal", "--home", str(folder))
        return folder

    def set_state(self, folder: Path, *, big="On track.", next_step: str | None = None, asks="Nothing."):
        self.steps += 1
        nxt = f"Step {self.steps}." if next_step is None else next_step
        (folder / "STATE.md").write_text(STATE_TPL.format(big=big, next=nxt, asks=asks), encoding="utf-8")

    def assert_codex_deny(self, raw_out: str, expected_substr: str = "") -> dict:
        self.assertTrue(raw_out.strip(), "expected deny JSON output")
        parsed = json.loads(raw_out)
        hso = parsed["hookSpecificOutput"]
        self.assertEqual(hso["hookEventName"], "PreToolUse")
        self.assertEqual(hso["permissionDecision"], "deny")
        if expected_substr:
            self.assertIn(expected_substr, hso["permissionDecisionReason"])
        return parsed


class TestCodexHooksConfigAndHealth(V09HooksBase):
    def test_codex_paths_including_codex_home_override(self):
        t = self.make_thread("t_codex_paths")
        fake_home = (self.env_dir / "fake_home").resolve()
        fake_home.mkdir()
        with mock.patch.object(Path, "home", return_value=fake_home):
            self.assertEqual(
                hooks_mod.resolve_settings_path("project", None, str(t), client="codex"),
                (t / ".codex" / "hooks.json").resolve(),
            )
            self.assertEqual(
                hooks_mod.resolve_settings_path("user", None, str(t), client="codex"),
                fake_home / ".codex" / "hooks.json",
            )
            custom_codex_home = self.env_dir / "custom_codex_home"
            os.environ["CODEX_HOME"] = str(custom_codex_home)
            self.assertEqual(
                hooks_mod.resolve_settings_path("user", None, str(t), client="codex"),
                custom_codex_home / "hooks.json",
            )
            # Explicit --settings overrides CODEX_HOME too.
            explicit = self.env_dir / "explicit.json"
            self.assertEqual(
                hooks_mod.resolve_settings_path("user", str(explicit), str(t), client="codex"),
                explicit.resolve(),
            )

    def test_codex_show_install_idempotent_preserve_user_hooks_and_uninstall(self):
        shown = json.loads(self.ok("hooks", "show", "--client", "codex"))
        self.assertEqual(set(shown.keys()), {"hooks"})
        self.assertEqual(set(shown["hooks"].keys()), {"PreToolUse", "Stop", "SessionStart"})
        self.assertEqual(shown["hooks"]["PreToolUse"][0]["matcher"], "Bash|apply_patch|Write|Edit|MultiEdit")
        self.assertIn("--client codex pre-tool-use", shown["hooks"]["PreToolUse"][0]["hooks"][0]["command"])
        self.assertIn("--client codex stop", shown["hooks"]["Stop"][0]["hooks"][0]["command"])
        self.assertIn("--client codex session-start", shown["hooks"]["SessionStart"][0]["hooks"][0]["command"])

        cfg = self.env_dir / ".codex" / "hooks.json"
        cfg.parent.mkdir(parents=True)
        user_cfg = {
            "other_key": True,
            "hooks": {
                "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "echo user-pre"}]}],
                "SessionStart": [{"hooks": [{"type": "command", "command": "echo user-start"}]}],
            },
        }
        cfg.write_text(json.dumps(user_cfg, indent=2), encoding="utf-8")

        out1 = self.ok("hooks", "install", "--client", "codex", "--settings", str(cfg))
        self.assertIn("Codex", out1)
        self.ok("hooks", "install", "--client", "codex", "--settings", str(cfg))  # idempotent
        data = json.loads(cfg.read_text(encoding="utf-8"))
        self.assertTrue(data["other_key"])
        self.assertEqual(len(data["hooks"]["PreToolUse"]), 2)
        self.assertEqual(len(data["hooks"]["Stop"]), 1)
        self.assertEqual(len(data["hooks"]["SessionStart"]), 2)

        self.assertEqual(
            hooks_mod.hooks_installed(cfg, client="codex"),
            ["PreToolUse", "Stop", "SessionStart"],
        )
        status_out = self.ok("hooks", "status", "--client", "codex", "--settings", str(cfg))
        self.assertIn("PreToolUse, Stop, SessionStart", status_out)

        # Uninstall removes only Loom entries across all 3 events and preserves user hooks.
        self.assertTrue(hooks_mod.uninstall_codex_hooks(cfg))
        self.assertFalse(hooks_mod.uninstall_codex_hooks(cfg))
        after = json.loads(cfg.read_text(encoding="utf-8"))
        self.assertTrue(after["other_key"])
        self.assertEqual(len(after["hooks"]["PreToolUse"]), 1)
        self.assertEqual(after["hooks"]["PreToolUse"][0]["hooks"][0]["command"], "echo user-pre")
        self.assertNotIn("Stop", after["hooks"])
        self.assertEqual(len(after["hooks"]["SessionStart"]), 1)
        self.assertEqual(after["hooks"]["SessionStart"][0]["hooks"][0]["command"], "echo user-start")

    def test_codex_hooks_health_relative_paths_missing_and_malformed_quotes(self):
        repo = self.env_dir / "codex_repo"
        codex_dir = repo / ".codex"
        codex_dir.mkdir(parents=True)
        cfg = codex_dir / "hooks.json"

        # 1. Real install -> healthy, zero missing scripts.
        hooks_mod.install_codex_hooks(cfg)
        health_ok = hooks_mod.hooks_health(cfg, client="codex")
        self.assertEqual(health_ok["events"], ["PreToolUse", "Stop", "SessionStart"])
        self.assertEqual(health_ok["missing_scripts"], [])

        # 2. Relative script under `.codex/` AND relative script under repo root `.codex/..` both resolve healthy!
        local_script = codex_dir / "hooks.py"
        local_script.write_text("# stub\n", encoding="utf-8")
        repo_script = repo / "scripts" / "hooks.py"
        repo_script.parent.mkdir(parents=True)
        repo_script.write_text("# stub\n", encoding="utf-8")
        cfg.write_text(json.dumps({
            "hooks": {
                "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "python3 ./hooks.py --client codex pre-tool-use"}]}],
                "Stop": [{"hooks": [{"type": "command", "command": "python3 scripts/hooks.py --client codex stop"}]}],
                "SessionStart": [{"hooks": [{"type": "command", "command": "python3 scripts/hooks.py --client codex session-start"}]}],
            }
        }), encoding="utf-8")
        health_rel = hooks_mod.hooks_health(cfg, client="codex")
        self.assertEqual(health_rel["events"], ["PreToolUse", "Stop", "SessionStart"])
        self.assertEqual(health_rel["missing_scripts"], [])

        # 3. Missing script path flagged in missing_scripts.
        cfg.write_text(json.dumps({
            "hooks": {
                "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "python3 /nonexistent/dir/hooks.py --client codex pre-tool-use"}]}],
                "Stop": [{"hooks": [{"type": "command", "command": "python3 /nonexistent/dir/hooks.py --client codex stop"}]}],
            }
        }), encoding="utf-8")
        health_stale = hooks_mod.hooks_health(cfg, client="codex")
        self.assertEqual(health_stale["events"], ["PreToolUse", "Stop"])
        self.assertEqual(health_stale["missing_scripts"], ["/nonexistent/dir/hooks.py"])

        # 4. Malformed unclosed quote in Loom hook command flagged in missing_scripts (never silently healthy!).
        cfg.write_text(json.dumps({
            "hooks": {
                "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "python3 '/broken/hooks.py --client codex pre-tool-use"}]}],
                "Stop": [{"hooks": [{"type": "command", "command": f"python3 {HOOKS_SCRIPT} --client codex stop"}]}],
            }
        }), encoding="utf-8")
        health_badq = hooks_mod.hooks_health(cfg, client="codex")
        self.assertEqual(len(health_badq["missing_scripts"]), 1)
        self.assertIn("broken/hooks.py", health_badq["missing_scripts"][0])


class TestApplyPatchAndCodexRuntime(V09HooksBase):
    def _patch_pre(self, tool_input, *, cwd: Path, tool_name: str = "apply_patch",
                   session_id: str = "codex-1", client: str = "codex") -> tuple[int, str]:
        return hooks_mod.handle_pre_tool_use(
            {"cwd": str(cwd), "session_id": session_id, "tool_name": tool_name, "tool_input": tool_input},
            client=client,
        )

    def test_apply_patch_update_add_delete_move_hardlink_symlink_and_dict_fields(self):
        t = self.make_thread("t_codex_patch")

        # Raw string tool_input: Update, Add, Delete, Move targeting protected files MUST DENY!
        patches_denied = [
            ("*** Begin Patch\n*** Update File: CHARTER.md\n@@\n-a\n+b\n*** End Patch", "CHARTER.md"),
            ("*** Begin Patch\n*** Add File: sub/CHARTER.md\n+# fake\n*** End Patch", "CHARTER.md"),
            ("*** Begin Patch\n*** Delete File: CHARTER.md\n*** End Patch", "CHARTER.md"),
            ("*** Begin Patch\n*** Delete File: loom.toml\n*** End Patch", "loom.toml"),
            ("*** Begin Patch\n*** Delete File: .loom/seal.json\n*** End Patch", ".loom/seal.json"),
            ("*** Begin Patch\n*** Update File: STATE.md\n@@\n*** Update File: notes.md\n*** Move to: CHARTER.md\n*** End Patch", "CHARTER.md"),
            ("*** Begin Patch\n*** Update File: CHARTER.md\n*** Move to: moved.md\n*** End Patch", "CHARTER.md"),
        ]
        for patch_text, expected in patches_denied:
            code, out = self._patch_pre(patch_text, cwd=t)
            self.assertEqual(code, 0)
            self.assert_codex_deny(out, expected)

        # Case-insensitive tool name + all supported dict fields (`patch`, `input`, `raw`, `diff`, `content`).
        for field in ("patch", "input", "raw", "diff", "content"):
            _, out = self._patch_pre(
                {field: "*** Begin Patch\n*** Update File: loom.toml\n@@\n*** End Patch"},
                cwd=t,
                tool_name="Apply_Patch",
            )
            self.assert_codex_deny(out, "loom.toml")

        # Hardlink and symlink targeting sealed files MUST DENY!
        hl = t / "charter_hl.md"
        sym = t / "toml_sym.toml"
        os.link(t / "CHARTER.md", hl)
        sym.symlink_to(t / "loom.toml")
        try:
            _, out_hl = self._patch_pre(f"*** Begin Patch\n*** Update File: {hl.name}\n*** End Patch", cwd=t)
            self.assert_codex_deny(out_hl, "CHARTER.md")
            _, out_sym = self._patch_pre(f"*** Begin Patch\n*** Delete File: {sym.name}\n*** End Patch", cwd=t)
            self.assert_codex_deny(out_sym, "loom.toml")
        finally:
            hl.unlink(missing_ok=True)
            sym.unlink(missing_ok=True)

        # Allowed normal code & STATE.md patches return empty allow string (exit 0).
        _, ok_state = self._patch_pre("*** Begin Patch\n*** Update File: STATE.md\n@@\n*** End Patch", cwd=t)
        self.assertEqual(ok_state, "")
        _, ok_code = self._patch_pre({"patch": "*** Begin Patch\n*** Add File: train.py\n+x = 1\n*** End Patch"}, cwd=t)
        self.assertEqual(ok_code, "")

        # Parent-workspace multi-thread fallback also blocks `apply_patch` targeting child thread CHARTER.md!
        _, out_parent = self._patch_pre(
            f"*** Begin Patch\n*** Update File: {t.name}/CHARTER.md\n*** End Patch",
            cwd=self.root,
        )
        self.assert_codex_deny(out_parent, "CHARTER.md")

    def test_apply_patch_stepback_cleanup_and_codex_stop_session_start(self):
        # 1. Stepback blocks apply_patch Update/Add/Delete on code files, allows STATE.md.
        t_sb = self.make_thread(
            "t_codex_sb",
            config_text="[cycle]\nstep_back_every = 2\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t_sb / "model.py").write_text("x = 1\n", encoding="utf-8")
        self.set_state(t_sb)
        self.ok("done", "--home", str(t_sb), "principle", "Created model.py before stepback.")

        for verb, path in (("Update File", "model.py"), ("Add File", "extra.py"), ("Delete File", "model.py")):
            _, resp = self._patch_pre(f"*** Begin Patch\n*** {verb}: {path}\n*** End Patch", cwd=t_sb)
            self.assert_codex_deny(resp, "step back")
        # Stepback MUST also block shebang injection into prose and new extensionless scripts via apply_patch!
        (t_sb / "notes.md").write_text("# Notes\n", encoding="utf-8")
        for sneaky_patch in (
            "*** Begin Patch\n*** Add File: evil_note.md\n+#!/bin/sh\n+echo hack\n*** End Patch",
            "*** Begin Patch\n*** Update File: notes.md\n@@\n-# Notes\n+#!/usr/bin/env python3\n*** End Patch",
            "*** Begin Patch\n*** Add File: run_exp\n+#!/bin/sh\n+echo hi\n*** End Patch",
            "*** Begin Patch\n*** Add File: extless_script\n+echo hi\n*** End Patch",
        ):
            _, resp_sb = self._patch_pre(sneaky_patch, cwd=t_sb)
            self.assert_codex_deny(resp_sb, "step back")
        _, ok_sb_state = self._patch_pre("*** Begin Patch\n*** Update File: STATE.md\n*** End Patch", cwd=t_sb)
        self.assertEqual(ok_sb_state, "")

        # 2. Over-budget cleanup blocks apply_patch Add File / Move to new file, allows Delete File existing!
        t_cl = self.make_thread(
            "t_codex_cl",
            config_text="[budget]\nfiles = 1\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t_cl / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t_cl / "b.py").write_text("b = 2\n", encoding="utf-8")
        _, deny_add = self._patch_pre("*** Begin Patch\n*** Add File: c.py\n+c = 3\n*** End Patch", cwd=t_cl)
        self.assert_codex_deny(deny_add, "over budget")
        _, deny_mv = self._patch_pre("*** Begin Patch\n*** Update File: a.py\n*** Move to: renamed.py\n*** End Patch", cwd=t_cl)
        self.assert_codex_deny(deny_mv, "over budget")
        _, ok_del = self._patch_pre("*** Begin Patch\n*** Delete File: b.py\n*** End Patch", cwd=t_cl)
        self.assertEqual(ok_del, "")

        # 3. Codex SessionStart + apply_patch + Stop (and stop_hook_active guard) via standalone CLI.
        t = self.make_thread("t_codex_flow")
        res_start = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "--client", "codex", "session-start"],
            input=json.dumps({"cwd": str(t), "session_id": "cx-flow"}),
            capture_output=True, text=True,
        )
        self.assertEqual(res_start.returncode, 0, res_start.stderr)
        self.assertIn("# Loom brief: cycle 1", res_start.stdout)

        # Mutate train.py after SessionStart -> Stop reminds with decision="block".
        (t / "train.py").write_text("lr = 0.01\n", encoding="utf-8")
        res_stop = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "--client", "codex", "stop"],
            input=json.dumps({"cwd": str(t), "session_id": "cx-flow", "stop_hook_active": False}),
            capture_output=True, text=True,
        )
        self.assertEqual(res_stop.returncode, 0, res_stop.stderr)
        stop_json = json.loads(res_stop.stdout)
        self.assertEqual(stop_json["decision"], "block")
        self.assertIn("train.py", stop_json["reason"])

        # stop_hook_active=True MUST exit cleanly with empty stdout.
        res_guard = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "--client", "codex", "stop"],
            input=json.dumps({"cwd": str(t), "session_id": "cx-flow", "stop_hook_active": True}),
            capture_output=True, text=True,
        )
        self.assertEqual(res_guard.returncode, 0)
        self.assertEqual(res_guard.stdout, "")

    def test_install_sh_codex_and_all_three_clients_hooks(self):
        syntax = subprocess.run(["bash", "-n", str(INSTALL_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        # 1. `./install.sh codex` (without --hooks) prints optional Codex hooks hint only.
        home1 = self.env_dir / "home_codex_hint"
        home1.mkdir()
        env1 = {**os.environ, "HOME": str(home1)}
        env1.pop("CODEX_HOME", None)
        res_hint = subprocess.run(["bash", str(INSTALL_SCRIPT), "codex"], env=env1, capture_output=True, text=True)
        self.assertEqual(res_hint.returncode, 0, res_hint.stdout + res_hint.stderr)
        self.assertTrue((home1 / ".agents" / "skills" / "loom" / "scripts" / "hooks.py").is_file())
        self.assertFalse((home1 / ".codex" / "hooks.json").exists())
        self.assertIn("--client codex --scope user", res_hint.stdout)

        # 2. `./install.sh codex --hooks` installs ~/.codex/hooks.json preserving unrelated hooks & runs live!
        codex_hooks = home1 / ".codex" / "hooks.json"
        codex_hooks.parent.mkdir(parents=True, exist_ok=True)
        codex_hooks.write_text(
            json.dumps({"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "echo keep"}]}]}}),
            encoding="utf-8",
        )
        res_cx = subprocess.run(["bash", str(INSTALL_SCRIPT), "codex", "--hooks"], env=env1, capture_output=True, text=True)
        self.assertEqual(res_cx.returncode, 0, res_cx.stdout + res_cx.stderr)
        health = hooks_mod.hooks_health(codex_hooks, client="codex")
        self.assertEqual(health["events"], ["PreToolUse", "Stop", "SessionStart"])
        self.assertEqual(health["missing_scripts"], [])
        cx_data = json.loads(codex_hooks.read_text(encoding="utf-8"))
        self.assertEqual(len(cx_data["hooks"]["PreToolUse"]), 2)

        # Execute the installed Codex PreToolUse command live against an apply_patch targeting CHARTER.md!
        t = self.make_thread("t_codex_e2e")
        installed_cmd = cx_data["hooks"]["PreToolUse"][-1]["hooks"][0]["command"]
        res_live = subprocess.run(
            ["sh", "-c", installed_cmd],
            input=json.dumps({
                "cwd": str(t),
                "session_id": "cx-e2e",
                "tool_name": "apply_patch",
                "tool_input": "*** Begin Patch\n*** Delete File: CHARTER.md\n*** End Patch",
            }),
            capture_output=True, text=True,
        )
        self.assertEqual(res_live.returncode, 0, res_live.stderr)
        self.assert_codex_deny(res_live.stdout, "CHARTER.md")

        # 3. `./install.sh all --hooks` installs user hooks for ALL 3 clients: Claude, Codex, and Antigravity!
        home2 = self.env_dir / "home_all_3"
        home2.mkdir()
        env2 = {**os.environ, "HOME": str(home2)}
        env2.pop("CODEX_HOME", None)
        res_all = subprocess.run(["bash", str(INSTALL_SCRIPT), "all", "--hooks"], env=env2, capture_output=True, text=True)
        self.assertEqual(res_all.returncode, 0, res_all.stdout + res_all.stderr)
        self.assertEqual(hooks_mod.hooks_installed(home2 / ".claude" / "settings.json", client="claude"), ["PreToolUse", "Stop"])
        self.assertEqual(hooks_mod.hooks_installed(home2 / ".codex" / "hooks.json", client="codex"), ["PreToolUse", "Stop", "SessionStart"])
        self.assertEqual(hooks_mod.hooks_installed(home2 / ".gemini" / "config" / "hooks.json", client="antigravity"), ["PreToolUse", "Stop"])


if __name__ == "__main__":
    unittest.main()
