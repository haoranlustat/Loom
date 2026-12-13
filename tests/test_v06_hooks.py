"""End-to-end unit and integration tests for Loom v0.6 Dual-Client Native Hooks.

Standard library only (Python 3.11+):
  python3 -W default -m unittest tests/test_v06_hooks.py -v

Covers Antigravity (`hooks.json`) + Claude Code (`settings.json`) lifecycle hooks:
  1. Config generation, non-destructive install/uninstall/status/show, enabled=false
  2. Strict Antigravity protojson output (zero unknown keys, zero stdout chatter)
  3. Antigravity PreToolUse parsing (toolCall, Path/TargetFile/CommandLine/Cwd,
     write_to_file, parent-workspace multi-thread fallback, workspacePaths, hardlinks,
     stepback, cleanup, disk stop, seal integrity, fail-open)
  4. Antigravity Stop guards (continuationActive, stop_hook_active, terminationReason,
     .loom/STOP, read-only Q&A, session baseline tracking)
  5. Antigravity SessionStart (double-nested injectSteps.systemMessage, outside/unsealed)
  6. Standalone hooks.py & `loom hooks` CLI + `install.sh` syntax and temp-HOME flows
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
    spec = importlib.util.spec_from_file_location(f"_test_v06_hooks_{name}", SCRIPTS / f"{name}.py")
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


class V06HooksBase(unittest.TestCase):
    limits = "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"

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

    def assert_ag_allow(self, raw_out: str) -> None:
        self.assertTrue(raw_out.strip(), "Antigravity PreToolUse must emit explicit JSON, never empty string")
        parsed = json.loads(raw_out)
        self.assertEqual(parsed, {"decision": "allow"})

    def assert_ag_deny(self, raw_out: str, expected_substr: str = "") -> dict:
        self.assertTrue(raw_out.strip(), "expected deny JSON output")
        parsed = json.loads(raw_out)
        self.assertEqual(set(parsed.keys()), {"decision", "reason"})
        self.assertEqual(parsed["decision"], "deny")
        self.assertIsInstance(parsed["reason"], str)
        self.assertTrue(parsed["reason"].strip())
        if expected_substr:
            self.assertIn(expected_substr, parsed["reason"])
        return parsed

    def assert_ag_stop_allow(self, raw_out: str) -> None:
        self.assertTrue(raw_out.strip(), "Antigravity Stop must emit strict JSON object {}")
        parsed = json.loads(raw_out)
        self.assertEqual(parsed, {})

    def assert_ag_stop_continue(self, raw_out: str, expected_substr: str = "") -> dict:
        self.assertTrue(raw_out.strip(), "expected continue JSON output")
        parsed = json.loads(raw_out)
        self.assertEqual(set(parsed.keys()), {"decision", "reason"})
        self.assertEqual(parsed["decision"], "continue")
        self.assertIsInstance(parsed["reason"], str)
        self.assertTrue(parsed["reason"].strip())
        if expected_substr:
            self.assertIn(expected_substr, parsed["reason"])
        return parsed


class TestAntigravityConfigAndInstaller(V06HooksBase):
    def test_resolve_settings_paths_for_claude_and_antigravity(self):
        t = self.make_thread("t_paths")
        fake_home = (self.env_dir / "fake_home").resolve()
        fake_home.mkdir()
        with mock.patch.object(Path, "home", return_value=fake_home):
            self.assertEqual(
                hooks_mod.resolve_settings_path("project", None, str(t)),
                (t / ".claude" / "settings.json").resolve(),
            )
            self.assertEqual(
                hooks_mod.resolve_settings_path("user", None, str(t)),
                fake_home / ".claude" / "settings.json",
            )
            self.assertEqual(
                hooks_mod.resolve_settings_path("project", None, str(t), client="antigravity"),
                (t / ".agents" / "hooks.json").resolve(),
            )
            self.assertEqual(
                hooks_mod.resolve_settings_path("user", None, str(t), client="antigravity"),
                fake_home / ".gemini" / "config" / "hooks.json",
            )
            custom = self.env_dir / "custom_hooks.json"
            self.assertEqual(
                hooks_mod.resolve_settings_path("user", str(custom), str(t), client="antigravity"),
                custom.resolve(),
            )
            # Project & user status paths via CLI
            self.ok("hooks", "install", "--client", "antigravity", "--scope", "project", "--home", str(t))
            st = self.ok("hooks", "status", "--client", "antigravity", "--home", str(t))
            self.assertIn(".agents/hooks.json: PreToolUse, Stop", st)
            self.assertIn(".gemini/config/hooks.json: not installed", st)
        with self.assertRaises(hooks_mod.HookError):
            hooks_mod.resolve_settings_path("project", None, str(t), client="unknown-client")

    def test_antigravity_schema_show_install_idempotent_preserve_enabled_and_uninstall(self):
        built = hooks_mod.build_antigravity_hooks(Path("/opt/custom/hooks.py"))
        self.assertEqual(set(built.keys()), {"loom"})
        loom_cfg = built["loom"]
        self.assertEqual(set(loom_cfg.keys()), {"PreToolUse", "Stop"})

        # PreToolUse is grouped with matcher + hooks wrapper.
        pre = loom_cfg["PreToolUse"]
        self.assertEqual(len(pre), 1)
        self.assertEqual(
            pre[0]["matcher"],
            "write_to_file|replace_file_content|multi_replace_file_content|write_file|edit_file|run_command",
        )
        self.assertEqual(len(pre[0]["hooks"]), 1)
        self.assertEqual(pre[0]["hooks"][0]["type"], "command")
        self.assertEqual(pre[0]["hooks"][0]["timeout"], 15)
        self.assertIn("--client antigravity pre-tool-use", pre[0]["hooks"][0]["command"])

        # Stop MUST be a flat handler array per docs/hooks.md (no matcher/hooks wrapper).
        stop = loom_cfg["Stop"]
        self.assertEqual(len(stop), 1)
        self.assertNotIn("hooks", stop[0])
        self.assertNotIn("matcher", stop[0])
        self.assertEqual(stop[0]["type"], "command")
        self.assertEqual(stop[0]["timeout"], 15)
        self.assertIn("--client antigravity stop", stop[0]["command"])

        # `loom hooks show --client antigravity` outputs top-level {"loom": ...}.
        shown = json.loads(self.ok("hooks", "show", "--client", "antigravity"))
        self.assertEqual(set(shown.keys()), {"loom"})
        self.assertIn("PreToolUse", shown["loom"])
        self.assertIn("Stop", shown["loom"])

        # `loom hooks show` (default claude) remains 100% unchanged.
        shown_claude = json.loads(self.ok("hooks", "show"))
        self.assertEqual(set(shown_claude.keys()), {"hooks"})

        # Non-destructive install preserves unrelated top-level hooks and is idempotent.
        hooks_json = self.env_dir / "hooks.json"
        unrelated = {
            "lint-checker": {
                "PostToolUse": [
                    {"matcher": "run_command", "hooks": [{"type": "command", "command": "./lint.sh", "timeout": 10}]}
                ]
            },
            "safety-gate": {
                "enabled": False,
                "PreToolUse": [{"matcher": "run_command", "hooks": [{"command": "./safety.sh"}]}],
            },
        }
        hooks_json.write_text(json.dumps(unrelated, indent=2), encoding="utf-8")

        out1 = self.ok("hooks", "install", "--client", "antigravity", "--settings", str(hooks_json))
        self.assertIn("Antigravity", out1)
        self.ok("hooks", "install", "--client", "antigravity", "--settings", str(hooks_json))
        data = json.loads(hooks_json.read_text(encoding="utf-8"))
        self.assertEqual(data["lint-checker"], unrelated["lint-checker"])
        self.assertEqual(data["safety-gate"], unrelated["safety-gate"])
        self.assertEqual(len(data["loom"]["PreToolUse"]), 1)
        self.assertEqual(len(data["loom"]["Stop"]), 1)

        # hooks_installed and CLI status detect both events.
        self.assertEqual(hooks_mod.hooks_installed(hooks_json, client="antigravity"), ["PreToolUse", "Stop"])
        status_out = self.ok("hooks", "status", "--client", "antigravity", "--settings", str(hooks_json))
        self.assertIn("PreToolUse, Stop", status_out)

        # Custom script path without "scripts/hooks.py" is still recognized.
        custom_hooks_json = self.env_dir / "custom_path_hooks.json"
        hooks_mod.install_antigravity_hooks(custom_hooks_json, script_path=Path("/opt/custom/hooks.py"))
        self.assertEqual(hooks_mod.hooks_installed(custom_hooks_json, client="antigravity"), ["PreToolUse", "Stop"])

        # Setting "enabled": false disables detection cleanly.
        data["loom"]["enabled"] = False
        hooks_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.assertEqual(hooks_mod.hooks_installed(hooks_json, client="antigravity"), [])
        status_disabled = self.ok("hooks", "status", "--client", "antigravity", "--settings", str(hooks_json))
        self.assertIn("not installed", status_disabled)

        # Grouped Stop (wrong Antigravity schema) is NOT counted as installed.
        bad_stop = self.env_dir / "bad_stop_hooks.json"
        bad_stop.write_text(json.dumps({
            "loom": {
                "PreToolUse": data["loom"]["PreToolUse"],
                "Stop": [{"hooks": [{"type": "command", "command": "python3 scripts/hooks.py stop"}]}],
            }
        }), encoding="utf-8")
        self.assertEqual(hooks_mod.hooks_installed(bad_stop, client="antigravity"), ["PreToolUse"])

        # Uninstall removes only "loom" and preserves unrelated top-level hooks.
        self.assertTrue(hooks_mod.uninstall_antigravity_hooks(hooks_json))
        self.assertFalse(hooks_mod.uninstall_antigravity_hooks(hooks_json))
        after = json.loads(hooks_json.read_text(encoding="utf-8"))
        self.assertNotIn("loom", after)
        self.assertEqual(after["lint-checker"], unrelated["lint-checker"])
        self.assertEqual(after["safety-gate"], unrelated["safety-gate"])

        # Reject `--client auto` on config commands.
        code_auto, out_auto = self.run_loom("hooks", "install", "--client", "auto")
        self.assertEqual(code_auto, 2, out_auto)
        self.assertIn("--client auto", out_auto)


class TestAntigravityPreToolUse(V06HooksBase):
    def _ag_pre(self, tool_name: str, args: dict, *, cwd: Path | None = None,
                workspace_paths: list[str] | None = None, conv_id: str = "conv-1",
                client: str = "auto") -> tuple[int, str]:
        payload: dict = {
            "conversationId": conv_id,
            "hookEventName": "PreToolUse",
            "toolCall": {"id": "call_1", "name": tool_name, "args": args},
            "stepIdx": 1,
        }
        if cwd is not None:
            payload["cwd"] = str(cwd)
        if workspace_paths is not None:
            payload["workspacePaths"] = workspace_paths
        return hooks_mod.handle_pre_tool_use(payload, client=client)

    def test_pre_tool_use_file_tools_shell_cwd_hardlinks_and_protojson(self):
        # Outside any thread -> strict {"decision": "allow"}.
        outside = self.env_dir / "outside_dir"
        outside.mkdir()
        code, out = self._ag_pre("write_file", {"Path": "CHARTER.md"}, cwd=outside)
        self.assertEqual(code, 0)
        self.assert_ag_allow(out)

        # Unsealed thread: allows CHARTER.md edits, still blocks .loom/ direct edits.
        t = self.make_thread("t_ag_pre", seal=False)
        _, allow_unsealed = self._ag_pre("write_file", {"Path": "CHARTER.md"}, cwd=t)
        self.assert_ag_allow(allow_unsealed)
        _, deny_dotloom = self._ag_pre("write_to_file", {"TargetFile": ".loom/seal.json"}, cwd=t)
        self.assert_ag_deny(deny_dotloom, ".loom/seal.json")

        # Seal the thread: block all file write tools & case-insensitive path arg names.
        self.ok("seal", "--home", str(t))
        cases = [
            ("write_to_file", {"TargetFile": "CHARTER.md"}),
            ("write_file", {"Path": "CHARTER.md"}),
            ("write_file", {"path": "charter.md"}),
            ("edit_file", {"Path": "loom.toml"}),
            ("edit_file", {"FilePath": "LOOM.TOML"}),
            ("replace_file_content", {"TargetFile": "CHARTER.md"}),
            ("multi_replace_file_content", {"TargetFile": ".loom/cycles.jsonl"}),
            ("write_file", {"TargetFilePath": "sub/CHARTER.md"}),
            ("edit_file", {"file_path": "CHARTER.md"}),
            ("write_file", {"target_file": "loom.toml"}),
            ("write_file", {"notebook_path": "CHARTER.md"}),
        ]
        for tool_name, args in cases:
            code, resp = self._ag_pre(tool_name, args, cwd=t)
            self.assertEqual(code, 0)
            self.assert_ag_deny(resp)

        # Allowed normal file edit and unknown tool -> strict {"decision": "allow"}.
        _, ok_write = self._ag_pre("write_to_file", {"TargetFile": "train.py"}, cwd=t)
        self.assert_ag_allow(ok_write)
        _, ok_view = self._ag_pre("view_file", {"Path": "CHARTER.md"}, cwd=t)
        self.assert_ag_allow(ok_view)

        # Shell `run_command`: CommandLine + Cwd resolution.
        for bad_args in (
            {"CommandLine": "echo drift >> CHARTER.md"},
            {"CommandLine": "rm -f .loom/seal.json"},
            {"CommandLine": "sed -i 's/12/99/' loom.toml"},
            {"CommandLine": "rm -rf ."},
            {"CommandLine": "rm seal.json", "Cwd": str(t / ".loom")},
            {"CommandLine": "echo drift >> CHARTER.md", "Cwd": "."},
            {"CommandLine": "echo drift >> ../CHARTER.md", "Cwd": "scratch"},
        ):
            _, resp = self._ag_pre("run_command", bad_args, cwd=t)
            self.assert_ag_deny(resp)

        for ok_args in (
            {"CommandLine": "cat CHARTER.md"},
            {"CommandLine": "echo ok > notes.txt", "Cwd": str(t / "scratch")},
            {"CommandLine": 'loom done principle "Accuracy > 0.90 on test split."'},
        ):
            _, resp = self._ag_pre("run_command", ok_args, cwd=t)
            self.assert_ag_allow(resp)

        # Hardlinks (inside and outside thread) pointing to sealed files are denied.
        in_link = t / "charter_hl.md"
        out_link = self.env_dir / "ext_toml_hl.toml"
        os.link(t / "CHARTER.md", in_link)
        os.link(t / "loom.toml", out_link)
        try:
            _, r1 = self._ag_pre("edit_file", {"Path": str(in_link)}, cwd=t)
            self.assert_ag_deny(r1, "CHARTER.md")
            _, r2 = self._ag_pre("write_to_file", {"TargetFile": str(out_link)}, cwd=t)
            self.assert_ag_deny(r2, "loom.toml")
            _, r3 = self._ag_pre("run_command", {"CommandLine": f"echo x >> {in_link.name}"}, cwd=t)
            self.assert_ag_deny(r3, "CHARTER.md")
        finally:
            in_link.unlink(missing_ok=True)
            out_link.unlink(missing_ok=True)

    def test_parent_workspace_multi_thread_and_workspace_paths_fallback(self):
        parent = self.root / "research"
        parent.mkdir()
        t1 = self.make_thread("research/t1")
        t2 = self.make_thread("research/t2")

        # Agent workspace is ~/research (parent folder, NOT a thread itself).
        # Absolute and relative writes into t1/CHARTER.md or t2/.loom/ MUST STILL DENY!
        _, d_abs = self._ag_pre(
            "write_file", {"Path": str(t1 / "CHARTER.md")},
            cwd=parent, workspace_paths=[str(parent)],
        )
        self.assert_ag_deny(d_abs, "CHARTER.md")

        _, d_rel = self._ag_pre(
            "write_to_file", {"TargetFile": "t1/CHARTER.md"},
            cwd=parent, workspace_paths=[str(parent)],
        )
        self.assert_ag_deny(d_rel, "CHARTER.md")

        _, d_loom = self._ag_pre(
            "edit_file", {"Path": str(t2 / ".loom" / "seal.json")},
            cwd=parent, workspace_paths=[str(parent)],
        )
        self.assert_ag_deny(d_loom, ".loom/seal.json")

        # Shell command from parent workspace targeting t1 via Cwd or path MUST DENY!
        _, d_sh_cwd = self._ag_pre(
            "run_command", {"CommandLine": "echo drift >> CHARTER.md", "Cwd": str(t1)},
            cwd=parent, workspace_paths=[str(parent)],
        )
        self.assert_ag_deny(d_sh_cwd, "CHARTER.md")

        _, d_sh_rel = self._ag_pre(
            "run_command", {"CommandLine": "echo drift >> t1/CHARTER.md"},
            cwd=parent, workspace_paths=[str(parent)],
        )
        self.assert_ag_deny(d_sh_rel, "CHARTER.md")

        # Writing a plain file in parent workspace outside threads is allowed!
        _, ok_plain = self._ag_pre(
            "write_file", {"Path": str(parent / "README.md")},
            cwd=parent, workspace_paths=[str(parent)],
        )
        self.assert_ag_allow(ok_plain)

        # Global user hook scenario: process os.getcwd() is unrelated (~/.gemini/config),
        # payload omits cwd, and passes workspacePaths=[non_thread, t1].
        fake_cfg_dir = self.env_dir / "fake_gemini_config"
        fake_cfg_dir.mkdir()
        plain = self.env_dir / "plain_ws"
        plain.mkdir()
        os.chdir(fake_cfg_dir)
        _, d_ws = self._ag_pre(
            "write_file", {"Path": "CHARTER.md"},
            cwd=None, workspace_paths=[str(plain), str(t1)],
        )
        self.assert_ag_deny(d_ws, "CHARTER.md")

    def test_stepback_cleanup_and_parent_workspace_stepback_enforcement(self):
        parent = self.root / "ws_modes"
        parent.mkdir()
        t_sb = self.make_thread(
            "ws_modes/t_sb",
            config_text="[cycle]\nstep_back_every = 2\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        self.set_state(t_sb)
        self.ok("done", "--home", str(t_sb), "principle", "Completed cycle 1 before stepback.")

        # In stepback: code writes denied (both from t_sb and from parent workspace!), STATE.md allowed.
        _, deny_sb = self._ag_pre("write_to_file", {"TargetFile": "train.py"}, cwd=t_sb)
        self.assert_ag_deny(deny_sb, "step back")
        _, deny_sb_parent = self._ag_pre(
            "write_file", {"Path": str(t_sb / "train.py")},
            cwd=parent, workspace_paths=[str(parent)],
        )
        self.assert_ag_deny(deny_sb_parent, "step back")
        _, allow_state = self._ag_pre("write_file", {"Path": "STATE.md"}, cwd=t_sb)
        self.assert_ag_allow(allow_state)

        # Over-budget cleanup mode: creating a new file is denied; editing an existing file is allowed.
        t_cl = self.make_thread(
            "ws_modes/t_cl",
            config_text="[budget]\nfiles = 1\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t_cl / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t_cl / "b.py").write_text("b = 2\n", encoding="utf-8")
        _, deny_new = self._ag_pre("write_to_file", {"TargetFile": "c_new.py"}, cwd=t_cl)
        self.assert_ag_deny(deny_new, "over budget")
        _, allow_existing = self._ag_pre("edit_file", {"Path": "a.py"}, cwd=t_cl)
        self.assert_ag_allow(allow_existing)

        # Disk stop mark and tampered charter deny code writes with strict Antigravity protojson.
        t_disk = self.make_thread(
            "ws_modes/t_disk",
            config_text="[resources]\ndisk_clean_at = 80\ndisk_stop_at = 95\n",
        )
        core_for_hooks = hooks_mod._load_loom_module()
        orig_disk = core_for_hooks.disk
        try:
            core_for_hooks.disk = lambda path: (96, 1 * 2 ** 30)
            _, deny_disk = self._ag_pre("write_file", {"Path": "model.py"}, cwd=t_disk)
            self.assert_ag_deny(deny_disk, "disk is 96% full")
        finally:
            core_for_hooks.disk = orig_disk

        orig_charter = (t_disk / "CHARTER.md").read_text(encoding="utf-8")
        (t_disk / "CHARTER.md").write_text(orig_charter + "\nTampered.\n", encoding="utf-8")
        _, deny_tamper = self._ag_pre("write_file", {"Path": "model.py"}, cwd=t_disk)
        self.assert_ag_deny(deny_tamper)
        (t_disk / "CHARTER.md").write_text(orig_charter, encoding="utf-8")

    def test_nested_child_thread_stepback_and_shell_cwd_baseline(self):
        parent = self.make_thread("nested_parent")
        child = self.make_thread(
            "nested_parent/child",
            config_text="[cycle]\nstep_back_every = 2\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        self.set_state(child)
        self.ok("done", "--home", str(child), "principle", "Completed cycle 1 in nested child.")

        # Parent is in work mode, child is in stepback mode: write targeting child from parent cwd MUST DENY.
        _, deny_child = self._ag_pre(
            "write_file", {"Path": str(child / "train.py")},
            cwd=parent, workspace_paths=[str(parent)],
        )
        self.assert_ag_deny(deny_child, "step back")

        # run_command with Cwd pointing into child MUST record hook session baseline in child, not parent.
        _, allow_sh = hooks_mod.handle_pre_tool_use({
            "cwd": str(parent),
            "workspacePaths": [str(parent)],
            "conversationId": "nested-sh-1",
            "toolCall": {"id": "sh-1", "name": "run_command", "args": {"CommandLine": "echo hi", "Cwd": str(child)}},
        })
        self.assert_ag_allow(allow_sh)
        child_sessions = json.loads((child / ".loom" / "hook_session.json").read_text(encoding="utf-8"))
        self.assertIn("nested-sh-1", child_sessions)
        parent_sess_file = parent / ".loom" / "hook_session.json"
        if parent_sess_file.is_file():
            self.assertNotIn("nested-sh-1", json.loads(parent_sess_file.read_text(encoding="utf-8")))


class TestAntigravityStopAndSessionStart(V06HooksBase):
    def test_stop_guards_termination_reasons_stop_file_and_readonly_qa(self):
        t = self.make_thread("t_ag_stop")
        conv = "conv-stop-1"

        # Clean sealed thread -> strict {}.
        _, clean = hooks_mod.handle_stop({
            "cwd": str(t),
            "conversationId": conv,
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
        })
        self.assert_ag_stop_allow(clean)

        # Register session via PreToolUse, then edit code without closing cycle -> {"decision": "continue", "reason": ...}.
        _, pre_ok = hooks_mod.handle_pre_tool_use({
            "cwd": str(t),
            "conversationId": conv,
            "toolCall": {"id": "c1", "name": "write_file", "args": {"Path": "train.py"}},
        })
        self.assert_ag_allow(pre_ok)
        (t / "train.py").write_text("print('train')\n", encoding="utf-8")

        _, cont = hooks_mod.handle_stop({
            "cwd": str(t),
            "conversationId": conv,
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
        })
        self.assert_ag_stop_continue(cont, "train.py")

        # continuationActive=True and stop_hook_active=True MUST immediately allow stop ({}).
        _, guard_cont = hooks_mod.handle_stop({
            "cwd": str(t),
            "conversationId": conv,
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": True,
        })
        self.assert_ag_stop_allow(guard_cont)

        _, guard_active = hooks_mod.handle_stop({
            "cwd": str(t),
            "conversationId": conv,
            "terminationReason": "NO_TOOL_CALL",
            "stop_hook_active": True,
        })
        self.assert_ag_stop_allow(guard_active)

        # Every non-NO_TOOL_CALL terminationReason MUST return {} immediately!
        for reason in (
            "USER_CANCELED",
            "ERROR",
            "MAX_INVOCATIONS",
            "MAX_FORCED_INVOCATIONS",
            "MAX_TOKEN_BUDGET_EXCEEDED",
            "TERMINAL_STEP_TYPE",
            "TERMINAL_CUSTOM_HOOK",
            "INJECTED_RESPONSE",
        ):
            _, resp = hooks_mod.handle_stop({
                "cwd": str(t),
                "conversationId": conv,
                "terminationReason": reason,
                "continuationActive": False,
            })
            self.assert_ag_stop_allow(resp)

        # Pure read-only Q&A (unregistered conversationId) is NOT false-blocked by pre-existing dirty train.py.
        _, qa_resp = hooks_mod.handle_stop({
            "cwd": str(t),
            "conversationId": "conv-readonly-qa",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
        })
        self.assert_ag_stop_allow(qa_resp)

        # .loom/STOP present MUST immediately return {} even for the active mutating conversation!
        (t / ".loom" / "STOP").write_text("stopped\n", encoding="utf-8")
        _, stop_file_resp = hooks_mod.handle_stop({
            "cwd": str(t),
            "conversationId": conv,
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
        })
        self.assert_ag_stop_allow(stop_file_resp)
        (t / ".loom" / "STOP").unlink()

        # Closing the cycle with `loom done` clears the reminder.
        self.set_state(t)
        self.ok("done", "--home", str(t), "principle", "Created train.py and updated state.")
        _, after_done = hooks_mod.handle_stop({
            "cwd": str(t),
            "conversationId": conv,
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
        })
        self.assert_ag_stop_allow(after_done)

        # Tampered + corrupt loom.toml after sealing MUST still emit continue on NO_TOOL_CALL.
        (t / "loom.toml").write_text("[[[invalid toml\n", encoding="utf-8")
        _, stop_corrupt = hooks_mod.handle_stop({
            "cwd": str(t),
            "conversationId": "conv-corrupt",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
        })
        self.assert_ag_stop_continue(stop_corrupt, "CHARTER.md or loom.toml changed")
        # And SessionStart fails open with strict {} on corrupt loom.toml!
        _, start_corrupt = hooks_mod.handle_session_start({
            "cwd": str(t),
            "conversationId": "conv-corrupt",
        })
        self.assertEqual(json.loads(start_corrupt), {})

    def test_session_start_strict_inject_steps_and_outside_unsealed_empty(self):
        outside = self.env_dir / "plain_start"
        outside.mkdir()
        code_o, out_o = hooks_mod.handle_session_start(
            {"cwd": str(outside), "conversationId": "c-out"},
            client="antigravity",
        )
        self.assertEqual(code_o, 0)
        self.assertEqual(json.loads(out_o), {})

        # Unsealed thread -> strict {} (never raw markdown).
        t = self.make_thread("t_ag_start", seal=False)
        code_u, out_u = hooks_mod.handle_session_start(
            {"cwd": str(t), "conversationId": "c-unsealed"},
            client="antigravity",
        )
        self.assertEqual(code_u, 0)
        self.assertEqual(json.loads(out_u), {})

        # Sealed thread -> strict double-nested injectSteps.systemMessage.systemMessage.
        self.ok("seal", "--home", str(t))
        code_s, out_s = hooks_mod.handle_session_start({
            "workspacePaths": [str(t)],
            "conversationId": "c-sealed",
            "hookEventName": "SessionStart",
        })
        self.assertEqual(code_s, 0)
        parsed = json.loads(out_s)
        self.assertEqual(set(parsed.keys()), {"injectSteps"})
        self.assertEqual(len(parsed["injectSteps"]), 1)
        step = parsed["injectSteps"][0]
        self.assertEqual(set(step.keys()), {"systemMessage"})
        inner = step["systemMessage"]
        self.assertEqual(set(inner.keys()), {"systemMessage"})
        self.assertIn("# Loom brief: cycle 1", inner["systemMessage"])

        # SessionStart registered baseline under conversationId -> subsequent code edit triggers Stop.
        (t / "exp.py").write_text("v = 1\n", encoding="utf-8")
        _, stop_after_start = hooks_mod.handle_stop({
            "workspacePaths": [str(t)],
            "conversationId": "c-sealed",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
        })
        self.assert_ag_stop_continue(stop_after_start, "exp.py")

        # Claude Code SessionStart remains raw markdown (100% backward compatible).
        _, claude_brief = hooks_mod.handle_session_start({"cwd": str(t), "session_id": "s-claude"})
        self.assertTrue(claude_brief.startswith("# Loom brief: cycle 1"))


class TestStandaloneCLIAndInstallScript(V06HooksBase):
    def test_standalone_hooks_cli_and_loom_hooks_cli_fail_open_and_strict_stdout(self):
        t = self.make_thread("t_cli_ag")

        # Standalone `--client antigravity pre-tool-use`: deny, allow, and malformed JSON fail-open.
        res_deny = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "--client", "antigravity", "pre-tool-use"],
            input=json.dumps({
                "cwd": str(t),
                "conversationId": "cli-1",
                "toolCall": {"id": "1", "name": "write_file", "args": {"Path": "CHARTER.md"}},
            }),
            capture_output=True, text=True,
        )
        self.assertEqual(res_deny.returncode, 0, res_deny.stderr)
        self.assertEqual(res_deny.stderr, "")
        self.assert_ag_deny(res_deny.stdout, "CHARTER.md")

        res_allow = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "--client", "antigravity", "pre-tool-use"],
            input=json.dumps({
                "cwd": str(t),
                "conversationId": "cli-1",
                "toolCall": {"id": "2", "name": "write_file", "args": {"Path": "train.py"}},
            }),
            capture_output=True, text=True,
        )
        self.assertEqual(res_allow.returncode, 0, res_allow.stderr)
        self.assertEqual(res_allow.stderr, "")
        self.assert_ag_allow(res_allow.stdout)

        # Malformed JSON & non-dict JSON -> exit 0, strict {"decision": "allow"} on stdout.
        res_bad_pre = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "--client", "antigravity", "pre-tool-use"],
            input="{broken-json",
            capture_output=True, text=True,
        )
        self.assertEqual(res_bad_pre.returncode, 0)
        self.assert_ag_allow(res_bad_pre.stdout)
        self.assertIn("malformed JSON", res_bad_pre.stderr)

        res_list_pre = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "--client", "antigravity", "pre-tool-use"],
            input="[1, 2, 3]",
            capture_output=True, text=True,
        )
        self.assertEqual(res_list_pre.returncode, 0)
        self.assert_ag_allow(res_list_pre.stdout)

        res_bad_stop = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "--client", "antigravity", "stop"],
            input="{broken-json",
            capture_output=True, text=True,
        )
        self.assertEqual(res_bad_stop.returncode, 0)
        self.assert_ag_stop_allow(res_bad_stop.stdout)
        self.assertIn("malformed JSON", res_bad_stop.stderr)

        # Internal exception fail-open for Antigravity emits strict {"decision": "allow"}.
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with mock.patch.object(hooks_mod, "handle_pre_tool_use", side_effect=RuntimeError("boom")), \
                mock.patch.object(sys, "stdin", io.StringIO('{"conversationId": "c1"}')), \
                contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = hooks_mod._run_hook_from_stdin("pre-tool-use", client="antigravity")
        self.assertEqual(rc, 0)
        self.assert_ag_allow(out_buf.getvalue())
        self.assertIn("failing open", err_buf.getvalue())

        # Standalone without `--client` auto-detects Antigravity from toolCall payload!
        res_auto = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "pre-tool-use"],
            input=json.dumps({
                "cwd": str(t),
                "toolCall": {"id": "3", "name": "write_to_file", "args": {"TargetFile": "loom.toml"}},
            }),
            capture_output=True, text=True,
        )
        self.assertEqual(res_auto.returncode, 0, res_auto.stderr)
        self.assert_ag_deny(res_auto.stdout, "loom.toml")

        # `loom hooks` CLI subcommand supports `--client antigravity` for stop & session-start too.
        res_start = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "hooks", "session-start", "--client", "antigravity"],
            input=json.dumps({"cwd": str(t), "conversationId": "cli-start"}),
            capture_output=True, text=True,
        )
        self.assertEqual(res_start.returncode, 0, res_start.stderr)
        parsed_start = json.loads(res_start.stdout)
        self.assertEqual(set(parsed_start.keys()), {"injectSteps"})
        self.assertIn("# Loom brief: cycle 1", parsed_start["injectSteps"][0]["systemMessage"]["systemMessage"])

        (t / "script.py").write_text("x = 1\n", encoding="utf-8")
        res_stop = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "hooks", "stop", "--client", "antigravity"],
            input=json.dumps({
                "cwd": str(t),
                "conversationId": "cli-start",
                "terminationReason": "NO_TOOL_CALL",
                "continuationActive": False,
            }),
            capture_output=True, text=True,
        )
        self.assertEqual(res_stop.returncode, 0, res_stop.stderr)
        self.assert_ag_stop_continue(res_stop.stdout, "script.py")

    def test_install_sh_syntax_and_temp_home_antigravity_and_all_hooks(self):
        # 1. bash -n syntax check.
        syntax = subprocess.run(["bash", "-n", str(INSTALL_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        # 2. `./install.sh antigravity` (without --hooks) prints helpful optional hint only.
        home1 = self.env_dir / "home_hint"
        home1.mkdir()
        env1 = {**os.environ, "HOME": str(home1)}
        res_hint = subprocess.run(
            ["bash", str(INSTALL_SCRIPT), "antigravity"],
            env=env1, capture_output=True, text=True,
        )
        self.assertEqual(res_hint.returncode, 0, res_hint.stdout + res_hint.stderr)
        self.assertTrue((home1 / ".gemini" / "config" / "skills" / "loom" / "scripts" / "hooks.py").is_file())
        self.assertFalse((home1 / ".gemini" / "config" / "hooks.json").exists())
        self.assertIn("--client antigravity --scope user", res_hint.stdout)

        # 3. `./install.sh antigravity --hooks` installs user hooks.json preserving unrelated hooks.
        ag_hooks = home1 / ".gemini" / "config" / "hooks.json"
        ag_hooks.parent.mkdir(parents=True, exist_ok=True)
        ag_hooks.write_text(json.dumps({"my-linter": {"PostToolUse": []}}), encoding="utf-8")
        res_ag = subprocess.run(
            ["bash", str(INSTALL_SCRIPT), "antigravity", "--hooks"],
            env=env1, capture_output=True, text=True,
        )
        self.assertEqual(res_ag.returncode, 0, res_ag.stdout + res_ag.stderr)
        self.assertEqual(hooks_mod.hooks_installed(ag_hooks, client="antigravity"), ["PreToolUse", "Stop"])
        ag_data = json.loads(ag_hooks.read_text(encoding="utf-8"))
        self.assertIn("my-linter", ag_data)
        self.assertNotIn("hooks", ag_data["loom"]["Stop"][0])

        # Execute the exact installed PreToolUse command from ~/.gemini/config (matching real Antigravity cwd!).
        t = self.make_thread("t_e2e_installed")
        installed_cmd = ag_data["loom"]["PreToolUse"][0]["hooks"][0]["command"]
        res_exec = subprocess.run(
            ["sh", "-c", installed_cmd],
            cwd=str(ag_hooks.parent),
            input=json.dumps({
                "conversationId": "e2e-1",
                "workspacePaths": [str(t)],
                "cwd": str(t),
                "toolCall": {"id": "t1", "name": "write_file", "args": {"Path": "CHARTER.md"}},
            }),
            capture_output=True, text=True,
        )
        self.assertEqual(res_exec.returncode, 0, res_exec.stderr)
        self.assert_ag_deny(res_exec.stdout, "CHARTER.md")

        # 4. `./install.sh all --hooks` installs BOTH Claude Code and Antigravity hooks cleanly.
        home2 = self.env_dir / "home_all"
        home2.mkdir()
        env2 = {**os.environ, "HOME": str(home2)}
        res_all = subprocess.run(
            ["bash", str(INSTALL_SCRIPT), "all", "--hooks"],
            env=env2, capture_output=True, text=True,
        )
        self.assertEqual(res_all.returncode, 0, res_all.stdout + res_all.stderr)
        claude_cfg = home2 / ".claude" / "settings.json"
        ag_cfg = home2 / ".gemini" / "config" / "hooks.json"
        self.assertEqual(hooks_mod.hooks_installed(claude_cfg, client="claude"), ["PreToolUse", "Stop"])
        self.assertEqual(hooks_mod.hooks_installed(ag_cfg, client="antigravity"), ["PreToolUse", "Stop"])

        # 5. `./install.sh grok --hooks` (non-hook agent) exits 0 with helpful note on stderr.
        home3 = self.env_dir / "home_grok"
        home3.mkdir()
        env3 = {**os.environ, "HOME": str(home3)}
        res_grok = subprocess.run(
            ["bash", str(INSTALL_SCRIPT), "grok", "--hooks"],
            env=env3, capture_output=True, text=True,
        )
        self.assertEqual(res_grok.returncode, 0, res_grok.stdout + res_grok.stderr)
        self.assertIn("antigravity --hooks", res_grok.stderr)


if __name__ == "__main__":
    unittest.main()
