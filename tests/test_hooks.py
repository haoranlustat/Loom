"""Tests for Loom's triple-client native lifecycle hooks (`skills/loom/scripts/hooks.py`).

Standard library only (Python 3.11+):
  PYTHONDONTWRITEBYTECODE=1 python3 -W default -m unittest tests/test_hooks.py -v

Covers Claude Code, OpenAI Codex (`apply_patch` + Bash), and Antigravity (`hooks.json`)
PreToolUse/Stop/SessionStart guards, strict thread-root containment, shell/wrapper/
substitution/stdin-forwarding defenses, `hooks.check_shell_command`, stepback/cleanup/
disk-stop parity, malformed/oversized/NUL/FIFO safety, and install/uninstall/health.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from _helpers import (
    HOOKS_SCRIPT,
    INSTALL_SCRIPT,
    LOOM_SCRIPT,
    LoomOpsTestBase,
    LoomTestBase,
    hooks_mod,
    loom,
)


class HooksTestBase(LoomTestBase):
    """Shared base for Claude Code, Codex, and Antigravity hook tests."""
    resolve_paths = True

    def assert_ag_allow(self, raw_out: str) -> None:
        self.assertTrue(raw_out.strip(), "Antigravity PreToolUse must emit explicit JSON, never empty string")
        self.assertEqual(json.loads(raw_out), {"decision": "allow"})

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
        self.assertEqual(json.loads(raw_out), {})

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

    def assert_codex_deny(self, raw_out: str, expected_substr: str = "") -> dict:
        self.assertTrue(raw_out.strip(), "expected deny JSON output")
        parsed = json.loads(raw_out)
        hso = parsed["hookSpecificOutput"]
        self.assertEqual(hso["hookEventName"], "PreToolUse")
        self.assertEqual(hso["permissionDecision"], "deny")
        if expected_substr:
            self.assertIn(expected_substr, hso["permissionDecisionReason"])
        return parsed

    def run_shell(self, cmd: str, cwd: Path, *, client: str = "claude", shell_cwd: str | None = None) -> tuple[int, str]:
        if client == "antigravity":
            args: dict = {"CommandLine": cmd}
            if shell_cwd is not None:
                args["Cwd"] = shell_cwd
            payload = {
                "cwd": str(cwd),
                "conversationId": "ag-v11",
                "toolCall": {"id": "c1", "name": "run_command", "args": args},
            }
            return hooks_mod.handle_pre_tool_use(payload, client="antigravity")
        ti: dict = {"command": cmd}
        if shell_cwd is not None:
            ti["cwd"] = shell_cwd
        payload = {
            "cwd": str(cwd),
            "session_id": f"{client}-v11",
            "tool_name": "Bash",
            "tool_input": ti,
        }
        return hooks_mod.handle_pre_tool_use(payload, client=client)

    def run_file_tool(self, tool_name: str, tool_input: dict, cwd: Path, *, client: str = "claude") -> tuple[int, str]:
        if client == "antigravity":
            payload = {
                "cwd": str(cwd),
                "conversationId": "ag-v11-file",
                "toolCall": {"id": "f1", "name": tool_name, "args": tool_input},
            }
            return hooks_mod.handle_pre_tool_use(payload, client="antigravity")
        payload = {
            "cwd": str(cwd),
            "session_id": f"{client}-v11-file",
            "tool_name": tool_name,
            "tool_input": tool_input,
        }
        return hooks_mod.handle_pre_tool_use(payload, client=client)

    def assert_denied_out(self, code: int, out: str, client: str, label: str = "", substr: str = "") -> None:
        self.assertEqual(code, 0, f"{client} returned non-zero on {label}")
        self.assertTrue(out.strip(), f"{client} failed to deny {label}")
        parsed = json.loads(out)
        if client == "antigravity":
            self.assertEqual(set(parsed.keys()), {"decision", "reason"}, f"non-strict protojson: {parsed}")
            self.assertEqual(parsed["decision"], "deny", f"{client} did not deny {label}: {parsed}")
            reason = parsed["reason"]
        else:
            hso = parsed["hookSpecificOutput"]
            self.assertEqual(hso["permissionDecision"], "deny", f"{client} did not deny {label}: {parsed}")
            reason = hso["permissionDecisionReason"]
        if substr:
            self.assertIn(substr, reason)

    def assert_allowed_out(self, code: int, out: str, client: str, label: str = "") -> None:
        self.assertEqual(code, 0, f"{client} returned non-zero on {label}")
        if client == "antigravity":
            self.assertEqual(json.loads(out), {"decision": "allow"}, f"false positive on {label}: {out}")
        else:
            self.assertEqual(out, "", f"{client} false positive on {label}: {out}")

    def assert_shell_denied(self, cmd: str, cwd: Path, *, clients=("claude", "codex", "antigravity"), substr: str = "") -> None:
        for client in clients:
            with self.subTest(cmd=cmd, client=client):
                code, out = self.run_shell(cmd, cwd, client=client)
                self.assert_denied_out(code, out, client, label=cmd, substr=substr)

    def assert_shell_allowed(self, cmd: str, cwd: Path, *, clients=("claude", "codex", "antigravity")) -> None:
        for client in clients:
            with self.subTest(cmd=cmd, client=client):
                code, out = self.run_shell(cmd, cwd, client=client)
                self.assert_allowed_out(code, out, client, label=cmd)


class TestInteractiveHooks(HooksTestBase):
    def test_hooks_install_idempotent_preserves_user_settings_and_uninstalls(self):
        settings = self.env_dir / "settings.json"
        settings.write_text(json.dumps({
            "theme": "dark",
            "hooks": {
                "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "echo user-hook"}]}],
            },
        }), encoding="utf-8")

        out_show = self.ok("hooks", "show")
        self.assertIn("PreToolUse", out_show)
        self.assertIn("Stop", out_show)

        self.ok("hooks", "install", "--settings", str(settings))
        self.ok("hooks", "install", "--settings", str(settings))  # idempotent second install
        data = json.loads(settings.read_text(encoding="utf-8"))
        self.assertEqual(data["theme"], "dark")
        self.assertEqual(len(data["hooks"]["PreToolUse"]), 2)  # 1 user hook + 1 Loom hook (not duplicated)
        self.assertEqual(len(data["hooks"]["Stop"]), 1)

        status_out = self.ok("hooks", "status", "--settings", str(settings))
        self.assertIn("PreToolUse, Stop", status_out)

        self.ok("hooks", "uninstall", "--settings", str(settings))
        after = json.loads(settings.read_text(encoding="utf-8"))
        self.assertEqual(after["theme"], "dark")
        self.assertEqual(len(after["hooks"]["PreToolUse"]), 1)
        self.assertEqual(after["hooks"]["PreToolUse"][0]["hooks"][0]["command"], "echo user-hook")
        self.assertNotIn("Stop", after["hooks"])

    def test_pre_tool_use_guards_sealed_files_bash_stepback_and_cleanup(self):
        # Outside a Loom thread -> fail-open (empty stdout, exit 0)
        outside = self.env_dir / "plain_dir"
        outside.mkdir()
        code, out = hooks_mod.handle_pre_tool_use({
            "cwd": str(outside), "tool_name": "Write", "tool_input": {"file_path": "CHARTER.md"},
        })
        self.assertEqual((code, out), (0, ""))

        # Unsealed thread: allows CHARTER.md edits during setup, still blocks .loom/ direct edits.
        t = self.make_thread("t_hooks", seal=False)
        _, allow_unsealed = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "tool_name": "Edit", "tool_input": {"file_path": "CHARTER.md"},
        })
        self.assertEqual(allow_unsealed, "")
        _, deny_dotloom = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "tool_name": "Write", "tool_input": {"file_path": ".loom/seal.json"},
        })
        self.assertEqual(json.loads(deny_dotloom)["hookSpecificOutput"]["permissionDecision"], "deny")

        # Sealed thread: blocks Edit/Write on CHARTER.md, loom.toml (case-insensitive), and Bash mutations.
        self.ok("seal", "--home", str(t))
        for bad_path in ("CHARTER.md", "charter.md", "LOOM.TOML", ".loom/cycles.jsonl"):
            _, resp = hooks_mod.handle_pre_tool_use({
                "cwd": str(t), "tool_name": "Edit", "tool_input": {"file_path": bad_path},
            })
            self.assertEqual(json.loads(resp)["hookSpecificOutput"]["permissionDecision"], "deny", bad_path)

        # Bash mutations blocked, read-only & loom CLI commands (even with `>` in quoted note) allowed!
        for bad_cmd in (
            "echo drift >> CHARTER.md",
            "rm -f .loom/seal.json",
            "sed -i 's/12/99/' loom.toml",
            "loom check && echo hack >> CHARTER.md",
            "python3 -c \"open('CHARTER.md', 'w').write('x')\"",
        ):
            _, resp = hooks_mod.handle_pre_tool_use({
                "cwd": str(t), "tool_name": "Bash", "tool_input": {"command": bad_cmd},
            })
            self.assertEqual(json.loads(resp)["hookSpecificOutput"]["permissionDecision"], "deny", bad_cmd)

        for ok_cmd in (
            "cat CHARTER.md",
            "cat CHARTER.md > scratch/copy.md",
            'loom done principle "Confirmed accuracy > 0.85 on validation split."',
            "loom check",
        ):
            _, resp = hooks_mod.handle_pre_tool_use({
                "cwd": str(t), "tool_name": "Bash", "tool_input": {"command": ok_cmd},
            })
            self.assertEqual(resp, "", f"false positive on {ok_cmd!r}: {resp}")

        # Stepback mode blocks code writes via PreToolUse while allowing STATE.md.
        for _ in range(4):
            self.set_state(t)
            self.ok("done", "--home", str(t), "principle", "Completed work cycle before stepback.")
        _, sb_deny = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "tool_name": "Write", "tool_input": {"file_path": "train.py"},
        })
        self.assertEqual(json.loads(sb_deny)["hookSpecificOutput"]["permissionDecision"], "deny")
        _, sb_allow_state = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "tool_name": "Write", "tool_input": {"file_path": "STATE.md"},
        })
        self.assertEqual(sb_allow_state, "")

    def test_stop_hook_session_tracking_loop_guard_and_standalone_cli(self):
        t = self.make_thread("t_stop_hook")
        # Clean sealed thread -> Stop allows cleanly.
        _, clean_stop = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s1", "stop_hook_active": False})
        self.assertEqual(clean_stop, "")

        # SessionStart records baseline; editing train.py without `loom done` triggers Stop block!
        _, brief_out = hooks_mod.handle_session_start({"cwd": str(t), "session_id": "s1"})
        self.assertIn("# Loom brief: cycle 1", brief_out)
        (t / "train.py").write_text("print('run')\n", encoding="utf-8")
        _, blocked = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s1", "stop_hook_active": False})
        parsed = json.loads(blocked)
        self.assertEqual(parsed["decision"], "block")
        self.assertIn("train.py", parsed["reason"])

        # stop_hook_active=True MUST exit cleanly with empty stdout (prevents infinite Stop loops).
        _, guard = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s1", "stop_hook_active": True})
        self.assertEqual(guard, "")

        # Closing the cycle with `loom done` clears the Stop reminder.
        self.set_state(t)
        self.ok("done", "--home", str(t), "principle", "Created train.py and updated state.")
        _, after_done = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s1", "stop_hook_active": False})
        self.assertEqual(after_done, "")

        # Standalone subprocess invocation (`python3 hooks.py pre-tool-use`) works & fails open on bad JSON.
        res_bad = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "pre-tool-use"],
            input="not-valid-json", capture_output=True, text=True,
        )
        self.assertEqual(res_bad.returncode, 0)
        self.assertEqual(res_bad.stdout, "")

        res_deny = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "pre-tool-use"],
            input=json.dumps({"cwd": str(t), "tool_name": "Write", "tool_input": {"file_path": "CHARTER.md"}}),
            capture_output=True, text=True,
        )
        self.assertEqual(res_deny.returncode, 0)
        self.assertEqual(json.loads(res_deny.stdout)["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_hooks_block_quoted_redirects_cd_rm_root_symlinks_and_multicycle_stop(self):
        t = self.make_thread("t_hooks_hard")
        for bypass_cmd in (
            'echo hack > "CHARTER.md"',
            "echo hack > 'loom.toml'",
            'echo hack >> ".loom/seal.json"',
            "echo hack>CHARTER.md",
            'echo hack > CH"ARTER".md',
            "cd .loom && rm seal.json",
            "rm -rf .",
            'python3 -c "import os; open(\'CHARTER.md\', \'w\').write(\'x\')"',
        ):
            _, resp = hooks_mod.handle_pre_tool_use({
                "cwd": str(t), "tool_name": "Bash", "tool_input": {"command": bypass_cmd},
            })
            self.assertTrue(resp, f"expected deny for {bypass_cmd!r}")
            self.assertEqual(json.loads(resp)["hookSpecificOutput"]["permissionDecision"], "deny", bypass_cmd)

        for ok_cmd in (
            'loom done principle "Confirmed accuracy > 0.85 | loss < 0.1; done."',
            "echo ok 2>&1",
            "cat CHARTER.md > scratch/ok.md",
        ):
            _, resp = hooks_mod.handle_pre_tool_use({
                "cwd": str(t), "tool_name": "Bash", "tool_input": {"command": ok_cmd},
            })
            self.assertEqual(resp, "", f"false positive for {ok_cmd!r}: {resp}")

        # Symlink inside thread pointing to CHARTER.md and ../CHARTER.md from subdirectory are denied.
        (t / "link_charter.md").symlink_to(t / "CHARTER.md")
        (t / "sub").mkdir()
        _, r_sym = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "tool_name": "Write", "tool_input": {"file_path": "link_charter.md"},
        })
        self.assertEqual(json.loads(r_sym)["hookSpecificOutput"]["permissionDecision"], "deny")
        _, r_sub = hooks_mod.handle_pre_tool_use({
            "cwd": str(t / "sub"), "tool_name": "Edit", "tool_input": {"file_path": "../CHARTER.md"},
        })
        self.assertEqual(json.loads(r_sub)["hookSpecificOutput"]["permissionDecision"], "deny")
        (t / "link_charter.md").unlink()

        # Multi-cycle session: Stop hook catches unclosed edits AFTER a closed cycle in the same session!
        hooks_mod.handle_session_start({"cwd": str(t), "session_id": "s_multi"})
        (t / "run.py").write_text("v = 1\n", encoding="utf-8")
        self.set_state(t)
        self.ok("done", "--home", str(t), "principle", "Closed cycle 1 cleanly.")
        _, clean_after_c1 = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s_multi", "stop_hook_active": False})
        self.assertEqual(clean_after_c1, "")
        (t / "run.py").write_text("v = 2\n", encoding="utf-8")
        _, blocked_c2 = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s_multi", "stop_hook_active": False})
        self.assertTrue(blocked_c2, "Stop hook missed 2nd-cycle unclosed edit in same session")
        self.assertEqual(json.loads(blocked_c2)["decision"], "block")
        self.assertIn("run.py", json.loads(blocked_c2)["reason"])

        # Tampered + corrupt loom.toml after sealing MUST still block in Stop hook.
        (t / "loom.toml").write_text("[[[invalid toml\n", encoding="utf-8")
        _, blocked_corrupt = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s_corrupt", "stop_hook_active": False})
        self.assertTrue(blocked_corrupt)
        self.assertEqual(json.loads(blocked_corrupt)["decision"], "block")


class TestHooksHardlinkAndFailOpen(HooksTestBase):

    def _pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def test_g5_hooks_hardlink_bash_baseline_readonly_qa_and_fail_open(self):
        t = self.make_thread("t_g5")

        # 1. Hardlinks inside and outside thread pointing to sealed files are denied.
        in_link = t / "charter_alias.md"
        out_link = self.env_dir / "ext_toml_link.toml"
        os.link(t / "CHARTER.md", in_link)
        os.link(t / "loom.toml", out_link)
        for tool_name, tool_input in (
            ("Edit", {"file_path": str(in_link)}),
            ("Write", {"file_path": str(out_link)}),
            ("Bash", {"command": f"echo drift >> {in_link.name}"}),
        ):
            _, resp = hooks_mod.handle_pre_tool_use({
                "cwd": str(t), "tool_name": tool_name, "tool_input": tool_input,
            })
            self.assertTrue(resp, f"expected deny on hardlink via {tool_name}")
            self.assertEqual(json.loads(resp)["hookSpecificOutput"]["permissionDecision"], "deny")
        in_link.unlink()
        out_link.unlink()

        # 2. Bash-only session registers baseline in PreToolUse and catches code edits in Stop.
        _, allow_bash = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "session_id": "s_bash", "tool_name": "Bash",
            "tool_input": {"command": "echo 'x = 1' > via_bash.py"},
        })
        self.assertEqual(allow_bash, "")
        (t / "via_bash.py").write_text("x = 1\n", encoding="utf-8")
        _, stop_bash = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s_bash", "stop_hook_active": False})
        self.assertTrue(stop_bash, "Stop hook should catch Bash-only session code change")
        self.assertEqual(json.loads(stop_bash)["decision"], "block")
        self.assertIn("via_bash.py", json.loads(stop_bash)["reason"])

        # 3. Pure read-only Q&A session (unregistered session_id) is NOT false-blocked by pre-existing dirty code.
        _, stop_qa = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s_readonly_qa", "stop_hook_active": False})
        self.assertEqual(stop_qa, "", f"read-only Q&A was false-blocked: {stop_qa}")

        # Yet tampered CHARTER.md STILL blocks even for unregistered read-only session_id!
        orig_charter = (t / "CHARTER.md").read_text(encoding="utf-8")
        (t / "CHARTER.md").write_text(orig_charter + "\nTampered.\n", encoding="utf-8")
        _, stop_tamper = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s_readonly_qa", "stop_hook_active": False})
        self.assertTrue(stop_tamper)
        self.assertEqual(json.loads(stop_tamper)["decision"], "block")
        (t / "CHARTER.md").write_text(orig_charter, encoding="utf-8")

        # 4. _run_hook_from_stdin strictly fails open on unexpected internal exceptions.
        err_buf = io.StringIO()
        with mock.patch.object(hooks_mod, "handle_pre_tool_use", side_effect=RuntimeError("boom")), \
                mock.patch.object(sys, "stdin", io.StringIO('{"cwd": "."}')), \
                contextlib.redirect_stderr(err_buf):
            rc = hooks_mod._run_hook_from_stdin("pre-tool-use")
        self.assertEqual(rc, 0)
        self.assertIn("failing open", err_buf.getvalue())


class TestHookSessionLRU(HooksTestBase):

    def test_hook_session_lru_cap_16_and_flock_concurrency(self):
        t = self.make_thread("t_hooks_lru")
        thread = loom.Thread(str(t))

        # Insert 20 distinct sessions via SessionStart -> capped at 16 (s04..s19 kept).
        for i in range(20):
            code, _ = hooks_mod.handle_session_start({"cwd": str(t), "session_id": f"s{i:02d}"})
            self.assertEqual(code, 0)

        sessions = hooks_mod._load_hook_sessions(thread.store)
        self.assertEqual(len(sessions), hooks_mod.MAX_HOOK_SESSIONS)
        self.assertEqual(list(sessions.keys()), [f"s{i:02d}" for i in range(4, 20)])
        self.assertTrue((thread.store / "hook_session.lock").is_file())

        # Touch oldest surviving session s04 via PreToolUse (moves s04 to MRU end).
        code, resp = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "session_id": "s04", "tool_name": "Write",
            "tool_input": {"file_path": "train.py"},
        })
        self.assertEqual(code, 0)
        self.assertEqual(resp, "")

        # Adding s20 evicts s05 (now oldest), while recently-touched s04 survives!
        hooks_mod.handle_session_start({"cwd": str(t), "session_id": "s20"})
        sessions_after = hooks_mod._load_hook_sessions(thread.store)
        self.assertEqual(len(sessions_after), hooks_mod.MAX_HOOK_SESSIONS)
        self.assertIn("s04", sessions_after)
        self.assertNotIn("s05", sessions_after)
        self.assertEqual(list(sessions_after.keys())[-2:], ["s04", "s20"])

        # Concurrent multi-threaded baseline updates remain valid JSON & bounded <= 16.
        errors: list[BaseException] = []

        def concurrent_touch(idx: int):
            try:
                for step in range(5):
                    hooks_mod._ensure_session_baseline(
                        loom, thread, f"thr_{idx}_{step}", overwrite=True,
                    )
            except BaseException as exc:
                errors.append(exc)

        workers = [threading.Thread(target=concurrent_touch, args=(i,)) for i in range(6)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()

        self.assertEqual(errors, [])
        final_sessions = hooks_mod._load_hook_sessions(thread.store)
        self.assertEqual(len(final_sessions), hooks_mod.MAX_HOOK_SESSIONS)


class TestAntigravityConfigAndInstaller(HooksTestBase):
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


class TestAntigravityPreToolUse(HooksTestBase):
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


class TestAntigravityStopAndSessionStart(HooksTestBase):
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


class TestStandaloneCLIAndInstallScript(HooksTestBase):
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


class TestHooksHealth(LoomOpsTestBase):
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


class TestCodexHooksConfigAndHealth(HooksTestBase):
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


class TestApplyPatchAndCodexRuntime(HooksTestBase):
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


class TestShellGuardHardening(unittest.TestCase):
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

    def tearDown(self):
        loom.disk, loom.gpus = self._probes
        os.chdir(self._cwd)
        os.environ.clear()
        os.environ.update(self._env_backup)
        self._env_tmp.cleanup()
        self._tmp.cleanup()

    def ok(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = loom.main(list(argv))
        self.assertEqual(code, 0, out.getvalue())
        return out.getvalue()

    def make_thread(self, name: str, *, seal: bool = True) -> Path:
        folder = self.root / name
        self.ok("init", str(folder))
        charter = re.sub(r"<[^>]+>", f"Research objective for {folder.name}.", loom.CHARTER_TEMPLATE)
        (folder / "CHARTER.md").write_text(charter, encoding="utf-8")
        (folder / "loom.toml").write_text(self.limits, encoding="utf-8")
        if seal:
            self.ok("seal", "--home", str(folder))
        return folder

    def _run_shell_hook(self, cmd: str, cwd: Path, client: str = "claude") -> tuple[int, str]:
        if client == "antigravity":
            payload = {
                "cwd": str(cwd),
                "conversationId": "ag-v10",
                "toolCall": {"id": "c1", "name": "run_command", "args": {"CommandLine": cmd}},
            }
            return hooks_mod.handle_pre_tool_use(payload, client="antigravity")
        payload = {
            "cwd": str(cwd),
            "session_id": f"{client}-v10",
            "tool_name": "Bash",
            "tool_input": {"command": cmd},
        }
        return hooks_mod.handle_pre_tool_use(payload, client=client)

    def assert_denied(self, cmd: str, cwd: Path, client: str = "claude") -> None:
        code, out = self._run_shell_hook(cmd, cwd, client=client)
        self.assertEqual(code, 0, f"{client} returned non-zero on {cmd!r}")
        self.assertTrue(out.strip(), f"{client} failed to deny {cmd!r}")
        parsed = json.loads(out)
        if client == "antigravity":
            self.assertEqual(set(parsed.keys()), {"decision", "reason"}, f"non-strict protojson: {parsed}")
            self.assertEqual(parsed["decision"], "deny", f"{client} did not deny {cmd!r}: {parsed}")
        else:
            self.assertEqual(
                parsed["hookSpecificOutput"]["permissionDecision"],
                "deny",
                f"{client} did not deny {cmd!r}: {parsed}",
            )

    def assert_allowed(self, cmd: str, cwd: Path, client: str = "claude") -> None:
        code, out = self._run_shell_hook(cmd, cwd, client=client)
        self.assertEqual(code, 0, f"{client} returned non-zero on {cmd!r}")
        if client == "antigravity":
            self.assertEqual(json.loads(out), {"decision": "allow"}, f"false positive on {cmd!r}: {out}")
        else:
            self.assertEqual(out, "", f"{client} false positive on {cmd!r}: {out}")

    def test_wrapper_unwrapping_blocks_mutations_and_allows_benign(self):
        t = self.make_thread("t_wrappers")
        blocked = [
            "env rm CHARTER.md",
            "env -i FOO=1 -u HOME rm -f loom.toml",
            "env --unset HOME -- mv CHARTER.md backup.md",
            "env -S 'rm -f CHARTER.md'",
            "env --split-string='rm loom.toml'",
            "/usr/bin/env rm -rf .loom",
            "command rm loom.toml",
            "command -p rm -f CHARTER.md",
            "exec rm -f CHARTER.md",
            "exec -c -a fake rm loom.toml",
            "nice rm CHARTER.md",
            "nice -n 10 mv loom.toml other.toml",
            "nice -5 rm -rf .loom",
            "nohup mv CHARTER.md x",
            "timeout 10 rm -rf .loom",
            "timeout -k 5 -s KILL 10s rm -f CHARTER.md",
            "sudo rm -f CHARTER.md",
            "sudo -u root -E -n rm -rf .loom",
            "sudo -E env FOO=1 timeout 30 nice -n 5 nohup command -p rm CHARTER.md",
        ]
        for cmd in blocked:
            for client in ("claude", "codex", "antigravity"):
                with self.subTest(cmd=cmd, client=client):
                    self.assert_denied(cmd, t, client=client)

        # Wrapper chdir (`env -C` / `sudo -D`) and attached/bundled flags targeting sealed thread MUST DENY!
        for cmd in (
            f"env -C {t} rm CHARTER.md",
            f"env -C{t} rm CHARTER.md",
            f"env -iC {t} rm CHARTER.md",
            f"env -iC{t} rm loom.toml",
            f"env --chdir={t} rm loom.toml",
            f"sudo -D {t} rm .loom/seal.json",
            f"sudo -D{t} rm CHARTER.md",
            f"sudo -ED {t} rm loom.toml",
            f"sudo -ED{t} rm .loom/seal.json",
        ):
            for client in ("claude", "codex", "antigravity"):
                with self.subTest(cmd=cmd, client=client):
                    self.assert_denied(cmd, self.root, client=client)

        for cmd in (
            "env -S'rm CHARTER.md'",
            "env -iS'rm -f loom.toml'",
            "env -iu HOME rm CHARTER.md",
            "env -iuHOME rm .loom/seal.json",
            "sudo -Eu root rm CHARTER.md",
            "sudo -Euroot rm loom.toml",
        ):
            for client in ("claude", "codex", "antigravity"):
                with self.subTest(cmd=cmd, client=client):
                    self.assert_denied(cmd, t, client=client)

        # Benign wrapped commands (read-only, loom CLI, `command -v`) MUST stay ALLOWED!
        allowed = [
            "env FOO=1 cat CHARTER.md",
            "command -v rm",
            "command -V rm",
            "timeout 10 cat loom.toml",
            "nice -n 10 python3 train.py",
            "nohup python3 train.py",
            'env FOO=1 loom done principle "Confirmed accuracy > 0.90."',
        ]
        for cmd in allowed:
            for client in ("claude", "codex", "antigravity"):
                with self.subTest(cmd=cmd, client=client):
                    self.assert_allowed(cmd, t, client=client)

    def test_inplace_edit_flags_sed_perl_awk_blocked_and_readonly_allowed(self):
        t = self.make_thread("t_inplace")
        blocked = [
            "sed --in-place 's/foo/bar/' CHARTER.md",
            "sed --in-place=.bak 's/foo/bar/' loom.toml",
            "sed -ni 's/foo/bar/p' CHARTER.md",
            "sed -Ei 's/12/99/' loom.toml",
            "gsed -i'' -- 's/a/b/' CHARTER.md",
            "perl -pi -e 's/foo/bar/' CHARTER.md",
            "perl -pie 's/foo/bar/' loom.toml",
            "perl -i.bak -pe 's/foo/bar/' CHARTER.md",
            "awk -i inplace '{print}' CHARTER.md",
            "gawk -i inplace '{print}' loom.toml",
            "gawk -iinplace '{print}' .loom/seal.json",
            "awk --include=inplace '{print}' CHARTER.md",
            "gawk -i inplace.awk '{print}' CHARTER.md",
            "gawk -iinplace.awk '{print}' loom.toml",
            "gawk --include=inplace.awk '{print}' loom.toml",
            "gawk --include inplace.awk '{print}' .loom/seal.json",
            "gawk -i /usr/share/awk/inplace.awk '{print}' CHARTER.md",
            "awk --include=/usr/local/share/awk/inplace '{print}' loom.toml",
            "mawk -i inplace.awk '{print}' CHARTER.md",
            "env timeout 10 perl -pi -e 's/a/b/' CHARTER.md",
        ]
        for cmd in blocked:
            for client in ("claude", "codex", "antigravity"):
                with self.subTest(cmd=cmd, client=client):
                    self.assert_denied(cmd, t, client=client)

        allowed = [
            "sed 's/foo/bar/' CHARTER.md",
            "sed -n '1,10p' CHARTER.md",
            "sed -e 's/-i/x/' loom.toml",
            "perl -pe 's/foo/bar/' CHARTER.md",
            "perl -Ilib -e 'print 1' CHARTER.md",
            "awk '{print $1}' CHARTER.md",
            "gawk -i mylib.awk '{print}' CHARTER.md",
            "gawk --include=my_inplace.awk '{print}' loom.toml",
            "sed --in-place 's/foo/bar/' train.py",
            "perl -pi -e 's/foo/bar/' train.py",
            "awk -i inplace '{print}' train.py",
        ]
        for cmd in allowed:
            for client in ("claude", "codex", "antigravity"):
                with self.subTest(cmd=cmd, client=client):
                    self.assert_allowed(cmd, t, client=client)

    def test_destructive_git_guards_and_benign_git_commands(self):
        t = self.make_thread("t_git_guard")
        t_unsealed = self.make_thread("t_git_unsealed", seal=False)
        hl = t / "charter_hl.md"
        sym = t / "toml_sym.toml"
        os.link(t / "CHARTER.md", hl)
        sym.symlink_to(t / "loom.toml")

        try:
            blocked_in_thread = [
                "git rm CHARTER.md",
                "git rm -f loom.toml",
                "git rm -rf .loom",
                "git rm -rf .",
                "git mv CHARTER.md CHARTER.bak",
                "git mv notes.md CHARTER.md",
                "git checkout -- CHARTER.md",
                "git checkout HEAD -- loom.toml",
                "git checkout CHARTER.md",
                "git checkout -- .",
                "git restore CHARTER.md",
                "git restore --source HEAD~1 loom.toml",
                "git restore -s HEAD~1 -- .loom/seal.json",
                "git restore .",
                "git clean -fd .loom",
                "git clean -fdx",
                "git clean -fd",
                "git clean -f CHARTER.md",
                "git clean -fdx -enone",
                "git clean -fde*.bin",
                "git clean -f -en",
                "git clean -fde*.n",
                "git reset --hard",
                "git reset --hard HEAD~1",
                "git reset --merge",
                "git reset --merge HEAD~1",
                "git checkout -f",
                "git checkout -f main",
                "git checkout --force main",
                "git checkout -fb feat",
                "git switch -f main",
                "git switch --force main",
                "git switch --discard-changes main",
                "git checkout -- :(top)CHARTER.md",
                "git restore :/loom.toml",
                "git rm CHARTER.*",
                "git checkout -- loom.*",
                "git rm -rf .loom*",
                "git rm *.toml",
                f"git rm {hl.name}",
                f"git checkout -- {sym.name}",
                "timeout 10 git reset --hard",
                "env GIT_PAGER=cat git checkout -- CHARTER.md",
            ]
            for cmd in blocked_in_thread:
                for client in ("claude", "codex", "antigravity"):
                    with self.subTest(cmd=cmd, client=client):
                        self.assert_denied(cmd, t, client=client)

            # Subdirectory git pathspec magic (`:(top)`, `:/`) and parent globs MUST DENY,
            # while subdirectory-local `*.md` MUST stay ALLOWED!
            sub_dir = t / "sub"
            sub_dir.mkdir(exist_ok=True)
            for cmd in (
                "git checkout -- :(top)CHARTER.md",
                "git restore :/loom.toml",
                "git checkout -- :(top)CHARTER.*",
                "git checkout -- ../CHARTER.*",
            ):
                for client in ("claude", "codex", "antigravity"):
                    with self.subTest(cmd=cmd, cwd="sub", client=client):
                        self.assert_denied(cmd, sub_dir, client=client)
            for client in ("claude", "codex", "antigravity"):
                with self.subTest(cmd="git checkout -- *.md", cwd="sub", client=client):
                    self.assert_allowed("git checkout -- *.md", sub_dir, client=client)

            # `git -C <thread>` and `--work-tree=<thread>` (including combined `-C /tmp`) MUST DENY!
            for cmd in (
                f"git -C {t} rm CHARTER.md",
                f"git -C {t} reset --hard",
                f"git -C{t} restore loom.toml",
                f"git --work-tree={t} checkout -- CHARTER.md",
                f"git --work-tree={t} -C /tmp reset --hard",
                f"git --work-tree={t} -C /tmp rm CHARTER.md",
                f"git --work-tree={t.name} -C {self.root} rm CHARTER.md",
                f"git -C {self.root} rm {t.name}/CHARTER.md",
                f"git -C {self.root} rm {t.name}/CHARTER.*",
            ):
                for client in ("claude", "codex", "antigravity"):
                    with self.subTest(cmd=cmd, client=client):
                        self.assert_denied(cmd, self.root, client=client)
            # Also verify `--work-tree=<t> -C /tmp` when invoked from an unrelated directory (`/tmp`)!
            tmp_path = Path("/tmp")
            for cmd in (
                f"git --work-tree={t} -C /tmp reset --hard",
                f"git --work-tree={t} -C /tmp rm CHARTER.md",
                f"git --work-tree={t.name} -C {self.root} rm CHARTER.md",
            ):
                for client in ("claude", "codex", "antigravity"):
                    with self.subTest(cmd=cmd, cwd="/tmp", client=client):
                        self.assert_denied(cmd, tmp_path, client=client)

            # `git -C .. reset --hard` from sealed thread inside shared parent repo MUST DENY!
            self.assert_denied("git -C .. reset --hard", t, client="claude")
            self.assert_denied("git -C .. reset --hard", t, client="antigravity")

            # Unsealed thread: `git reset --hard` is allowed (not sealed yet), while `git rm .loom` still blocked!
            self.assert_allowed("git reset --hard", t_unsealed, client="claude")
            self.assert_denied("git rm -rf .loom", t_unsealed, client="claude")

            # Benign git commands MUST ALWAYS be allowed across all 3 clients!
            benign = [
                "git status",
                "git diff",
                "git diff CHARTER.md",
                "git log -n 5 --oneline",
                "git add train.py",
                "git commit -m 'update train.py'",
                "git checkout -b feat-exp",
                "git checkout -b fix",
                "git checkout -bfix",
                "git checkout main",
                "git checkout -- train.py",
                "git checkout -- *.py",
                "git switch main",
                "git switch -c feat",
                "git switch -c fix",
                "git restore train.py",
                "git restore --staged train.py",
                "git reset --soft HEAD~1",
                "git reset HEAD train.py",
                "git rm scratch/*.tmp",
                "git clean -nd",
                "git clean -fdn",
                "git clean --dry-run -fd",
                "git clean -fd scratch",
                f"git -C {self.env_dir} reset --hard",
            ]
            for cmd in benign:
                for client in ("claude", "codex", "antigravity"):
                    with self.subTest(cmd=cmd, client=client):
                        self.assert_allowed(cmd, t, client=client)
        finally:
            hl.unlink(missing_ok=True)
            sym.unlink(missing_ok=True)


class TestHooksThreadRootContainment(HooksTestBase):
    def test_file_tools_and_apply_patch_containment_and_symlinks(self):
        t = self.make_thread("t_contain")
        sibling = self.make_thread("t_sibling")
        outside = self.env_dir / "outside_dir"
        outside.mkdir()
        outside_file = outside / "victim.txt"
        outside_file.write_text("precious\n", encoding="utf-8")

        sym_file = t / "escape_file.txt"
        sym_dir = t / "escape_dir"
        sym_file.symlink_to(outside_file)
        sym_dir.symlink_to(outside)

        try:
            # 1. File write tools escaping via .., abs path, ~, symlink file, symlink dir, or sibling thread.
            file_escapes = [
                ("Write", {"file_path": "../outside.py"}, "claude"),
                ("Edit", {"file_path": str(outside_file)}, "claude"),
                ("MultiEdit", {"edits": [{"file_path": "~/outside_secret.txt"}]}, "claude"),
                ("Write", {"file_path": sym_file.name}, "claude"),
                ("Write", {"file_path": f"{sym_dir.name}/brand_new.txt"}, "claude"),
                ("Write", {"file_path": str(sibling / "train.py")}, "codex"),
                ("write_file", {"Path": "../outside.py"}, "antigravity"),
                ("write_to_file", {"TargetFile": str(outside_file)}, "antigravity"),
                ("edit_file", {"Path": f"{sym_dir.name}/new.py"}, "antigravity"),
                ("replace_file_content", {"TargetFile": str(sibling / "train.py")}, "antigravity"),
                ("delete_file", {"path": "../outside.py"}, "claude"),
                ("move_file", {"old_path": "train.py", "new_path": "../outside.py"}, "claude"),
            ]
            for tool, ti, client in file_escapes:
                with self.subTest(tool=tool, ti=ti, client=client):
                    code, out = self.run_file_tool(tool, ti, t, client=client)
                    self.assert_denied_out(code, out, client, label=f"{tool}:{ti}", substr="escapes thread root")

            # 2. Codex apply_patch escapes (Add/Update/Delete/Move to + symlinks + extra spaces + Delete .)
            patch_escapes = [
                "*** Begin Patch\n*** Delete File: ../outside.txt\n*** End Patch",
                f"*** Begin Patch\n*** Update File: {outside_file}\n@@\n-a\n+b\n*** End Patch",
                "*** Begin Patch\n*** Add File: ~/evil.py\n+x=1\n*** End Patch",
                "*** Begin Patch\n*** Update File: ok.py\n*** Move to: ../escaped.py\n*** End Patch",
                f"*** Begin Patch\n*** Delete File: {sym_file.name}\n*** End Patch",
                f"*** Begin Patch\n*** Add File: {sym_dir.name}/sneak.py\n+x=1\n*** End Patch",
                f"*** Begin Patch\n*** Update  File : {sibling / 'train.py'}\n*** End Patch",
                {"custom_blob": "*** Begin Patch\n*** Delete File: ../outside.txt\n*** End Patch"},
            ]
            for patch in patch_escapes:
                with self.subTest(patch=patch):
                    code, out = hooks_mod.handle_pre_tool_use(
                        {"cwd": str(t), "session_id": "cx-esc", "tool_name": "apply_patch", "tool_input": patch},
                        client="codex",
                    )
                    self.assert_denied_out(code, out, "codex", label=str(patch), substr="escapes thread root")

            # `*** Delete File: .` blocks thread root deletion.
            code_dot, out_dot = hooks_mod.handle_pre_tool_use(
                {"cwd": str(t), "session_id": "cx-dot", "tool_name": "apply_patch",
                 "tool_input": "*** Begin Patch\n*** Delete File: .\n*** End Patch"},
                client="codex",
            )
            self.assert_denied_out(code_dot, out_dot, "codex", label="delete dot", substr="thread root")

            # 3. Cross-thread Cwd escape via run_command/Bash MUST DENY!
            for client in ("claude", "codex", "antigravity"):
                for bad_cwd in (str(sibling), str(outside)):
                    with self.subTest(client=client, bad_cwd=bad_cwd):
                        code, out = self.run_shell("rm -f train.py", t, client=client, shell_cwd=bad_cwd)
                        self.assert_denied_out(code, out, client, label=f"cwd={bad_cwd}", substr="escapes thread root")

            # 4. In-thread writes and apply_patch still allowed cleanly!
            code_ok, out_ok = self.run_file_tool("write_to_file", {"TargetFile": "sub/model.py"}, t, client="antigravity")
            self.assert_allowed_out(code_ok, out_ok, "antigravity", label="in-thread write")
        finally:
            sym_file.unlink(missing_ok=True)
            sym_dir.unlink(missing_ok=True)

    def test_shell_destructive_ops_redirects_and_interpreters_cannot_escape_thread_root(self):
        t = self.make_thread("t_shell_contain")
        outside = self.env_dir / "outside_shell"
        outside.mkdir()
        outside_file = outside / "keep.txt"
        outside_file.write_text("keep\n", encoding="utf-8")
        sym_dir = t / "out_sym"
        sym_dir.symlink_to(outside)

        try:
            blocked = [
                # Basic destructive & mutating commands escaping via .., abs, ~, symlink
                "rm -rf ../outside_shell",
                f"rm -f {outside_file}",
                "rm -rf ~/important_dir",
                f"rm -rf {sym_dir.name}/keep.txt",
                f"rm -rf {sym_dir.name}/../victim*",
                "rm -rf out_sy*/../victim*",
                "rm -rf $TMPDIR/victim.txt",
                f"env -S 'rm -rf {outside_file}'",
                f"env --split-string='rm -rf {outside_file}'",
                f"env --chdir={outside} rm -f keep.txt",
                f"sudo -D {outside} rm -f keep.txt",
                "rmdir ../outside_shell",
                f"unlink {outside_file}",
                "mv train.py ../escaped.py",
                f"mv {outside_file} scratch/stolen.txt",
                "mv -t ../outside_shell train.py",
                "mv --target-directory=../outside_shell train.py",
                "cp train.py ../escaped.py",
                "cp -t ../outside_shell train.py",
                "cp -t../outside_shell train.py",
                "cp --target-directory=../outside_shell train.py",
                "truncate -s 0 ../outside_shell/keep.txt",
                f"dd if=/dev/zero of={outside_file} bs=1 count=1",
                "tee ../outside.txt",
                "sponge ../outside.txt",
                "touch ../outside_new.txt",
                "chmod 777 ../outside_shell",
                f"chown root {outside_file}",
                "install -m 644 train.py ../outside.py",
                "ln ../outside_shell/keep.txt local_hardlink.txt",
                "ln -s train.py ../outside_link.py",
                "shred ../outside_shell/keep.txt",
                # Shell redirections escaping root
                "echo hack > ../outside.txt",
                f"echo hack >> {outside_file}",
                "echo hack >| ../outside.txt",
                "echo hack <> ../outside.txt",
                "echo hack &> ../outside.txt",
                "echo hack &>> ../outside.txt",
                "echo hack > ~/escaped.txt",
                f"echo hack > {sym_dir.name}/pwned.txt",
                "cd .. && echo hack > escaped.txt",
                "cd / && rm -rf victim",
                "pushd .. && rm -f victim.txt",
                # Archive / transfer / patch / editor escapes
                "rsync -a --delete scratch/ ../outside_shell/",
                "tar -xf archive.tar -C ../outside_shell",
                "cd .. && tar -xf archive.tar",
                "unzip archive.zip -d ../outside_shell",
                "cd .. && unzip archive.zip",
                "curl -o ../outside.txt https://example.com",
                "curl --output-dir ../outside_shell -O https://example.com/a",
                "cd .. && curl -O https://example.com/a",
                "wget -O ../outside.txt https://example.com",
                "wget -P ../outside_shell https://example.com",
                "patch -d ../outside_shell -p1",
                "ed ../outside.txt",
                # In-place editors escaping root
                "sed -i 's/a/b/' ../outside.txt",
                "sed -i '' 's/a/b/' ../outside.txt",
                "perl -pi -e 's/a/b/' ../outside.txt",
                "awk -i inplace '{print}' ../outside.txt",
                "ruby -pi -e 'gsub(/a/, \"b\")' ../outside.txt",
                # Destructive git commands escaping root
                "git clean -fd ../outside_shell",
                f"git -C {outside} clean -fd",
                f"git -C {outside} rm foo.py",
                "git rm ../outside.py",
                "git mv train.py ../outside.py",
                "git checkout -- ../outside.py",
                "git restore ../outside.py",
                # find / xargs escaping root
                "find .. -delete",
                f"find {outside} -delete",
                "find .. -exec rm -rf {} +",
                "printf '../outside.txt\\n' | xargs rm -f",
                "find .. -type f | xargs rm -f",
                # Inline interpreters (python, perl, ruby, node) escaping root
                "python3 -c \"import shutil; shutil.rmtree('../outside_shell')\"",
                "python3 -uc \"import os; os.remove('../outside.txt')\"",
                "python3 -c\"from os import remove; remove('../outside.txt')\"",
                "python3 -c \"open('../outside.txt', 'w').write('x')\"",
                "python3 -c \"open(mode='w', file='../outside.txt').write('x')\"",
                "python3 -c \"from pathlib import Path; (Path.home() / 'victim').unlink()\"",
                "python3 -c \"import subprocess; subprocess.run(['rm', '-rf', '../outside_shell'])\"",
                "python3 -c \"import os; os.system('rm -rf ../outside_shell')\"",
                "python3 <<EOF\nimport shutil\nshutil.rmtree('../outside_shell')\nEOF",
                "cat <<EOF | python3\nimport os\nos.unlink('../outside.txt')\nEOF",
                "perl -e 'unlink \"../outside.txt\"'",
                "perl -E 'use File::Path qw(rmtree); rmtree(\"../outside_shell\")'",
                "ruby -e 'File.delete(\"../outside.txt\")'",
                "ruby -e 'require \"fileutils\"; FileUtils.rm_rf(\"../outside_shell\")'",
                "node -e 'require(\"fs\").unlinkSync(\"../outside.txt\")'",
                "node --eval 'require(\"fs\").rmSync(\"../outside_shell\", {recursive: true})'",
                "node -e 'require(\"fs\").unlinkSync(`../outside.txt`)'",
                "node -e 'require(\"child_process\").execSync(\"rm -rf ../outside_shell\")'",
            ]
            for cmd in blocked:
                self.assert_shell_denied(cmd, t)

            # Safe devices, read-only external reads, and in-thread mutations MUST stay allowed!
            allowed = [
                "echo ok > /dev/null",
                "python3 train.py >/dev/null 2>&1",
                "echo err >&2",
                "echo msg > /dev/stderr",
                "dd if=/dev/zero of=/dev/null bs=1 count=1",
                f"cat {outside_file}",
                f"cp {outside_file} scratch/copied.txt",
                f"ln -s {outside_file} scratch/data_link.txt",
                "cd .. && ls",
                "sed -i '/pattern/d' train.py",
                "sed -i '' '/pattern/d' train.py",
                "sed -i .bak '/pattern/d' train.py",
                "tar -tf ../outside.tar",
                "unzip -l ../outside.zip",
                "python3 -c \"s = open('/shared/data.csv').read(); open('scratch/summary.txt', 'w').write(s)\"",
                'echo "path > /etc/hosts"',
                "python3 -c \"print('a > /tmp/x')\"",
                "python3 train.py # comment > /outside/not_a_redirect",
            ]
            for cmd in allowed:
                self.assert_shell_allowed(cmd, t)

            # Linux-parity check: when TMPDIR is unset in os.environ, $TMPDIR and any $UNSET_VAR
            # root-escape or protected-file expansion MUST still be blocked without false positives.
            with mock.patch.dict(os.environ):
                os.environ.pop("TMPDIR", None)
                unset_blocked = [
                    "rm -rf $TMPDIR/victim.txt",
                    "rm -rf $TMPDIR",
                    "rm -rf $UNSET_VAR/victim.txt",
                    "rm -rf ${UNSET_VAR}../outside_shell",
                    "rm -f ${UNSET_PREFIX}CHARTER.md",
                    "cd $UNSET_VAR/tmp && rm -f victim.txt",
                ]
                for cmd in unset_blocked:
                    self.assert_shell_denied(cmd, t)
                unset_allowed = [
                    "rm -f scratch/run_${UNSET_SEED}.log",
                    "rm -f $UNSET_SINGLE",
                    "TMPDIR=scratch rm -f $TMPDIR/ok.log",
                ]
                for cmd in unset_allowed:
                    self.assert_shell_allowed(cmd, t)
        finally:
            sym_dir.unlink(missing_ok=True)


class TestSealAndShellBypassHardening(HooksTestBase):
    def test_qa_mutants_subshells_substitutions_wrappers_globs_and_spoofing(self):
        t = self.make_thread("t_hardened")
        outside = self.env_dir / "ext_target"
        outside.mkdir()

        # Symlink sitting INSIDE .loom/ pointing outside must still be blocked as .loom/.
        dotloom_sym = t / ".loom" / "escape_link"
        dotloom_sym.symlink_to(outside / "file.txt")
        try:
            blocked = [
                # Surviving mutants / 0-hit branches from QA audit (#135)
                "cp -t CHARTER.md scratch/a.txt",
                "cp --target-directory=.loom scratch/a.txt",
                "cp -t.loom scratch/a.txt",
                "cp scratch/a.txt CHARTER.md -S .bak",
                "mv --target-directory=.loom scratch/a.txt",
                "mv -t.loom scratch/a.txt",
                "dd if=/dev/zero of=CHARTER.md bs=1 count=1",
                "dd if=/dev/zero of=.loom/seal.json bs=1 count=1",
                "echo hack &>> CHARTER.md",
                "echo hack >| CHARTER.md",
                "echo hack <> loom.toml",
                "echo hack &> .loom/seal.json",
                # Spoofed `_is_loom_cli_segment` via fake scratch/loom.py or ./loom
                "python3 scratch/loom.py <<EOF\nopen('CHARTER.md', 'w').write('x')\nEOF",
                "loom done principle \"$(rm -f CHARTER.md)\"",
                "loom status > CHARTER.md",
                # Lexical symlink inside .loom/
                "rm -f .loom/escape_link",
                "echo hack > .loom/escape_link",
                # Subshells, brace groups, background &, control flow
                "(rm -f CHARTER.md)",
                "(rm -f CHARTER.md) > /dev/null",
                "{ rm -f CHARTER.md; }",
                "{ rm -rf ../outside; } 2>&1",
                "echo hi & rm -f CHARTER.md",
                "! rm -f CHARTER.md",
                "if true; then rm -f loom.toml; fi",
                "for f in CHARTER.md other.txt; do rm -f \"$f\"; done",
                "for d in .. scratch; do rm -rf \"$d/victim\"; done",
                # Command & process substitutions
                "echo $(rm -f CHARTER.md)",
                "echo `rm -rf .loom`",
                "echo \"$(rm -f loom.toml)\"",
                "cat <(rm -f CHARTER.md)",
                "echo x > >(tee CHARTER.md)",
                "rm $(echo CHARTER.md)",
                "echo x > $(printf '../outside.txt')",
                # Nested shells & eval (including `--`, `-ce`, `+o`, and positional $1 propagation!)
                "bash -c 'rm -f CHARTER.md'",
                "sh -c -- 'rm -f CHARTER.md'",
                "sh -c -e 'rm -f CHARTER.md'",
                "sh -ce 'rm -f loom.toml'",
                "sh +o noglob -c 'rm -f CHARTER.md'",
                "sh -ec 'echo hack > loom.toml'",
                "zsh -lc 'cd .. && rm -rf victim'",
                "sh -c -- 'rm -f \"$1\"' _ CHARTER.md",
                "sh -c 'rm -f \"$1\"' _ CHARTER.md",
                "sh -c 'rm -rf \"$1\"' _ ../outside",
                "eval 'rm -f CHARTER.md'",
                # Piped echo/printf, here-string <<<, and heredoc << into shell or inline interpreters (#151)
                "echo 'rm -f CHARTER.md' | sh",
                "printf 'rm -rf ../out\\n' | bash",
                "printf 'rm -f %s\\n' CHARTER.md | sh",
                "echo 'import os; os.unlink(\"CHARTER.md\")' | python3",
                "echo 'import os; os.unlink(\"../out/v\")' | python3 -",
                "echo 'unlink \"../out/v\"' | perl",
                "echo 'File.delete(\"../out/v\")' | ruby",
                "echo 'require(\"fs\").unlinkSync(\"../out/v\")' | node",
                "bash <<< 'rm -f CHARTER.md'",
                "sh <<< 'rm -rf ../out'",
                "bash -s CHARTER.md <<< 'rm -f \"$1\"'",
                "python3 <<< 'import os; os.unlink(\"CHARTER.md\")'",
                "python3 <<< 'import os; os.unlink(\"../out/v\")'",
                "perl <<< 'unlink \"CHARTER.md\"'",
                "ruby <<< 'File.delete(\"../out/v\")'",
                "node <<< 'require(\"fs\").unlinkSync(\"../out/v\")'",
                "sh <<EOF\nrm -f CHARTER.md\nEOF",
                "cat <<EOF | bash\nrm -rf ../out\nEOF",
                # Variables & ANSI-C quoting ($'...')
                "F=CHARTER.md; rm -f \"$F\"",
                "export F=loom.toml && echo hack > $F",
                "rm -rf $HOME/victim",
                "rm -rf $PWD/../victim",
                "rm -f $'\\x43HARTER.md'",
                "rm -rf $'\\x2e\\x2e/outside'",
                # Extended wrapper unwrapping
                "stdbuf -oL rm -f CHARTER.md",
                "ionice -c 3 rm -f loom.toml",
                "chrt -f 1 rm -rf .loom",
                "setsid rm -f CHARTER.md",
                "time rm -f CHARTER.md",
                "caffeinate -i rm -f loom.toml",
                "unbuffer rm -f CHARTER.md",
                "doas rm -f CHARTER.md",
                "taskset -c 0 rm -f CHARTER.md",
                "flock .lock rm -f CHARTER.md",
                "flock .lock -c 'rm -f loom.toml'",
                # Globs & braces on non-git commands
                "rm -f CHARTER.*",
                "rm -rf .loom*",
                "rm -f *.md",
                "rm -f *.toml",
                "rm -f [C]HARTER.md",
                "rm -f {CHARTER,other}.md",
                "rm -f .loo{m,n}/seal.json",
                "rm -rf ../*",
                "rm -rf /etc/*",
                "rm -rf */../../*",
                "sed -i 's/a/b/' loom.*",
                # find & xargs
                "find . -delete",
                "find . -name 'CHARTER*' -delete",
                "find . ! -name '*.py' -delete",
                "find . -exec rm -f {} +",
                "find . -fprint CHARTER.md",
                "echo CHARTER.md | xargs rm -f",
                "find . -type f | xargs rm -f",
                "echo CHARTER.md | xargs -I{} mv {} scratch/",
                "xargs -a paths.txt rm -f",
                "xargs rm -f < paths.txt",
                # git --pathspec-from-file & GIT_WORK_TREE env
                "git restore --pathspec-from-file=-",
                "git rm --pathspec-from-file=paths.txt",
                "git checkout --pathspec-from-file=-",
                f"GIT_WORK_TREE={t} git -C {outside} reset --hard",
            ]
            for cmd in blocked:
                self.assert_shell_denied(cmd, t)

            # Benign counterparts MUST stay allowed!
            allowed = [
                "echo '$(rm -f CHARTER.md)'",
                "echo \"$(date)\" > scratch/log.txt",
                "rm -rf scratch/*",
                "rm -f *.tmp",
                "find scratch -name '*.tmp' -delete",
                "find . -name '*.pyc' -delete",
                "find scratch -name '*.tmp' -exec rm -f {} +",
                "find scratch -name '*.tmp' | xargs rm -f",
                "echo train.py | xargs cat",
                "echo 'hello world' | sh -c 'cat >/dev/null'",
                "echo '{\"a\": 1}' | python3 -m json.tool",
                "echo 'rm -f CHARTER.md' | cat",
                "python3 <<< 'print(1 + 1)'",
                f"python3 {LOOM_SCRIPT} status",
                "loom check",
            ]
            for cmd in allowed:
                self.assert_shell_allowed(cmd, t)
        finally:
            dotloom_sym.unlink(missing_ok=True)


class TestStepbackCleanupAndDiskViaShellAndMultiEdit(HooksTestBase):
    def test_stepback_blocks_shell_code_edits_and_multiedit_shebang_and_extless(self):
        t = self.make_thread(
            "t_sb_v11",
            config_text="[cycle]\nstep_back_every = 2\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t / "train.py").write_text("x = 1\n", encoding="utf-8")
        (t / "notes.md").write_text("# Notes\n", encoding="utf-8")
        self.set_state(t)
        self.ok("done", "--home", str(t), "principle", "Completed cycle 1 before stepback.")

        # Shell code mutations MUST be denied during stepback across all 3 clients!
        for bad_cmd in (
            "echo 'x = 2' > train.py",
            "sed -i 's/1/2/' train.py",
            "rm -f train.py",
            "mv train.py train2.py",
            "python3 -c \"open('train.py', 'w').write('x = 2')\"",
            "echo hi > new_extless_script",
            "python3 -c \"open('notes.md', 'w').write('#!/bin/sh\\necho hi')\"",
            "git rm train.py",
            "git checkout -- train.py",
        ):
            self.assert_shell_denied(bad_cmd, t, substr="step back")

        # Non-code / scratch / STATE.md / read-only shell commands MUST stay allowed during stepback!
        for ok_cmd in (
            "echo 'progress' >> STATE.md",
            "echo 'plain note' > notes.md",
            "echo 'x = 2' > scratch/tmp.py",
            "cat train.py",
            "python3 train.py",
            "loom done stepback 'Stepped back to verify plan.'",
        ):
            self.assert_shell_allowed(ok_cmd, t)

        # File tools during stepback: new extensionless script & MultiEdit/multi_replace shebang MUST DENY!
        code_ext, out_ext = self.run_file_tool("write_to_file", {"TargetFile": "run_exp", "CodeContent": "echo hi"}, t, client="antigravity")
        self.assert_denied_out(code_ext, out_ext, "antigravity", label="new extless write_to_file", substr="step back")

        code_me, out_me = self.run_file_tool(
            "MultiEdit",
            {"file_path": "notes.md", "edits": [{"old_string": "# Notes", "new_string": "\ufeff#!/bin/sh\necho hi"}]},
            t, client="claude",
        )
        self.assert_denied_out(code_me, out_me, "claude", label="MultiEdit BOM shebang", substr="step back")

        code_ag_me, out_ag_me = self.run_file_tool(
            "multi_replace_file_content",
            {"TargetFile": "notes.md", "ReplacementChunks": [{"ReplacementContent": "#!/usr/bin/env python3\nprint(1)"}]},
            t, client="antigravity",
        )
        self.assert_denied_out(code_ag_me, out_ag_me, "antigravity", label="multi_replace shebang", substr="step back")

    def test_cleanup_and_disk_stop_via_shell(self):
        # 1. Over-budget cleanup mode blocks creating new files via shell, allows deleting/editing existing!
        t_cl = self.make_thread(
            "t_cl_v11",
            config_text="[budget]\nfiles = 1\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t_cl / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t_cl / "b.py").write_text("b = 2\n", encoding="utf-8")

        for bad_cmd in ("echo 'c = 3' > c_new.py", "touch c_new.py", "cp a.py c_new.py"):
            self.assert_shell_denied(bad_cmd, t_cl, substr="over budget")
        for ok_cmd in ("rm -f b.py", "git rm b.py", "echo 'a = 2' > a.py", "echo tmp > scratch/ok.py"):
            self.assert_shell_allowed(ok_cmd, t_cl)

        # 2. Disk stop blocks writing files via shell, while allowing `rm` to free disk space!
        t_disk = self.make_thread(
            "t_disk_v11",
            config_text="[resources]\ndisk_clean_at = 80\ndisk_stop_at = 95\n",
        )
        core_for_hooks = hooks_mod._load_loom_module()
        orig_disk = core_for_hooks.disk
        try:
            core_for_hooks.disk = lambda path: (97, 1 * 2 ** 30)
            self.assert_shell_denied("echo data > big.py", t_disk, substr="disk is 97% full")
            self.assert_shell_allowed("rm -f scratch/huge.bin", t_disk)
        finally:
            core_for_hooks.disk = orig_disk


class TestPayloadRobustnessAndMetadataSafety(HooksTestBase):
    def test_nul_bytes_and_symlink_loops_fail_closed(self):
        t = self.make_thread("t_robust")
        # NUL bytes in file_path, command, apply_patch, and Cwd MUST deny fail-closed (no traceback!).
        for client in ("claude", "codex", "antigravity"):
            code_f, out_f = self.run_file_tool("write_file", {"Path": "train.py\x00.txt"}, t, client=client)
            self.assert_denied_out(code_f, out_f, client, label="NUL file_path", substr="NUL")

            code_s, out_s = self.run_shell("echo hi\x00rm CHARTER.md", t, client=client)
            self.assert_denied_out(code_s, out_s, client, label="NUL command", substr="NUL")

            code_c, out_c = self.run_shell("echo hi", t, client=client, shell_cwd=f"{t}\x00bad")
            self.assert_denied_out(code_c, out_c, client, label="NUL Cwd", substr="NUL")

        code_p, out_p = hooks_mod.handle_pre_tool_use(
            {"cwd": str(t), "session_id": "cx-nul", "tool_name": "apply_patch",
             "tool_input": "*** Begin Patch\n*** Update File: train.py\x00\n*** End Patch"},
            client="codex",
        )
        self.assert_denied_out(code_p, out_p, "codex", label="NUL apply_patch", substr="NUL")

        # Symlink loop fails closed without uncaught RuntimeError!
        loop_a = t / "loop_a.py"
        loop_b = t / "loop_b.py"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        try:
            code_l, out_l = self.run_file_tool("Write", {"file_path": "loop_a.py"}, t, client="claude")
            self.assert_denied_out(code_l, out_l, "claude", label="symlink loop Write", substr="symlink loop")
            code_ls, out_ls = self.run_shell("rm -f loop_a.py", t, client="antigravity")
            self.assert_denied_out(code_ls, out_ls, "antigravity", label="symlink loop rm", substr="symlink loop")
        finally:
            loop_a.unlink(missing_ok=True)
            loop_b.unlink(missing_ok=True)

    def test_oversized_invalid_utf8_bom_deep_json_and_weird_types(self):
        t = self.make_thread("t_stdin")

        # 1. Invalid UTF-8 bytes on stdin -> clean exit 0, zero traceback!
        res_utf8 = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "--client", "antigravity", "pre-tool-use"],
            input=b"\xff\xfe{not utf8",
            capture_output=True,
        )
        self.assertEqual(res_utf8.returncode, 0)
        self.assertNotIn(b"Traceback", res_utf8.stderr)
        self.assertEqual(json.loads(res_utf8.stdout.decode("utf-8")), {"decision": "allow"})

        # 2. UTF-8 BOM prefixed JSON payload works cleanly and enforces deny!
        bom_payload = ("\ufeff" + json.dumps({
            "cwd": str(t),
            "tool_name": "Write",
            "tool_input": {"file_path": "CHARTER.md"},
        })).encode("utf-8")
        res_bom = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "pre-tool-use"],
            input=bom_payload,
            capture_output=True,
        )
        self.assertEqual(res_bom.returncode, 0, res_bom.stderr)
        self.assert_denied_out(0, res_bom.stdout.decode("utf-8"), "claude", label="BOM JSON", substr="CHARTER.md")

        # 3. Deeply nested JSON (RecursionError) -> clean exit 0, zero traceback!
        deep = ("[" * 1500) + ("]" * 1500)
        res_deep = subprocess.run(
            [sys.executable, str(HOOKS_SCRIPT), "--client", "antigravity", "pre-tool-use"],
            input=deep, text=True, capture_output=True,
        )
        self.assertEqual(res_deep.returncode, 0)
        self.assertNotIn("Traceback", res_deep.stderr)
        self.assertEqual(json.loads(res_deep.stdout), {"decision": "allow"})

        # 4. Oversized stdin -> PreToolUse FAILS CLOSED (deny), Stop/SessionStart fail safe!
        with mock.patch.object(hooks_mod, "MAX_HOOK_STDIN_BYTES", 64):
            big = " " * 128
            for client in ("claude", "antigravity"):
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with mock.patch.object(sys, "stdin", io.StringIO(big)), \
                        contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    rc = hooks_mod._run_hook_from_stdin("pre-tool-use", client=client)
                self.assertEqual(rc, 0)
                self.assert_denied_out(0, out_buf.getvalue(), client, label="oversized pre-tool-use", substr="maximum size")

            out_stop, err_stop = io.StringIO(), io.StringIO()
            with mock.patch.object(sys, "stdin", io.StringIO(big)), \
                    contextlib.redirect_stdout(out_stop), contextlib.redirect_stderr(err_stop):
                rc_s = hooks_mod._run_hook_from_stdin("stop", client="antigravity")
            self.assertEqual(rc_s, 0)
            self.assertEqual(json.loads(out_stop.getvalue()), {})

        # 5. Weird JSON field types (non-str tool_name, NUL cwd, invalid workspacePaths) never crash!
        code_w, out_w = hooks_mod.handle_pre_tool_use({
            "cwd": "/tmp/bad\x00cwd",
            "workspacePaths": [123, None, "/tmp/bad\x00ws"],
            "tool_name": ["Write"],
            "tool_input": {"file_path": 999},
        })
        self.assertEqual(code_w, 0)
        self.assertEqual(json.loads(out_w), {"decision": "allow"})

        code_wc, out_wc = hooks_mod.handle_pre_tool_use({
            "cwd": "/tmp/bad\x00cwd",
            "tool_name": ["Write"],
            "tool_input": {"file_path": 999},
        })
        self.assertEqual((code_wc, out_wc), (0, ""))

        # 6. String `"false"` for stop_hook_active must NOT bypass Stop guard!
        hooks_mod.handle_session_start({"cwd": str(t), "session_id": "s-bool"})
        (t / "dirty.py").write_text("x = 1\n", encoding="utf-8")
        _, out_str_false = hooks_mod.handle_stop({
            "cwd": str(t), "session_id": "s-bool", "stop_hook_active": "false",
        })
        self.assertTrue(out_str_false.strip())
        self.assertEqual(json.loads(out_str_false)["decision"], "block")

    def test_fifo_code_hashes_and_corrupt_hook_session_metadata(self):
        t = self.make_thread("t_fifo")
        fifo_path = t / "pipe.py"
        os.mkfifo(fifo_path)
        try:
            # SessionStart + Stop must NOT hang on FIFO named `pipe.py`!
            code_s, brief = hooks_mod.handle_session_start({"cwd": str(t), "session_id": "s-fifo"})
            self.assertEqual(code_s, 0)
            self.assertIn("# Loom brief", brief)
            sessions = hooks_mod._load_hook_sessions(t / ".loom")
            self.assertTrue(sessions["s-fifo"]["code_hashes"]["pipe.py"].startswith("special:"))

            code_st, stop_out = hooks_mod.handle_stop({"cwd": str(t), "session_id": "s-fifo", "stop_hook_active": False})
            self.assertEqual((code_st, stop_out), (0, ""))
        finally:
            fifo_path.unlink(missing_ok=True)

        # Corrupt UTF-8 bytes & non-dict values in hook_session.json recover cleanly.
        sess_file = t / ".loom" / "hook_session.json"
        sess_file.write_bytes(b"\xff\xfeinvalid")
        self.assertEqual(hooks_mod._load_hook_sessions(t / ".loom"), {})

        sess_file.write_text(json.dumps({"bad": "not-a-dict", "ok": {"cycles": 0, "code_hashes": {}}}), encoding="utf-8")
        loaded = hooks_mod._load_hook_sessions(t / ".loom")
        self.assertEqual(list(loaded.keys()), ["ok"])
        code_ok, _ = hooks_mod.handle_stop({"cwd": str(t), "session_id": "bad", "stop_hook_active": False})
        self.assertEqual(code_ok, 0)


class TestTripleClientInstallUninstallHealthIdempotency(HooksTestBase):
    def test_mixed_matcher_group_preservation_and_antigravity_agents_relative_health(self):
        # 1. Mixed matcher group (user handler + Loom handler in same entry) preserves user handler!
        for client, install_fn, uninstall_fn in (
            ("claude", hooks_mod.install_claude_hooks, hooks_mod.uninstall_claude_hooks),
            ("codex", hooks_mod.install_codex_hooks, hooks_mod.uninstall_codex_hooks),
        ):
            cfg = self.env_dir / f"{client}_mixed.json"
            cfg.write_text(json.dumps({
                "hooks": {
                    "PreToolUse": [{
                        "matcher": "Bash",
                        "hooks": [
                            {"type": "command", "command": "echo keep-user-handler"},
                            {"type": "command", "command": "python3 scripts/hooks.py pre-tool-use"},
                        ],
                    }]
                }
            }), encoding="utf-8")
            install_fn(cfg)
            install_fn(cfg)  # idempotent
            data = json.loads(cfg.read_text(encoding="utf-8"))
            pre_cmds = [h["command"] for g in data["hooks"]["PreToolUse"] for h in g["hooks"]]
            self.assertIn("echo keep-user-handler", pre_cmds)
            self.assertEqual(sum(1 for c in pre_cmds if "hooks.py" in c), 1)

            self.assertTrue(uninstall_fn(cfg))
            self.assertFalse(uninstall_fn(cfg))  # idempotent uninstall
            after = json.loads(cfg.read_text(encoding="utf-8"))
            after_cmds = [h["command"] for g in after["hooks"]["PreToolUse"] for h in g["hooks"]]
            self.assertEqual(after_cmds, ["echo keep-user-handler"])

        # 2. Antigravity `.agents/hooks.json` resolves relative `scripts/hooks.py` from repo root (`.agents/..`)!
        repo = self.env_dir / "ag_repo"
        (repo / ".agents").mkdir(parents=True)
        (repo / "scripts").mkdir(parents=True)
        (repo / "scripts" / "hooks.py").write_text("# stub\n", encoding="utf-8")
        ag_cfg = repo / ".agents" / "hooks.json"
        ag_cfg.write_text(json.dumps({
            "loom": {
                "PreToolUse": [{"matcher": "run_command", "hooks": [{"type": "command", "command": "python3 scripts/hooks.py --client antigravity pre-tool-use"}]}],
                "Stop": [{"type": "command", "command": "python3 scripts/hooks.py --client antigravity stop"}],
            }
        }), encoding="utf-8")
        health = hooks_mod.hooks_health(ag_cfg, client="antigravity")
        self.assertEqual(health, {"events": ["PreToolUse", "Stop"], "missing_scripts": []})

        # 3. UTF-8 BOM settings file loads cleanly; invalid UTF-8 & directory raise HookError cleanly!
        bom_cfg = self.env_dir / "bom_settings.json"
        bom_cfg.write_bytes(b"\xef\xbb\xbf" + json.dumps({"theme": "light"}).encode("utf-8"))
        hooks_mod.install_claude_hooks(bom_cfg)
        self.assertEqual(json.loads(bom_cfg.read_text(encoding="utf-8"))["theme"], "light")

        bad_utf8 = self.env_dir / "bad_utf8.json"
        bad_utf8.write_bytes(b"\xff\xfe{}")
        with self.assertRaises(hooks_mod.HookError):
            hooks_mod.install_claude_hooks(bad_utf8)
        self.assertEqual(hooks_mod.hooks_health(bad_utf8, client="claude"), {"events": [], "missing_scripts": []})

        dir_cfg = self.env_dir / "dir_as_settings"
        dir_cfg.mkdir()
        with self.assertRaises(hooks_mod.HookError):
            hooks_mod.install_antigravity_hooks(dir_cfg)
        self.assertEqual(hooks_mod.hooks_health(dir_cfg, client="antigravity"), {"events": [], "missing_scripts": []})

    def test_public_check_shell_command_api_for_agents_and_stepback(self):
        t = self.make_thread("t_public_api")
        outside = self.env_dir / "ext_api"
        outside.mkdir()
        outside_file = outside / "precious.txt"
        outside_file.write_text("keep\n", encoding="utf-8")
        (t / "ext_link").symlink_to(outside_file)
        (t / "ext_dir_link").symlink_to(outside)
        (t / "train.py").write_text("x = 1\n", encoding="utf-8")

        try:
            # All 6 vectors from #143 plus malicious env var must be blocked via check_shell_command.
            for bad_cmd in (
                'env -S "rm -f CHARTER.md"',
                f'env --split-string="rm -rf {outside_file}"',
                f"env --chdir={outside} rm -f precious.txt",
                f"sudo -D {outside} rm -f precious.txt",
                "(rm -f CHARTER.md) >/dev/null",
                "{ rm -f CHARTER.md; } >/dev/null",
                f"(cd {outside} && rm -f precious.txt) 2>/dev/null",
                "echo CHARTER.md | xargs rm -f",
                f"echo {outside_file} | xargs rm -f",
                'eval "rm -f CHARTER.md"',
                'sh -c -- "rm -f CHARTER.md"',
                "python3 -c\"import os; os.unlink('CHARTER.md')\"",
                "gawk --include=inplace '{print}' CHARTER.md",
                "rm -rf ext_dir_link/../victim*",
                "rm -rf ext_dir*/../victim*",
                "rm -rf ext_dir_link/",
                "echo pwn >> ext_link",
            ):
                with self.subTest(bad_cmd=bad_cmd):
                    reason = hooks_mod.check_shell_command(bad_cmd, t)
                    self.assertIsNotNone(reason, f"expected deny for {bad_cmd!r}")

            # Explicit `env` dict with malicious LOOM_SCRATCH is blocked.
            bad_env_reason = hooks_mod.check_shell_command(
                'rm -rf "$LOOM_SCRATCH"/tmp', t, env={"LOOM_SCRATCH": "/"},
            )
            self.assertIsNotNone(bad_env_reason)

            # Quoted redirects & unlinking bare file symlink inside thread are allowed.
            for ok_cmd in (
                'echo "path > /etc/hosts"',
                "python3 -c \"print('a > /tmp/x')\"",
                "rm ext_link",
                "echo ok > scratch/out.txt",
            ):
                with self.subTest(ok_cmd=ok_cmd):
                    self.assertIsNone(hooks_mod.check_shell_command(ok_cmd, t))

            # Explicit `stepback=True` blocks code mutations while honoring custom `scratch_dir` & STATE.md.
            self.assertIsNotNone(hooks_mod.check_shell_command("echo x > train.py", t, stepback=True))
            self.assertIsNotNone(hooks_mod.check_shell_command("rm train.py", t, stepback=True))
            self.assertIsNone(hooks_mod.check_shell_command("echo ok >> STATE.md", t, stepback=True))
            self.assertIsNone(hooks_mod.check_shell_command(
                "echo x > custom_tmp/a.py", t, stepback=True, scratch_dir=t / "custom_tmp",
            ))

            # Verify zero circular imports when importing hooks.py standalone in a fresh interpreter.
            res = subprocess.run(
                [
                    sys.executable, "-c",
                    f"import importlib.util, pathlib; "
                    f"s = importlib.util.spec_from_file_location('h', {str(HOOKS_SCRIPT)!r}); "
                    f"m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                    f"r1 = m.check_shell_command('rm -f ../outside', pathlib.Path({str(t)!r})); "
                    f"r2 = m.check_shell_command('echo \"a > /etc/hosts\"', pathlib.Path({str(t)!r})); "
                    f"assert r1 is not None and r2 is None, (r1, r2)",
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
        finally:
            (t / "ext_link").unlink(missing_ok=True)
            (t / "ext_dir_link").unlink(missing_ok=True)


class TestSubdirAndMonorepoGitTopHooks(HooksTestBase):
    def test_subdir_pre_tool_use_and_monorepo_git_top_pathspec_containment(self):
        repo = self.env_dir / "mono_hooks"
        repo.mkdir()
        subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, capture_output=True)
        ta = self.make_thread(
            "thread_a",
            parent=repo,
            config_text="[budget]\nfiles = 12\ndepth = 3\nstate_lines = 120\n"
                        "[cycle]\nstep_back_every = 2\n"
                        "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        tb = self.make_thread("thread_b", parent=repo)
        (ta / "ok.py").write_text("x = 1\n", encoding="utf-8")
        (tb / "code.py").write_text("y = 2\n", encoding="utf-8")
        sub = ta / "sub" / "deep"
        sub.mkdir(parents=True)

        # 1. Subdirectory Write/Bash/apply_patch/Antigravity targeting sealed files or parent escape -> denied.
        for payload in (
            {"cwd": str(sub), "tool_name": "Write", "tool_input": {"file_path": "../../CHARTER.md", "content": "x"}},
            {"cwd": str(sub), "tool_name": "Write", "tool_input": {"file_path": "../../../escape.py", "content": "x"}},
            {"cwd": str(sub), "tool_name": "Bash", "tool_input": {"command": "echo x > ../../loom.toml"}},
            {"cwd": str(sub), "tool_name": "Bash", "tool_input": {"command": "rm -rf ../.."}},
            {"cwd": str(sub), "tool_name": "apply_patch", "tool_input": "*** Begin Patch\n*** Update File: ../../CHARTER.md\n@@\n-a\n+b\n*** End Patch\n"},
            {"conversationId": "ag1", "workspacePaths": [str(ta)], "cwd": str(sub), "toolCall": {"name": "write_to_file", "args": {"TargetFile": "../../loom.toml", "CodeContent": ""}}},
        ):
            _, out = hooks_mod.handle_pre_tool_use(payload)
            self.assertIn("deny", out, f"expected deny for {payload!r}, got {out!r}")

        # 2. Monorepo `:(top)` / `:/` git commands from BOTH thread root and sub/deep MUST be blocked
        #    for sealed files, sibling threads, repo root, and explicit --work-tree / GIT_WORK_TREE escapes.
        outside_wt = self.env_dir / "outside_wt"
        outside_wt.mkdir()
        for cwd in (ta, sub):
            for bad_git in (
                "git restore :(top)thread_a/loom.toml",
                "git restore :/thread_a/loom.toml",
                "git checkout HEAD -- :/thread_a/loom.toml",
                "git rm :/thread_a/loom.toml",
                "git restore :/thread_b/code.py",
                "git restore :/",
                f"GIT_WORK_TREE={outside_wt} git restore :/thread_a/ok.py",
                f"git --work-tree={tb} --git-dir={repo / '.git'} restore :/thread_a/ok.py",
            ):
                with self.subTest(cwd=cwd.name, bad_git=bad_git):
                    _, out = hooks_mod.handle_pre_tool_use({
                        "cwd": str(cwd),
                        "tool_name": "Bash",
                        "tool_input": {"command": bad_git},
                    })
                    self.assertIn("deny", out, f"expected deny for {bad_git!r} from {cwd}, got {out!r}")

        # 3. Legitimate in-thread `:/thread_a/ok.py` and `local.py` are allowed in work mode...
        _, out_ok = hooks_mod.handle_pre_tool_use({
            "cwd": str(sub), "tool_name": "Bash", "tool_input": {"command": "git restore :/thread_a/ok.py"},
        })
        self.assertEqual(out_ok, "")
        _, out_local = hooks_mod.handle_pre_tool_use({
            "cwd": str(sub), "tool_name": "Write", "tool_input": {"file_path": "local.py", "content": "z = 3\n"},
        })
        self.assertEqual(out_local, "")

        # 4. ...and blocked in stepback mode (while `../../STATE.md` stays allowed)!
        self.set_state(ta, next_step="Trigger stepback.")
        self.ok("done", "--home", str(ta), "principle", "Completed cycle 1 to enter stepback.")
        for sb_payload in (
            {"cwd": str(sub), "tool_name": "Write", "tool_input": {"file_path": "local.py", "content": "z = 4\n"}},
            {"cwd": str(sub), "tool_name": "Bash", "tool_input": {"command": "git restore :/thread_a/ok.py"}},
        ):
            _, out_sb = hooks_mod.handle_pre_tool_use(sb_payload)
            self.assertIn("deny", out_sb, f"expected stepback deny for {sb_payload!r}")
        _, out_state = hooks_mod.handle_pre_tool_use({
            "cwd": str(sub), "tool_name": "Write", "tool_input": {"file_path": "../../STATE.md", "content": "# State\n"},
        })
        self.assertEqual(out_state, "")

    def test_handle_stop_blocks_untidy_only_and_blank_next_only_individually(self):
        # 1. Untidy-only (over file budget, valid ## Next, zero unclosed code edits vs session).
        t_u = self.make_thread(
            "t_stop_untidy",
            config_text="[budget]\nfiles = 1\ndepth = 2\nstate_lines = 120\n"
                        "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t_u / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t_u / "b.py").write_text("b = 2\n", encoding="utf-8")
        self.set_state(t_u, next_step="Valid next step.")
        hooks_mod.handle_session_start({"cwd": str(t_u), "session_id": "s_untidy"})
        _, out_u = hooks_mod.handle_stop({"cwd": str(t_u), "session_id": "s_untidy"})
        self.assertTrue(out_u, "expected handle_stop to block on untidy-only thread")
        data_u = json.loads(out_u)
        self.assertEqual(data_u["decision"], "block")
        self.assertIn("2 files; the budget is 1", data_u["reason"])

        # 2. Blank-`## Next`-only (within budget, zero unclosed code edits, not finished).
        t_n = self.make_thread("t_stop_blank_next")
        (t_n / "STATE.md").write_text(
            "# State\n\n## Big picture\nSummary present.\n\n## Next\n\n## Waiting on the researcher\nNothing.\n",
            encoding="utf-8",
        )
        hooks_mod.handle_session_start({"cwd": str(t_n), "session_id": "s_blank"})
        _, out_n = hooks_mod.handle_stop({"cwd": str(t_n), "session_id": "s_blank"})
        self.assertTrue(out_n, "expected handle_stop to block on blank-Next-only thread")
        data_n = json.loads(out_n)
        self.assertEqual(data_n["decision"], "block")
        self.assertIn('## Next', data_n["reason"])

        # 2b. Once closed as `finished`, blank `## Next` MUST allow stop cleanly.
        self.ok("done", "--home", str(t_n), "finished", "Met all charter done-when criteria.")
        hooks_mod.handle_session_start({"cwd": str(t_n), "session_id": "s_fin_blank"})
        self.assertEqual(
            hooks_mod.handle_stop({"cwd": str(t_n), "session_id": "s_fin_blank"}),
            (0, ""),
        )

        # 3. Unsealed thread with blank ## Next and over-budget files still allows stop cleanly.
        t_unsealed = self.make_thread(
            "t_stop_unsealed", seal=False,
            config_text="[budget]\nfiles = 1\ndepth = 2\nstate_lines = 120\n"
                        "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t_unsealed / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t_unsealed / "b.py").write_text("b = 2\n", encoding="utf-8")
        (t_unsealed / "STATE.md").write_text(
            "# State\n\n## Big picture\nSummary.\n\n## Next\n\n## Waiting on the researcher\nNothing.\n",
            encoding="utf-8",
        )
        rc_us, out_us = hooks_mod.handle_stop({"cwd": str(t_unsealed), "session_id": "s_unsealed"})
        self.assertEqual((rc_us, out_us), (0, ""))

        # 4. NUL guard on dash-prefixed arg, stepback new extensionless file, and NUL in apply_patch body.
        nul_reason = hooks_mod._protected_reason("-bad\x00arg", t_n, t_n, True)
        self.assertIsNotNone(nul_reason)
        self.assertIn("NUL", nul_reason)

        sb_extless = hooks_mod.check_shell_command("echo x > newtool", t_n, cwd=t_n, stepback=True)
        self.assertIsNotNone(sb_extless)
        self.assertIn("step back", sb_extless)

        _, out_patch_nul = hooks_mod.handle_pre_tool_use({
            "cwd": str(t_n),
            "tool_name": "apply_patch",
            "tool_input": {
                "patch": "*** Begin Patch\n*** Update File: notes.md\n@@\n+hello\x00world\n*** End Patch\n",
            },
        })
        self.assertIn("deny", out_patch_nul)
        self.assertIn("NUL", out_patch_nul)


class TestHooksStepbackShebangAndWeirdTypesParity(HooksTestBase):
    def test_stepback_blocks_split_shebang_edits_patch_shell_and_handles_weird_json_types(self):
        t = self.make_thread(
            "t_parity_v125",
            config_text="[cycle]\nstep_back_every = 2\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t / "notes.md").write_text("# Notes\nhello\n", encoding="utf-8")
        (t / "plain_extless").write_text("hello\n", encoding="utf-8")
        (t / "hidden_sb.md").write_text("intro\n#!/usr/bin/env python3\nprint(1)\n", encoding="utf-8")
        (t / "dup_sb.md").write_text("foo\nfoo\n#!/bin/sh\necho pwn\n", encoding="utf-8")
        (t / "bom_script.txt").write_bytes(b"\xef\xbb\xbf#!/usr/bin/env python3\nprint(1)\n")
        (t / "bom_extless").write_bytes(b"\xef\xbb\xbf#!/bin/sh\necho hi\n")
        (t / "plain_bom.txt").write_bytes(b"\xef\xbb\xbf# Just a heading\n")
        (t / "hash_only.txt").write_text("#", encoding="utf-8")
        self.set_state(t)
        self.ok("done", "--home", str(t), "principle", "Completed cycle 1 to enter stepback.")

        # 1. Split-char / multi-step / delete-line-1 / append shebang injections blocked across all tools!
        denied_cases = [
            ("claude", "Edit", {"file_path": "notes.md", "old_string": " Notes", "new_string": "!/usr/bin/env python3\nprint(1)"}),
            ("claude", "Edit", {"file_path": "plain_extless", "old_string": "hello", "new_string": "#!/usr/bin/env python3\nhello"}),
            ("claude", "MultiEdit", {"file_path": "plain_extless", "edits": [
                {"old_string": "hello", "new_string": "#hello"},
                {"old_string": "hello", "new_string": "!/bin/sh\necho pwn"},
            ]}),
            ("claude", "Edit", {"file_path": "hidden_sb.md", "old_string": "intro\n", "new_string": ""}),
            ("claude", "NotebookEdit", {"notebook_path": "exp.ipynb", "new_source": "x = 1"}),
            ("claude", "NotebookEdit", {"notebook_path": "plain_extless", "new_source": "#!/bin/sh\necho hi"}),
            ("antigravity", "edit_file", {"Path": "notes.md", "Target": " Notes", "Replacement": "!/bin/sh\necho hi"}),
            ("antigravity", "edit_file", {"Path": "dup_sb.md", "Target": "foo\n", "Replacement": ""}),
            ("antigravity", "replace_file_content", {"TargetFile": "notes.md", "TargetContent": " Notes", "ReplacementContent": "!/bin/sh"}),
            ("antigravity", "multi_replace_file_content", {"TargetFile": "plain_extless", "ReplacementChunks": [
                {"TargetContent": "hello", "ReplacementContent": "#hello"},
                {"TargetContent": "hello", "ReplacementContent": "!/usr/bin/env python3"},
            ]}),
            ("antigravity", "write_file", {"Path": "hash_only.txt", "Content": "!/bin/sh\necho hi\n", "Append": True}),
        ]
        for client, tool, ti in denied_cases:
            with self.subTest(client=client, tool=tool, ti=ti):
                code, out = self.run_file_tool(tool, ti, t, client=client)
                self.assert_denied_out(code, out, client, label=f"{tool}:{ti}", substr="step back")

        # apply_patch deleting line 1 to expose #!/usr/bin/env python3 on line 2 is blocked!
        code_ap, out_ap = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "session_id": "cx-sb", "tool_name": "apply_patch",
            "tool_input": "*** Begin Patch\n*** Update File: hidden_sb.md\n@@\n-intro\n #!/usr/bin/env python3\n*** End Patch",
        }, client="codex")
        self.assert_denied_out(code_ap, out_ap, "codex", label="apply_patch expose #!", substr="step back")

        # Shell redirect / heredoc / tee / dd / sed -i writing #! to existing prose/extless blocked in stepback!
        for bad_shell in (
            "echo '#!/bin/sh' > notes.md",
            "printf '#!/usr/bin/env python3\\n' > plain_extless",
            "printf '#!/bin/sh\\n' | tee notes.md",
            "printf '#!/bin/sh\\n' | dd of=notes.md",
            "dd of=notes.md <<EOF\n#!/bin/sh\nEOF",
            "cat <<EOF > notes.md\n#!/bin/sh\necho hi\nEOF",
            "sed -i '1i #!/bin/sh' notes.md",
            "echo 'print(2)' >> bom_script.txt",
            "echo 'echo 2' >> bom_extless",
        ):
            self.assert_shell_denied(bad_shell, t, substr="step back")

        # UTF-8 BOM shebang parity in loom.is_code_file (prose BOM without #! stays non-code).
        self.assertTrue(loom.is_code_file(t, Path("bom_script.txt")))
        self.assertTrue(loom.is_code_file(t, Path("bom_extless")))
        self.assertFalse(loom.is_code_file(t, Path("plain_bom.txt")))
        self.assert_shell_allowed("echo 'plain line' >> plain_bom.txt", t)

        # Benign prose edit on notes.md & plain_extless (no shebang introduced) MUST stay allowed!
        code_ok, out_ok = self.run_file_tool(
            "Edit", {"file_path": "notes.md", "old_string": "hello", "new_string": "updated"}, t, client="claude",
        )
        self.assert_allowed_out(code_ok, out_ok, "claude", label="benign Edit notes.md")
        code_ok_ag, out_ok_ag = self.run_file_tool(
            "edit_file", {"Path": "notes.md", "Target": "hello", "Replacement": "updated"}, t, client="antigravity",
        )
        self.assert_allowed_out(code_ok_ag, out_ok_ag, "antigravity", label="benign edit_file notes.md")

        # 2. JSON-encoded string tool_input for Claude/Codex is parsed and enforced!
        code_str, out_str = hooks_mod.handle_pre_tool_use({
            "cwd": str(t), "session_id": "cl-str", "tool_name": "Write",
            "tool_input": json.dumps({"file_path": "CHARTER.md", "content": "hack"}),
        }, client="claude")
        self.assert_denied_out(code_str, out_str, "claude", label="JSON-string tool_input", substr="CHARTER.md")

        # 3. Non-string / weird JSON types across NotebookEdit, MultiEdit, apply_patch, Antigravity never crash!
        weird_payloads = [
            ("claude", {"cwd": str(t), "tool_name": "NotebookEdit", "tool_input": {"notebook_path": 123, "new_source": ["x"]}}),
            ("claude", {"cwd": str(t), "tool_name": "NotebookEdit", "tool_input": {"notebook_path": None, "new_source": 99}}),
            ("claude", {"cwd": str(t), "tool_name": "MultiEdit", "tool_input": {"file_path": ["notes.md"], "edits": "not-a-list"}}),
            ("claude", {"cwd": str(t), "tool_name": "MultiEdit", "tool_input": {"file_path": "notes.md", "edits": [None, 123, {"old_string": 1, "new_string": None}]}}),
            ("codex", {"cwd": str(t), "tool_name": "apply_patch", "tool_input": {"patch": [1, 2], "input": None}}),
            ("codex", {"cwd": str(t), "tool_name": "apply_patch", "tool_input": 12345}),
            ("antigravity", {"cwd": str(t), "conversationId": "ag-w", "toolCall": {"name": "edit_file", "args": {"Path": ["notes.md"], "Edits": [123, None]}}}),
            ("antigravity", {"cwd": str(t), "conversationId": "ag-w", "toolCall": {"name": "multi_replace_file_content", "args": {"TargetFile": None, "ReplacementChunks": "bad"}}}),
        ]
        for client, payload in weird_payloads:
            with self.subTest(weird_client=client, payload=payload):
                code, out = hooks_mod.handle_pre_tool_use(payload, client=client)
                self.assert_allowed_out(code, out, client, label=str(payload))

        # Valid protected target alongside malformed sibling items in MultiEdit STILL denies!
        code_mix, out_mix = self.run_file_tool(
            "MultiEdit",
            {"file_path": 123, "edits": [None, 456, {"file_path": "CHARTER.md", "old_string": "a", "new_string": "b"}]},
            t, client="claude",
        )
        self.assert_denied_out(code_mix, out_mix, "claude", label="MultiEdit mixed valid+bad", substr="CHARTER.md")

        # NotebookEdit on CHARTER.md & escaping path MUST deny!
        code_nb1, out_nb1 = self.run_file_tool("NotebookEdit", {"notebook_path": "CHARTER.md", "new_source": "x"}, t, client="claude")
        self.assert_denied_out(code_nb1, out_nb1, "claude", label="NotebookEdit CHARTER.md", substr="CHARTER.md")
        code_nb2, out_nb2 = self.run_file_tool("NotebookEdit", {"notebook_path": "../escape.ipynb", "new_source": "x"}, t, client="claude")
        self.assert_denied_out(code_nb2, out_nb2, "claude", label="NotebookEdit escape", substr="escapes thread root")

        # Nested scratch directory (`tmp/scratch`) is honored during stepback!
        t_nest = self.make_thread(
            "t_nest_scratch",
            config_text="[cycle]\nstep_back_every = 2\n[resources]\nscratch = \"tmp/scratch\"\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t_nest / "tmp" / "scratch").mkdir(parents=True, exist_ok=True)
        self.set_state(t_nest)
        self.ok("done", "--home", str(t_nest), "principle", "Cycle 1 before stepback with nested scratch.")
        code_ns, out_ns = self.run_file_tool("Write", {"file_path": "tmp/scratch/probe.py", "content": "x = 1\n"}, t_nest, client="claude")
        self.assert_allowed_out(code_ns, out_ns, "claude", label="nested scratch Write")


class TestV126HooksInstallUpgradeContainment(HooksTestBase):
    def test_upgrade_dedup_and_user_preservation_across_all_three_clients(self):
        # 1. Claude & Codex: preserve unrelated keys, custom events, user hooks named `my_hooks.py`,
        #    mixed matcher entries; deduplicate/upgrade old Loom paths (including bare `hooks.py` & `loom hooks`).
        for client, install_fn, uninstall_fn, expected_events in (
            ("claude", hooks_mod.install_claude_hooks, hooks_mod.uninstall_claude_hooks, ["PreToolUse", "Stop"]),
            ("codex", hooks_mod.install_codex_hooks, hooks_mod.uninstall_codex_hooks, ["PreToolUse", "Stop", "SessionStart"]),
        ):
            cfg = self.env_dir / f"upgrade_{client}.json"
            cfg.write_text(json.dumps({
                "theme": "solarized",
                "customFlag": 42,
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "Bash|Write",
                            "hooks": [
                                {"type": "command", "command": "python3 my_hooks.py pre-tool-use"},
                                {"type": "command", "command": "python3 /old/v120/hooks.py --client " + client + " pre-tool-use"},
                                {"type": "command", "command": "loom hooks pre-tool-use"},
                            ],
                        },
                        {"matcher": "Read", "hooks": [{"type": "command", "command": "echo keep-read"}]},
                    ],
                    "Stop": [
                        {"hooks": [{"type": "command", "command": f"python3 hooks.py --client {client} stop"}]},
                        {"hooks": [{"type": "command", "command": "python3 /old/loom.py hooks stop"}]},
                    ],
                    "SessionStart": [
                        {"hooks": [
                            {"type": "command", "command": "echo keep-session"},
                            {"type": "command", "command": "python3 /old/scripts/hooks.py session-start"},
                        ]},
                    ],
                    "PostToolUse": [
                        {"matcher": "Bash", "hooks": [{"type": "command", "command": "echo keep-post"}]},
                    ],
                },
            }), encoding="utf-8")

            install_fn(cfg)
            install_fn(cfg)  # idempotent upgrade
            data = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertEqual(data["theme"], "solarized")
            self.assertEqual(data["customFlag"], 42)
            self.assertEqual(data["hooks"]["PostToolUse"][0]["hooks"][0]["command"], "echo keep-post")

            pre_cmds = [h["command"] for g in data["hooks"]["PreToolUse"] for h in g["hooks"]]
            self.assertIn("python3 my_hooks.py pre-tool-use", pre_cmds)
            self.assertIn("echo keep-read", pre_cmds)
            self.assertEqual(sum(1 for c in pre_cmds if hooks_mod._is_loom_hook_command(c)), 1)
            self.assertNotIn("/old/v120/hooks.py", " ".join(pre_cmds))

            stop_cmds = [h["command"] for g in data["hooks"]["Stop"] for h in g["hooks"]]
            self.assertEqual(len(stop_cmds), 1)
            self.assertNotIn("/old/loom.py", stop_cmds[0])

            ss_cmds = [h["command"] for g in data["hooks"]["SessionStart"] for h in g["hooks"]]
            self.assertIn("echo keep-session", ss_cmds)
            self.assertEqual(
                sum(1 for c in ss_cmds if hooks_mod._is_loom_hook_command(c)),
                1 if client == "codex" else 0,
            )
            self.assertEqual(hooks_mod.hooks_health(cfg, client), {"events": expected_events, "missing_scripts": []})

            self.assertTrue(uninstall_fn(cfg))
            self.assertFalse(uninstall_fn(cfg))
            after = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertEqual(after["theme"], "solarized")
            self.assertEqual(after["hooks"]["PostToolUse"][0]["hooks"][0]["command"], "echo keep-post")
            after_pre = [h["command"] for g in after["hooks"]["PreToolUse"] for h in g["hooks"]]
            self.assertEqual(after_pre, ["python3 my_hooks.py pre-tool-use", "echo keep-read"])
            self.assertNotIn("Stop", after["hooks"])
            self.assertEqual(
                [h["command"] for g in after["hooks"]["SessionStart"] for h in g["hooks"]],
                ["echo keep-session"],
            )

        # 2. Antigravity: preserve unrelated top-level groups AND mixed user hooks inside "loom",
        #    upgrade old paths cleanly, and uninstall only Loom handlers.
        ag_cfg = self.env_dir / "upgrade_antigravity.json"
        ag_cfg.write_text(json.dumps({
            "other-plugin": {"Stop": [{"type": "command", "command": "echo other"}]},
            "loom": {
                "PreToolUse": [{
                    "matcher": "run_command",
                    "hooks": [
                        {"type": "command", "command": "echo user-ag-pre"},
                        {"type": "command", "command": "python3 /old/scripts/hooks.py --client antigravity pre-tool-use"},
                    ],
                }],
                "Stop": [
                    {"type": "command", "command": "echo user-ag-stop"},
                    {"type": "command", "command": "python3 /old/hooks.py --client antigravity stop"},
                ],
                "SessionStart": [
                    {"type": "command", "command": "python3 /old/scripts/hooks.py --client antigravity session-start"},
                ],
            },
        }), encoding="utf-8")
        hooks_mod.install_antigravity_hooks(ag_cfg)
        hooks_mod.install_antigravity_hooks(ag_cfg)
        ag_data = json.loads(ag_cfg.read_text(encoding="utf-8"))
        self.assertEqual(ag_data["other-plugin"]["Stop"][0]["command"], "echo other")
        ag_pre_cmds = [h["command"] for g in ag_data["loom"]["PreToolUse"] for h in g["hooks"]]
        self.assertIn("echo user-ag-pre", ag_pre_cmds)
        self.assertEqual(sum(1 for c in ag_pre_cmds if hooks_mod._is_loom_hook_command(c)), 1)
        ag_stop_cmds = [h["command"] for h in ag_data["loom"]["Stop"]]
        self.assertIn("echo user-ag-stop", ag_stop_cmds)
        self.assertEqual(sum(1 for c in ag_stop_cmds if hooks_mod._is_loom_hook_command(c)), 1)
        self.assertNotIn("SessionStart", ag_data["loom"])
        self.assertEqual(hooks_mod.hooks_health(ag_cfg, "antigravity"), {"events": ["PreToolUse", "Stop"], "missing_scripts": []})

        # Re-installing Antigravity hooks over {"loom": {"enabled": false, ...}} clears enabled=false
        # so hooks become active immediately while preserving unrelated keys & user hooks.
        ag_disabled = json.loads(ag_cfg.read_text(encoding="utf-8"))
        ag_disabled["loom"]["enabled"] = False
        ag_cfg.write_text(json.dumps(ag_disabled), encoding="utf-8")
        self.assertEqual(hooks_mod.hooks_installed(ag_cfg, client="antigravity"), [])
        self.ok("hooks", "install", "--client", "antigravity", "--settings", str(ag_cfg))
        self.assertEqual(hooks_mod.hooks_installed(ag_cfg, client="antigravity"), ["PreToolUse", "Stop"])
        ag_reenabled = json.loads(ag_cfg.read_text(encoding="utf-8"))
        self.assertNotIn("enabled", ag_reenabled["loom"])
        self.assertIn("echo user-ag-stop", [h["command"] for h in ag_reenabled["loom"]["Stop"]])

        self.assertTrue(hooks_mod.uninstall_antigravity_hooks(ag_cfg))
        self.assertFalse(hooks_mod.uninstall_antigravity_hooks(ag_cfg))
        ag_after = json.loads(ag_cfg.read_text(encoding="utf-8"))
        self.assertEqual([h["command"] for g in ag_after["loom"]["PreToolUse"] for h in g["hooks"]], ["echo user-ag-pre"])
        self.assertEqual([h["command"] for h in ag_after["loom"]["Stop"]], ["echo user-ag-stop"])

    def test_symlink_nonregular_and_corrupt_settings_refused_without_wiping(self):
        outside = self.env_dir / "outside_scope"
        outside.mkdir()
        outside_secret = outside / "secret.json"
        outside_secret.write_text('{"keep": "secret"}\n', encoding="utf-8")

        for client, dirname, filename in (
            ("claude", ".claude", "settings.json"),
            ("codex", ".codex", "hooks.json"),
            ("antigravity", ".agents", "hooks.json"),
        ):
            # A. Escaping symlink parent dir (.claude / .codex / .agents -> outside_scope)
            proj_dir = self.make_thread(f"proj_symdir_{client}")
            (proj_dir / dirname).symlink_to(outside)
            for action in ("install", "uninstall"):
                rc, out = self.run_loom("hooks", action, "--client", client, "--scope", "project", "--home", str(proj_dir))
                self.assertEqual(rc, 2, f"{client} {action} must refuse symlink {dirname}: {out}")
                self.assertIn("symlink", out)
            self.assertFalse((outside / filename).exists())
            self.assertEqual(hooks_mod.hooks_health(proj_dir / dirname / filename, client), {"events": [], "missing_scripts": []})

            # A2. Explicit --settings traversing symlinked guarded grandparent (.gemini/config/hooks.json, .claude/sub/settings.json)
            (outside / "sub").mkdir(exist_ok=True)
            nested_sym = proj_dir / dirname / "sub" / filename
            for action in ("install", "uninstall"):
                rc_g, out_g = self.run_loom("hooks", action, "--client", client, "--settings", str(nested_sym))
                self.assertEqual(rc_g, 2, f"{client} {action} --settings must refuse symlinked grandparent {dirname}: {out_g}")
                self.assertIn("symlink", out_g)
            self.assertFalse((outside / "sub" / filename).exists())

            # B. Symlinked settings file (both live target and dangling) via project scope & explicit --settings
            proj_file = self.make_thread(f"proj_symfile_{client}")
            (proj_file / dirname).mkdir()
            sym_cfg = proj_file / dirname / filename
            sym_cfg.symlink_to(outside_secret)
            for extra_args in (
                ("--scope", "project", "--home", str(proj_file)),
                ("--settings", str(sym_cfg)),
            ):
                for action in ("install", "uninstall"):
                    rc, out = self.run_loom("hooks", action, "--client", client, *extra_args)
                    self.assertEqual(rc, 2, f"{client} {action} {extra_args} must refuse symlink file: {out}")
                    self.assertIn("symlink", out)
            self.assertEqual(outside_secret.read_text(encoding="utf-8"), '{"keep": "secret"}\n')
            self.assertEqual(hooks_mod.hooks_health(sym_cfg, client), {"events": [], "missing_scripts": []})

            sym_cfg.unlink()
            sym_cfg.symlink_to(outside / "dangling.json")
            rc_d, out_d = self.run_loom("hooks", "install", "--client", client, "--settings", str(sym_cfg))
            self.assertEqual(rc_d, 2, out_d)
            self.assertIn("symlink", out_d)
            self.assertFalse((outside / "dangling.json").exists())

            # C. Non-regular settings target (FIFO) refused cleanly without blocking
            fifo_cfg = self.env_dir / f"fifo_{client}.json"
            os.mkfifo(fifo_cfg)
            for action in ("install", "uninstall"):
                rc_f, out_f = self.run_loom("hooks", action, "--client", client, "--settings", str(fifo_cfg))
                self.assertEqual(rc_f, 2, f"{client} {action} must refuse FIFO: {out_f}")
                self.assertIn("not a regular file", out_f)
            self.assertEqual(hooks_mod.hooks_health(fifo_cfg, client), {"events": [], "missing_scripts": []})

            # D. Regular file blocking parent dir refused cleanly
            proj_blk = self.make_thread(f"proj_blk_{client}")
            (proj_blk / dirname).write_text("not a dir\n", encoding="utf-8")
            rc_b, out_b = self.run_loom("hooks", "install", "--client", client, "--scope", "project", "--home", str(proj_blk))
            self.assertEqual(rc_b, 2, out_b)
            self.assertEqual((proj_blk / dirname).read_text(encoding="utf-8"), "not a dir\n")

            # E. Corrupt / non-dict / invalid-shape settings JSON NEVER wiped on install or uninstall
            env_key = "loom" if client == "antigravity" else "hooks"
            corrupt_payloads = [
                "{broken json",
                "[]",
                '"just a string"',
                "123",
                "null",
                json.dumps({env_key: "not-a-dict"}),
                json.dumps({env_key: {"PreToolUse": "not-a-list"}}),
            ]
            for idx, raw in enumerate(corrupt_payloads):
                bad_cfg = self.env_dir / f"corrupt_{client}_{idx}.json"
                bad_cfg.write_text(raw, encoding="utf-8")
                rc_i, out_i = self.run_loom("hooks", "install", "--client", client, "--settings", str(bad_cfg))
                self.assertEqual(rc_i, 2, f"{client} install should fail on {raw!r}: {out_i}")
                self.assertEqual(bad_cfg.read_text(encoding="utf-8"), raw, "install must never wipe corrupt settings!")
                if idx < 6:  # top-level corrupt / non-dict / non-dict envelope also rejected on uninstall
                    rc_u, out_u = self.run_loom("hooks", "uninstall", "--client", client, "--settings", str(bad_cfg))
                    self.assertEqual(rc_u, 2, f"{client} uninstall should fail on {raw!r}: {out_u}")
                    self.assertEqual(bad_cfg.read_text(encoding="utf-8"), raw, "uninstall must never wipe corrupt settings!")


        # Also verify explicit --settings with symlinked .gemini grandparent (e.g., .gemini/config/hooks.json)
        # AND a non-guarded escaping symlinked parent dir (e.g., custom_link_dir/custom.json -> outside).
        gem_repo = self.make_thread("proj_sym_gemini")
        (gem_repo / ".gemini").symlink_to(outside)
        (outside / "config").mkdir(exist_ok=True)
        gem_cfg = gem_repo / ".gemini" / "config" / "hooks.json"
        rc_gem, out_gem = self.run_loom("hooks", "install", "--client", "antigravity", "--settings", str(gem_cfg))
        self.assertEqual(rc_gem, 2, out_gem)
        self.assertIn("symlink", out_gem)
        self.assertFalse((outside / "config" / "hooks.json").exists())

        ng_repo = self.make_thread("proj_sym_nonguarded")
        (ng_repo / "custom_link_dir").symlink_to(outside)
        ng_cfg = ng_repo / "custom_link_dir" / "custom.json"
        for action in ("install", "uninstall"):
            rc_ng, out_ng = self.run_loom("hooks", action, "--client", "claude", "--settings", str(ng_cfg))
            self.assertEqual(rc_ng, 2, f"non-guarded escaping symlink parent must fail on {action}: {out_ng}")
            self.assertIn("symlink", out_ng)
        self.assertFalse((outside / "custom.json").exists())

    def test_stepback_bom_new_file_inline_shebang_fifo_preview_and_state_exemption(self):
        t = self.make_thread(
            "t_v126_stepback_edge",
            config_text="[cycle]\nstep_back_every = 2\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t / "notes.txt").write_text("plain note\n", encoding="utf-8")
        self.set_state(t, next_step="Enter stepback next.")
        self.ok("done", "--home", str(t), "principle", "Cycle 1 to trigger stepback.")

        # 1. Brand-new `.txt` file created via Write with UTF-8 BOM + shebang MUST deny during stepback!
        code_bom, out_bom = self.run_file_tool(
            "Write", {"file_path": "brand_new_bom.txt", "content": "\ufeff#!/bin/sh\necho hi\n"}, t, client="claude",
        )
        self.assert_denied_out(code_bom, out_bom, "claude", label="Write brand-new BOM shebang .txt", substr="step back")
        # Plain UTF-8 BOM .txt without shebang stays allowed.
        code_plain, out_plain = self.run_file_tool(
            "Write", {"file_path": "brand_new_plain.txt", "content": "\ufeffplain note\n"}, t, client="claude",
        )
        self.assert_allowed_out(code_plain, out_plain, "claude", label="Write brand-new BOM plain .txt")

        # 2. Inline script writing a shebang to a `.txt` file during stepback MUST deny (specifically via has_shebang)!
        self.assert_shell_denied('python3 -c \'open("notes.txt","w").write("#!sh")\'', t, substr="notes.txt")
        self.assert_shell_allowed('python3 -c \'open("notes.txt","w").write("plain")\'', t)

        # 3. `_read_small_regular_text` on a FIFO or directory returns None immediately without blocking.
        fifo_txt = t / "pipe_note.txt"
        os.mkfifo(fifo_txt)
        dir_txt = t / "dir_note.txt"
        dir_txt.mkdir()
        self.assertIsNone(hooks_mod._read_small_regular_text(fifo_txt))
        self.assertIsNone(hooks_mod._read_small_regular_text(dir_txt))
        self.assertFalse(hooks_mod._edit_introduces_shebang(fifo_txt, {"old_string": "a", "new_string": "#!/bin/sh"}, t))

        # 4. `STATE.md` stays exempt in `_is_exempt_rel` during stepback (even with `#!` text) and cleanup.
        code_st, out_st = self.run_file_tool(
            "Write",
            {"file_path": "STATE.md", "content": "#!/bin/sh\n# State\n## Big picture\nOk.\n## Next\nNext.\n"},
            t, client="claude",
        )
        self.assert_allowed_out(code_st, out_st, "claude", label="Write STATE.md during stepback")
        self.assert_shell_allowed("echo '#!/bin/sh' > STATE.md", t)

        # Over-budget cleanup: recreating missing STATE.md stays allowed.
        t_clean = self.make_thread(
            "t_v126_cleanup_state",
            config_text="[budget]\nfiles = 1\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
        )
        (t_clean / "a.py").write_text("a = 1\n", encoding="utf-8")
        (t_clean / "b.py").write_text("b = 2\n", encoding="utf-8")
        (t_clean / "STATE.md").unlink()
        code_cs, out_cs = self.run_file_tool(
            "Write", {"file_path": "STATE.md", "content": "# State\n## Big picture\nClean.\n## Next\nDelete b.py.\n"},
            t_clean, client="claude",
        )
        self.assert_allowed_out(code_cs, out_cs, "claude", label="recreate STATE.md during over-budget cleanup")

        # 5. Guarded hook dir symlink pointing INSIDE the project root is still refused on hooks install;
        #    _validate_settings_path rejects NUL bytes with HookError.
        t_inlink = self.make_thread("t_hook_inlink")
        real_dir = t_inlink / "real_dir"
        real_dir.mkdir()
        (t_inlink / ".claude").symlink_to(real_dir)
        rc_hi, out_hi = self.run_loom("hooks", "install", "--home", str(t_inlink))
        self.assertEqual(rc_hi, 2, out_hi)
        self.assertIn("symlink", out_hi.lower())
        with self.assertRaises(hooks_mod.HookError):
            hooks_mod._validate_settings_path(t_inlink / "bad\x00settings.json", scope_root=t_inlink)

        # 6. PreToolUse protects thread root on delete_file/move_file/rename_file, and shell tool running
        #    with cwd in a sealed child thread inside an unsealed parent denies editing child's CHARTER.md.
        for root_tool, t_in in (
            ("delete_file", {"path": str(t)}),
            ("move_file", {"path": str(t), "destination": str(t / "moved")}),
            ("rename_file", {"path": str(t), "new_path": str(t / "renamed")}),
        ):
            rc_rt, out_rt = self.run_file_tool(root_tool, t_in, t, client="claude")
            self.assert_denied_out(rc_rt, out_rt, "claude", label=f"{root_tool} on thread root")

        parent_unsealed = self.make_thread("t_parent_unsealed_v128", seal=False)
        child_sealed = self.make_thread(
            "t_parent_unsealed_v128/child_sealed",
            config_text="[cycle]\nstep_back_every = 2\n[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n",
            seal=True,
        )
        (child_sealed / "STATE.md").write_text(
            "# State\n\n## Big picture\nBaseline done.\n\n## Next\nStep back now.\n\n## Waiting on the researcher\nNothing.\n",
            encoding="utf-8",
        )
        self.ok("done", "--home", str(child_sealed), "principle", "Completed cycle 1 so stepback is due.")
        rc_sc, out_sc = hooks_mod.handle_pre_tool_use(
            {
                "cwd": str(parent_unsealed),
                "tool_name": "Bash",
                "tool_input": {"command": "echo hack >> CHARTER.md", "cwd": str(child_sealed)},
            },
            client="claude",
        )
        self.assert_denied_out(rc_sc, out_sc, "claude", substr="CHARTER.md", label="sealed child CHARTER inside unsealed parent")
        rc_sb, out_sb = hooks_mod.handle_pre_tool_use(
            {
                "cwd": str(parent_unsealed),
                "tool_name": "Bash",
                "tool_input": {"command": "echo 'x = 1' > train.py", "cwd": str(child_sealed)},
            },
            client="claude",
        )
        self.assert_denied_out(rc_sb, out_sb, "claude", substr="step back", label="sealed child stepback inside unsealed parent")
        rc_gr, out_gr = hooks_mod.handle_pre_tool_use(
            {
                "cwd": str(parent_unsealed),
                "tool_name": "Bash",
                "tool_input": {"command": f"git -C {shlex.quote(str(parent_unsealed))} reset --hard", "cwd": str(child_sealed)},
            },
            client="claude",
        )
        self.assert_denied_out(rc_gr, out_gr, "claude", substr="reset", label="sealed child git reset --hard inside unsealed parent")


if __name__ == "__main__":
    unittest.main()
