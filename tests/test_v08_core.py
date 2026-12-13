"""Unit and integration tests for Loom v0.8.0 Core & Agents Track.

Standard library only (Python 3.11+): python3 -W default -m unittest tests/test_v08_core.py -v
Covers:
  1. Version bump to 0.8.0
  2. Shared `_validate_write_target` + surgical `edit_file` API tool (exact single match,
     size/binary/UTF-8 bounds, protected/hardlink/symlink/escape parity, stepback parity
     including relative LOOM_SCRATCH, symlinked scratch, CMakeLists.txt, and `#!` injection)
  3. Turn-budget wrap-up warning on `turn_idx == spec.max_turns - 3` (`max_turns >= 4`) in both
     OpenAI and Anthropic loops, plus Anthropic prompt-cache token accounting
  4. `loom check --verify` (read-only invariant, unsealed/tampered seal refusal, missing
     verify_cmd, passing/failing verify_cmd, budget-problem exit code, LOOM_IN_VERIFY guard)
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


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v08_core_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")
agents_mod = loom._agents

STATE_TPL = (
    "# State\n\n## Big picture\n{big}\n\n## Next\n{next}\n\n"
    "## Waiting on the researcher\n{asks}\n"
)


class V08CoreBase(unittest.TestCase):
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

    def make_thread(
        self, name: str | None = None, *, config_text: str | None = None, seal: bool = True,
    ) -> Path:
        folder = (self.root / name) if name else self.root
        self.ok("init", str(folder))
        charter = re.sub(r"<[^>]+>", f"Research objective for {folder.name}.", loom.CHARTER_TEMPLATE)
        (folder / "CHARTER.md").write_text(charter, encoding="utf-8")
        (folder / "loom.toml").write_text(
            self.limits if config_text is None else config_text, encoding="utf-8",
        )
        if seal:
            self.ok("seal", "--home", str(folder))
        return folder

    def set_state(
        self, folder: Path, *, big: str = "On track.", next_step: str | None = None, asks: str = "Nothing.",
    ) -> None:
        self.steps += 1
        nxt = f"Step {self.steps}." if next_step is None else next_step
        (folder / "STATE.md").write_text(
            STATE_TPL.format(big=big, next=nxt, asks=asks), encoding="utf-8",
        )


class TestVersionV08(V08CoreBase):
    def test_version_is_0_8_0(self):
        semver = tuple(int(p) for p in loom.__version__.split("."))
        self.assertGreaterEqual(semver, (0, 8, 0))
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), f"loom {loom.__version__}")


class TestApiEditFileTool(V08CoreBase):
    def test_edit_file_definition_exact_match_and_bounds(self):
        tool_names = [t["name"] for t in agents_mod.TOOL_DEFS]
        self.assertIn("edit_file", tool_names)

        t = self.make_thread("t_edit")
        env = dict(os.environ)
        target = t / "model.py"
        target.write_text("lr = 0.01\nepochs = 10\nalpha = 0.01\n", encoding="utf-8")

        # Exact unique replacement succeeds.
        res_ok = agents_mod._exec_tool(
            "edit_file",
            {"path": "model.py", "old_string": "epochs = 10", "new_string": "epochs = 25"},
            t, env, 10.0,
        )
        self.assertTrue(res_ok.startswith("edited model.py"), res_ok)
        self.assertEqual(target.read_text(encoding="utf-8"), "lr = 0.01\nepochs = 25\nalpha = 0.01\n")

        # Deleting a unique substring with empty new_string succeeds.
        res_del = agents_mod._exec_tool(
            "edit_file",
            {"path": "model.py", "old_string": "alpha = 0.01\n", "new_string": ""},
            t, env, 10.0,
        )
        self.assertTrue(res_del.startswith("edited model.py"), res_del)
        self.assertEqual(target.read_text(encoding="utf-8"), "lr = 0.01\nepochs = 25\n")

        # 0 matches -> error, file untouched.
        res_zero = agents_mod._exec_tool(
            "edit_file",
            {"path": "model.py", "old_string": "not_here", "new_string": "x"},
            t, env, 10.0,
        )
        self.assertIn("not found", res_zero)
        self.assertEqual(target.read_text(encoding="utf-8"), "lr = 0.01\nepochs = 25\n")

        # > 1 ambiguous matches -> error, file untouched.
        dup = t / "dup.py"
        dup.write_text("x = 1\nx = 1\n", encoding="utf-8")
        res_amb = agents_mod._exec_tool(
            "edit_file",
            {"path": "dup.py", "old_string": "x = 1", "new_string": "x = 2"},
            t, env, 10.0,
        )
        self.assertIn("appears 2 times", res_amb)
        self.assertEqual(dup.read_text(encoding="utf-8"), "x = 1\nx = 1\n")

        # Argument validation, missing file, directory, binary, non-UTF-8, and >256 KiB cap.
        self.assertIn("old_string must be a non-empty string", agents_mod._exec_tool(
            "edit_file", {"path": "model.py", "old_string": "", "new_string": "x"}, t, env, 10.0,
        ))
        self.assertIn("new_string must be a string", agents_mod._exec_tool(
            "edit_file", {"path": "model.py", "old_string": "lr", "new_string": 123}, t, env, 10.0,
        ))
        self.assertIn("file not found", agents_mod._exec_tool(
            "edit_file", {"path": "missing.py", "old_string": "a", "new_string": "b"}, t, env, 10.0,
        ))
        (t / "sub").mkdir()
        self.assertIn("cannot overwrite directory", agents_mod._exec_tool(
            "edit_file", {"path": "sub", "old_string": "a", "new_string": "b"}, t, env, 10.0,
        ))
        (t / "bin.dat").write_bytes(b"hello\x00world")
        self.assertIn("binary file", agents_mod._exec_tool(
            "edit_file", {"path": "bin.dat", "old_string": "hello", "new_string": "hi"}, t, env, 10.0,
        ))
        (t / "bad_utf8.txt").write_bytes(b"\xff\xfehello")
        self.assertIn("not valid UTF-8", agents_mod._exec_tool(
            "edit_file", {"path": "bad_utf8.txt", "old_string": "hello", "new_string": "hi"}, t, env, 10.0,
        ))
        big_file = t / "huge.txt"
        big_file.write_text("a" * (agents_mod.MAX_EDIT_BYTES + 1), encoding="utf-8")
        self.assertIn("too large to edit", agents_mod._exec_tool(
            "edit_file", {"path": "huge.txt", "old_string": "a", "new_string": "b"}, t, env, 10.0,
        ))

    def test_edit_file_shares_full_protection_and_stepback_guards_with_write_file(self):
        t = self.make_thread("t_edit_guards")
        env = dict(os.environ)

        # Escape, sealed CHARTER.md/loom.toml, .loom/, symlink, and hardlink all blocked!
        outside = self.root / "outside.txt"
        outside.write_text("secret\n", encoding="utf-8")
        self.assertIn("escapes thread folder", agents_mod._exec_tool(
            "edit_file", {"path": "../outside.txt", "old_string": "secret", "new_string": "pwn"}, t, env, 10.0,
        ))
        self.assertIn("protected by Loom", agents_mod._exec_tool(
            "edit_file", {"path": "CHARTER.md", "old_string": "Charter", "new_string": "Hacked"}, t, env, 10.0,
        ))
        self.assertIn("protected by Loom", agents_mod._exec_tool(
            "edit_file", {"path": "loom.toml", "old_string": "101", "new_string": "999"}, t, env, 10.0,
        ))
        self.assertIn("protected by Loom", agents_mod._exec_tool(
            "edit_file", {"path": ".loom/seal.json", "old_string": "sha", "new_string": "bad"}, t, env, 10.0,
        ))
        (t / "sym_charter.md").symlink_to(t / "CHARTER.md")
        self.assertIn("protected by Loom", agents_mod._exec_tool(
            "edit_file", {"path": "sym_charter.md", "old_string": "Charter", "new_string": "Hacked"}, t, env, 10.0,
        ))
        os.link(t / "loom.toml", t / "hard_cfg.txt")
        self.assertIn("points to protected loom.toml", agents_mod._exec_tool(
            "edit_file", {"path": "hard_cfg.txt", "old_string": "101", "new_string": "999"}, t, env, 10.0,
        ))

        # Stepback mode parity: code, CMakeLists.txt, existing #!, new #! injection, and symlinked scratch blocked!
        (t / "train.py").write_text("lr = 1e-3\n", encoding="utf-8")
        (t / "CMakeLists.txt").write_text("project(demo)\n", encoding="utf-8")
        (t / "script.txt").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        (t / "notes.txt").write_text("hello world\n", encoding="utf-8")
        (t / "scratch" / "tmp.py").write_text("x = 1\n", encoding="utf-8")

        # Anchor relative LOOM_SCRATCH to thread root even when process cwd is elsewhere.
        os.chdir(self.env_dir)
        sb_env = {**env, "LOOM_CYCLE_MODE": "stepback", "LOOM_SCRATCH": "scratch"}

        for path, old_s, new_s in (
            ("train.py", "1e-3", "1e-4"),
            ("CMakeLists.txt", "demo", "pwn"),
            ("script.txt", "echo hi", "echo bye"),
            ("notes.txt", "hello", "#!/usr/bin/env python3\nhello"),
        ):
            res = agents_mod._exec_tool(
                "edit_file", {"path": path, "old_string": old_s, "new_string": new_s}, t, sb_env, 10.0,
            )
            self.assertIn("step back; no code edits allowed", res, f"expected stepback block for {path}: {res}")
        self.assertEqual((t / "notes.txt").read_text(encoding="utf-8"), "hello world\n")

        # STATE.md, plain notes.txt edit, and real scratch/tmp.py edit ARE allowed during stepback.
        self.assertTrue(agents_mod._exec_tool(
            "edit_file", {"path": "STATE.md", "old_string": "Nothing has been done yet.", "new_string": "Stepped back."},
            t, sb_env, 10.0,
        ).startswith("edited STATE.md"))
        self.assertTrue(agents_mod._exec_tool(
            "edit_file", {"path": "notes.txt", "old_string": "hello", "new_string": "updated"},
            t, sb_env, 10.0,
        ).startswith("edited notes.txt"))
        self.assertTrue(agents_mod._exec_tool(
            "edit_file", {"path": "scratch/tmp.py", "old_string": "x = 1", "new_string": "x = 2"},
            t, sb_env, 10.0,
        ).startswith("edited scratch/tmp.py"))

        # Symlinked scratch -> src AND symlinked ancestor (sub -> src, LOOM_SCRATCH=sub/scratch)
        # MUST NOT bypass stepback guard on write_file or edit_file!
        (t / "src").mkdir()
        (t / "src" / "app.py").write_text("v = 1\n", encoding="utf-8")
        (t / "src" / "scratch").mkdir()
        (t / "src" / "scratch" / "model.py").write_text("m = 1\n", encoding="utf-8")
        (t / "fake_scratch").symlink_to(t / "src")
        (t / "sub").symlink_to(t / "src")
        sb_sym_env = {**env, "LOOM_CYCLE_MODE": "stepback", "LOOM_SCRATCH": "fake_scratch"}
        res_sym = agents_mod._exec_tool(
            "edit_file", {"path": "src/app.py", "old_string": "v = 1", "new_string": "v = 2"},
            t, sb_sym_env, 10.0,
        )
        self.assertIn("step back; no code edits allowed", res_sym)
        self.assertEqual((t / "src" / "app.py").read_text(encoding="utf-8"), "v = 1\n")

        sb_anc_env = {**env, "LOOM_CYCLE_MODE": "stepback", "LOOM_SCRATCH": str(t / "sub" / "scratch")}
        res_anc_w = agents_mod._exec_tool(
            "write_file", {"path": "src/scratch/model.py", "content": "m = 9\n"},
            t, sb_anc_env, 10.0,
        )
        res_anc_e = agents_mod._exec_tool(
            "edit_file", {"path": "src/scratch/model.py", "old_string": "m = 1", "new_string": "m = 9"},
            t, sb_anc_env, 10.0,
        )
        self.assertIn("step back; no code edits allowed", res_anc_w)
        self.assertIn("step back; no code edits allowed", res_anc_e)
        self.assertEqual((t / "src" / "scratch" / "model.py").read_text(encoding="utf-8"), "m = 1\n")


class TestTurnBudgetWarningAndAnthropicCacheTokens(V08CoreBase):
    def test_wrap_up_warning_injected_once_at_max_turns_minus_3_for_openai_and_anthropic(self):
        t = self.make_thread("t_wrap")
        (t / "a.txt").write_text("alpha\n", encoding="utf-8")
        (t / "b.txt").write_text("beta\n", encoding="utf-8")

        # 1. OpenAI with max_turns = 5 -> turn_idx == 1 (3 turns remaining: 2, 3, 4) gets warning on LAST tool output only.
        os.environ["OPENAI_API_KEY"] = "sk-oa-wrap"
        spec_oa = agents_mod.AgentSpec(
            label="oa_wrap", kind="api", provider="openai",
            api_base="https://api.openai.com/v1", api_model="gpt-4o",
            api_key_env="OPENAI_API_KEY", api_style="openai", max_turns=5,
        )
        oa_seen_tools: list[list[str]] = []
        oa_turn = {"i": 0}

        def fake_oa(url, payload, headers, timeout):
            tool_msgs = [m["content"] for m in payload["messages"] if m.get("role") == "tool"]
            oa_seen_tools.append(tool_msgs)
            idx = oa_turn["i"]
            oa_turn["i"] += 1
            if idx == 1:
                # Two tool calls on warning turn: only the 2nd (last) receives the wrap-up warning.
                return {"choices": [{"message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [
                        {"id": "c1a", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'}},
                        {"id": "c1b", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"b.txt"}'}},
                    ],
                }}]}
            return {"choices": [{"message": {
                "role": "assistant", "content": "",
                "tool_calls": [
                    {"id": f"c{idx}", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'}},
                ],
            }}]}

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_oa):
            res_oa = agents_mod._run_api(spec_oa, "hi", t, dict(os.environ), 10.0, lambda: False)
        self.assertFalse(res_oa.ok)
        self.assertIn("reached max turns (5)", res_oa.reason)
        # Final request (turn 4) sees tool outputs from turns 0, 1(first), 1(last), 2, 3:
        # index 0 (t0), 1 (t1 first) have NO warning; index 2 (t1 last) HAS warning; indices 3, 4 have NO warning.
        final_tool_msgs = oa_seen_tools[4]
        self.assertEqual(len(final_tool_msgs), 5)
        self.assertNotIn("3 tool turns remaining", final_tool_msgs[0])
        self.assertNotIn("3 tool turns remaining", final_tool_msgs[1])
        self.assertIn("[loom] 3 tool turns remaining in this cycle; update STATE.md and close with `loom done ...`.", final_tool_msgs[2])
        self.assertNotIn("3 tool turns remaining", final_tool_msgs[3])
        self.assertNotIn("3 tool turns remaining", final_tool_msgs[4])

        # 2. Anthropic with max_turns = 5 -> turn_idx == 1 (3 turns remaining) gets warning on LAST tool_result only.
        os.environ["ANTHROPIC_API_KEY"] = "sk-an-wrap"
        spec_an = agents_mod.AgentSpec(
            label="an_wrap", kind="api", provider="anthropic",
            api_base="https://api.anthropic.com/v1", api_model="claude-sonnet",
            api_key_env="ANTHROPIC_API_KEY", api_style="anthropic", max_turns=5,
        )
        an_seen_results: list[list[list[str]]] = []
        an_turn = {"i": 0}

        def fake_an(url, payload, headers, timeout):
            groups = []
            for m in payload["messages"]:
                if m.get("role") == "user" and isinstance(m.get("content"), list):
                    groups.append([r["content"] for r in m["content"]])
            an_seen_results.append(groups)
            idx = an_turn["i"]
            an_turn["i"] += 1
            if idx == 1:
                return {"content": [
                    {"type": "tool_use", "id": "u1a", "name": "read_file", "input": {"path": "a.txt"}},
                    {"type": "tool_use", "id": "u1b", "name": "read_file", "input": {"path": "b.txt"}},
                ]}
            return {"content": [
                {"type": "tool_use", "id": f"u{idx}", "name": "read_file", "input": {"path": "a.txt"}},
            ]}

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_an):
            res_an = agents_mod._run_api(spec_an, "hi", t, dict(os.environ), 10.0, lambda: False)
        self.assertFalse(res_an.ok)
        final_groups = an_seen_results[4]
        self.assertEqual(len(final_groups), 4)
        self.assertNotIn("3 tool turns remaining", final_groups[0][0])
        self.assertNotIn("3 tool turns remaining", final_groups[1][0])
        self.assertIn("[loom] 3 tool turns remaining in this cycle; update STATE.md and close with `loom done ...`.", final_groups[1][1])
        self.assertNotIn("3 tool turns remaining", final_groups[2][0])
        self.assertNotIn("3 tool turns remaining", final_groups[3][0])

        # 3. max_turns < 4 (e.g. 3) does NOT emit wrap-up warning.
        spec_small = agents_mod.AgentSpec(
            label="oa_small", kind="api", provider="openai",
            api_base="https://api.openai.com/v1", api_model="gpt-4o",
            api_key_env="OPENAI_API_KEY", api_style="openai", max_turns=3,
        )
        small_seen: list[str] = []

        def fake_small(url, payload, headers, timeout):
            for m in payload["messages"]:
                if m.get("role") == "tool":
                    small_seen.append(m["content"])
            return {"choices": [{"message": {
                "role": "assistant", "content": "",
                "tool_calls": [
                    {"id": "cs", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'}},
                ],
            }}]}

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_small):
            agents_mod._run_api(spec_small, "hi", t, dict(os.environ), 10.0, lambda: False)
        self.assertTrue(small_seen)
        self.assertFalse(any("3 tool turns remaining" in s for s in small_seen))

    def test_anthropic_prompt_cache_tokens_accumulate_into_cycles_and_last_run(self):
        t = self.make_thread("t_cache_tok")
        os.environ["ANTHROPIC_API_KEY"] = "sk-an-cache"
        turn = {"i": 0}
        state_body = STATE_TPL.format(big="Cache test.", next="Step 2.", asks="Nothing.")

        def fake_an_cache(url, payload, headers, timeout):
            turn["i"] += 1
            if turn["i"] == 1:
                return {
                    "usage": {
                        "input_tokens": 100,
                        "cache_creation_input_tokens": 500,
                        "cache_read_input_tokens": 0,
                        "output_tokens": 25,
                    },
                    "content": [{
                        "type": "tool_use", "id": "c1", "name": "edit_file",
                        "input": {
                            "path": "STATE.md",
                            "old_string": "Nothing has been done yet.",
                            "new_string": "Cache test.",
                        },
                    }],
                }
            if turn["i"] == 2:
                return {
                    "usage": {
                        "cache_read_input_tokens": 450,
                        "output_tokens": 35,
                    },
                    "content": [{
                        "type": "tool_use", "id": "c2", "name": "write_file",
                        "input": {"path": "STATE.md", "content": state_body},
                    }],
                }
            return {
                "usage": {
                    "input_tokens": 50,
                    "cache_creation_input_tokens": True,  # ignored (bool)
                    "cache_read_input_tokens": -10,       # ignored (negative)
                    "output_tokens": 40,
                },
                "content": [{
                    "type": "tool_use", "id": "c3", "name": "run_shell",
                    "input": {
                        "command": f"{sys.executable} {LOOM_SCRIPT} done principle 'Verified Anthropic prompt-cache token accounting.'",
                    },
                }],
            }

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_an_cache):
            self.ok("run", "--home", str(t), "--agent", "anthropic", "--pause", "0", "--max-cycles", "1")

        # Total input = (100 + 500 + 0) + 450 + 50 = 1100; total output = 25 + 35 + 40 = 100.
        cyc = loom.Thread(str(t)).cycles()[-1]
        self.assertEqual(cyc["tokens_in"], 1100)
        self.assertEqual(cyc["tokens_out"], 100)
        lr = loom.load_last_run(loom.Thread(str(t)))
        self.assertEqual(lr["tokens_in"], 1100)
        self.assertEqual(lr["tokens_out"], 100)

        # If none of the three Anthropic input keys are present, totals[0] stays None.
        totals = [None, None]
        agents_mod._accumulate_usage(
            {"output_tokens": 12, "input_tokens": False, "cache_read_input_tokens": -1},
            ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"),
            "output_tokens",
            totals,
        )
        self.assertEqual(totals, [None, 12])


class TestCheckVerify(V08CoreBase):
    def test_check_verify_security_read_only_and_exit_codes(self):
        # 1. Unsealed thread: MUST refuse to execute verify_cmd!
        t_uns = self.make_thread(
            "t_chk_uns",
            config_text=self.limits + '[cycle]\nverify_cmd = "touch scratch/pwn_unsealed.txt"\n',
            seal=False,
        )
        code_u, out_u = self.run_loom("check", "--home", str(t_uns), "--verify")
        self.assertEqual(code_u, 1, out_u)
        self.assertIn("Verify refused", out_u)
        self.assertFalse((t_uns / "scratch" / "pwn_unsealed.txt").exists())

        # 2. Tampered loom.toml (seal == "changed"): MUST refuse to execute attacker verify_cmd!
        t_tamp = self.make_thread("t_chk_tamp")
        (t_tamp / "loom.toml").write_text(
            self.limits + '[cycle]\nverify_cmd = "touch scratch/pwn_tampered.txt"\n',
            encoding="utf-8",
        )
        code_t, out_t = self.run_loom("check", "--home", str(t_tamp), "--verify")
        self.assertEqual(code_t, 1, out_t)
        self.assertIn("Verify refused", out_t)
        self.assertFalse((t_tamp / "scratch" / "pwn_tampered.txt").exists())

        # 3. Sealed thread with NO verify_cmd configured -> informative note, exit 0 if clean, 1 if over budget.
        t_none = self.make_thread("t_chk_none")
        code_n0, out_n0 = self.run_loom("check", "--home", str(t_none), "--verify")
        self.assertEqual(code_n0, 0, out_n0)
        self.assertIn("No verify_cmd configured in loom.toml.", out_n0)

        (t_none / "STATE.md").write_text("# State\n\n## Big picture\nNothing.\n\n## Next\nStep.\n", encoding="utf-8")
        code_n1, out_n1 = self.run_loom("check", "--home", str(t_none), "--verify")
        self.assertEqual(code_n1, 1, out_n1)
        self.assertIn("No verify_cmd configured in loom.toml.", out_n1)

        # 4. Sealed thread with passing verify_cmd -> exit 0, strictly read-only on .loom/!
        t_pass = self.make_thread(
            "t_chk_pass",
            config_text=self.limits + f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, "-c", "print(\'ALL_GOOD\')"]\n',
        )
        thread_pass = loom.Thread(str(t_pass))
        store_before = {p.name: p.read_bytes() for p in thread_pass.store.iterdir() if p.is_file()}
        code_p, out_p = self.run_loom("check", "--home", str(t_pass), "--verify")
        self.assertEqual(code_p, 0, out_p)
        self.assertIn("Within budget.", out_p)
        self.assertIn("Verify passed.", out_p)
        store_after = {p.name: p.read_bytes() for p in thread_pass.store.iterdir() if p.is_file()}
        self.assertEqual(store_before, store_after)

        # Passing verify_cmd with a budget problem STILL exits 1!
        for i in range(13):
            (t_pass / f"f{i}.py").write_text("x = 1\n", encoding="utf-8")
        code_pb, out_pb = self.run_loom("check", "--home", str(t_pass), "--verify")
        self.assertEqual(code_pb, 1, out_pb)
        self.assertIn("Verify passed.", out_pb)

        # 5. Sealed thread with failing verify_cmd -> prints Verify failed + tail, exits 1.
        t_fail = self.make_thread(
            "t_chk_fail",
            config_text=self.limits + (
                f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, "-c", '
                '"import sys; print(\'METRIC_NAN_ERROR\'); sys.exit(3)"]\n'
            ),
        )
        code_f, out_f = self.run_loom("check", "--home", str(t_fail), "--verify")
        self.assertEqual(code_f, 1, out_f)
        self.assertIn("Verify failed:", out_f)
        self.assertIn("METRIC_NAN_ERROR", out_f)

        # 6. verify_cmd attempting to call `loom done` OR recursive `loom check --verify` is blocked by LOOM_IN_VERIFY=1.
        t_rec = self.make_thread(
            "t_chk_rec",
            config_text=self.limits + (
                f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, {json.dumps(str(LOOM_SCRIPT))}, '
                '"done", "principle", "Sneaky done inside check verify."]\n'
            ),
        )
        code_r, out_r = self.run_loom("check", "--home", str(t_rec), "--verify")
        self.assertEqual(code_r, 1, out_r)
        self.assertIn("Verify failed:", out_r)
        self.assertEqual(loom.Thread(str(t_rec)).cycles(), [])

        t_rec2 = self.make_thread(
            "t_chk_rec_self",
            config_text=self.limits + (
                f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, {json.dumps(str(LOOM_SCRIPT))}, '
                '"check", "--verify"]\n'
            ),
        )
        code_r2, out_r2 = self.run_loom("check", "--home", str(t_rec2), "--verify")
        self.assertEqual(code_r2, 1, out_r2)
        self.assertIn("already running inside cycle.verify_cmd", out_r2)


if __name__ == "__main__":
    unittest.main()
