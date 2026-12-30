"""Tests for Loom's agent adapters, API tools, retries, cooldowns, and containment (`agents.py`).

Standard library only (Python 3.11+):
  PYTHONDONTWRITEBYTECODE=1 python3 -W default -m unittest tests/test_agents.py -v

Covers CLI presets, OpenAI/Anthropic API loops, reasoning `max_completion_tokens`,
prompt-cache token telemetry, retries, shared cross-thread cooldown pool,
`read_file`/`write_file`/`edit_file`/`run_shell` containment, URL scheme enforcement,
and malformed HTTP response safety.
"""
from __future__ import annotations

import contextlib
import http.client
import http.server
import io
import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from _helpers import (
    LOOM_SCRIPT,
    LoomOpsTestBase,
    LoomTestBase,
    SCRIPTS,
    SMART_AGENT,
    STATE_TPL,
    ThreadCase,
    agents_mod,
    fake_http_response as _fake_http_response,
    http_err as _http_err,
    loom,
    pool_mod,
)

SCRIPT = LOOM_SCRIPT
agents = agents_mod


class HeterogeneousAgentsAndSwitching(ThreadCase):
    limits = "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"

    def setUp(self):
        super().setUp()
        self._env_backup = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env_backup)
        super().tearDown()

    def make_agent(self):
        agent = self.root.parent / f"het_{self.root.name}.py"
        agent.write_text(SMART_AGENT)
        self.addCleanup(agent.unlink, missing_ok=True)
        return agent

    def test_preset_resolution_clis_models_apis_and_validation(self):
        agents = loom._agents
        c = agents.resolve_specs("sonnet@claude", user_aliases={})[0]
        self.assertEqual(c.kind, "cli")
        self.assertEqual(c.prompt_mode, "stdin")
        self.assertIn("--no-session-persistence", c.cmd)
        self.assertIn("--model", c.cmd)
        self.assertIn("sonnet", c.cmd)

        x = agents.resolve_specs("o3@codex", user_aliases={})[0]
        self.assertEqual(x.cmd[:2], ["codex", "exec"])
        self.assertEqual(x.prompt_mode, "stdin_dash")
        self.assertEqual(x.add_cd_flag, "-C")
        self.assertIn("o3", x.cmd)

        for name, binary in (("agy", "agy"), ("antigravity", "agy"), ("grok", "grok"), ("dsh", "dsh")):
            spec = agents.resolve_specs(name, user_aliases={})[0]
            self.assertEqual(spec.cmd[0], binary)

        ds = agents.resolve_specs("deepseek-reasoner@deepseek", user_aliases={})[0]
        self.assertEqual(ds.kind, "api")
        self.assertEqual(ds.api_model, "deepseek-reasoner")
        self.assertEqual(ds.api_key_env, "DEEPSEEK_API_KEY")
        self.assertEqual(ds.api_style, "openai")

        ant = agents.resolve_specs("claude-opus-4-6@anthropic", user_aliases={})[0]
        self.assertEqual(ant.kind, "api")
        self.assertEqual(ant.api_style, "anthropic")
        self.assertEqual(ant.api_key_env, "ANTHROPIC_API_KEY")

        app = agents.resolve_specs("app", user_aliases={})[0]
        self.assertEqual(app.kind, "app")

        for bad in ("", " , ", "@claude", "sonnet@", "no-such-agent"):
            with self.assertRaises(agents.AgentError):
                agents.resolve_specs(bad, user_aliases={})

        with self.assertRaises(agents.AgentError):
            agents.resolve_specs("a", user_aliases={"a": "b", "b": "a"})

        with self.assertRaises(agents.AgentError):
            agents.resolve_specs("m@custom", user_aliases={"custom": {"cmd": ["echo"]}})

    def test_role_switching_uses_different_agent_for_stepback(self):
        agent = self.make_agent()
        agents_file = self.root.parent / f"agents_{self.root.name}.toml"
        agents_file.write_text(
            f'[fast]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "fast"]\n\n'
            f'[thinker]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "thinker"]\n'
        )
        self.addCleanup(agents_file.unlink, missing_ok=True)
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)

        code, output = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "6",
            "--agent", "fast", "--stepback-agent", "thinker",
        )
        self.assertEqual(code, 0, output)
        cycles = loom.Thread(str(self.root)).cycles()
        self.assertEqual([c["kind"] for c in cycles], ["principle"] * 4 + ["stepback", "principle"])
        self.assertEqual([c["agent"] for c in cycles], ["fast"] * 4 + ["thinker", "fast"])
        self.assertIn("[thinker]", self.ok("brief"))

    def test_fallback_chain_rotates_on_missing_and_failing_agents(self):
        agent = self.make_agent()
        agents_file = self.root.parent / f"fb_{self.root.name}.toml"
        agents_file.write_text(
            '[missing]\ncmd = ["definitely-not-a-real-binary-xyz"]\n\n'
            f'[broken]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "fail"]\n\n'
            f'[good]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "good"]\n'
        )
        self.addCleanup(agents_file.unlink, missing_ok=True)
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)

        code, output = self.run_loom(
            "run", "--pause", "0", "--max-cycles", "1",
            "--agent", "missing,broken,good",
        )
        self.assertEqual(code, 0, output)
        self.assertIn("trying broken", output)
        self.assertIn("trying good", output)
        cycles = loom.Thread(str(self.root)).cycles()
        self.assertEqual(len(cycles), 1)
        self.assertEqual(cycles[0]["agent"], "good")

        # When every agent in the chain is unavailable, fail fast with exit code 2
        os.environ.pop("DEEPSEEK_API_KEY", None)
        code2, output2 = self.run_loom("run", "--pause", "0", "--max-cycles", "5",
                                       "--agent", "missing,deepseek")
        self.assertEqual(code2, 2, output2)
        self.assertIn("DEEPSEEK_API_KEY", output2)

    def test_direct_openai_api_agent_runs_full_cycle_and_blocks_escapes(self):
        turns = {"n": 0, "tool_outputs": [], "urls": [], "headers": []}
        loom_cmd = f"{sys.executable} {SCRIPT}"

        def fake_post(url, payload, headers, timeout):
            turns["n"] += 1
            turns["urls"].append(url)
            turns["headers"].append(headers)
            turns["tool_outputs"] = [
                m.get("content", "") for m in payload.get("messages", []) if m.get("role") == "tool"
            ]
            if turns["n"] == 1:
                msg = {
                    "role": "assistant", "content": None,
                    "tool_calls": [
                        {"id": "t1", "type": "function",
                         "function": {"name": "read_file",
                                      "arguments": json.dumps({"path": "CHARTER.md"})}},
                        {"id": "t2", "type": "function",
                         "function": {"name": "write_file",
                                      "arguments": json.dumps({"path": "../escape.txt", "content": "bad"})}},
                        {"id": "t3", "type": "function",
                         "function": {"name": "write_file",
                                      "arguments": json.dumps({"path": "CHARTER.md", "content": "hack"})}},
                        {"id": "t3b", "type": "function",
                         "function": {"name": "write_file",
                                      "arguments": json.dumps({"path": ".loom/seal.json", "content": "{}"})}},
                    ],
                }
            elif turns["n"] == 2:
                state_body = ("# State\n\n## Big picture\nAPI experiment running.\n\n"
                              "## Next\nEvaluate seed 1.\n\n## Waiting on the researcher\nNothing.\n")
                msg = {
                    "role": "assistant", "content": None,
                    "tool_calls": [
                        {"id": "t4", "type": "function",
                         "function": {"name": "write_file",
                                      "arguments": json.dumps({"path": "exp.py", "content": "print('ok')\n"})}},
                        {"id": "t5", "type": "function",
                         "function": {"name": "write_file",
                                      "arguments": json.dumps({"path": "STATE.md", "content": state_body})}},
                    ],
                }
            else:
                msg = {
                    "role": "assistant", "content": None,
                    "tool_calls": [
                        {"id": "t6", "type": "function",
                         "function": {"name": "run_shell",
                                      "arguments": json.dumps({
                                          "command": f'{loom_cmd} done principle "Created exp.py via direct API agent."'
                                      })}},
                    ],
                }
            return {"choices": [{"message": msg}]}

        os.environ["DEEPSEEK_API_KEY"] = "sk-mock"
        with mock.patch.object(loom._agents, "_http_post_json", side_effect=fake_post):
            code, output = self.run_loom(
                "run", "--pause", "0", "--max-cycles", "1", "--agent", "deepseek-reasoner@deepseek"
            )
        self.assertEqual(code, 0, output)
        self.assertEqual(turns["n"], 3)  # stopped immediately once loom done succeeded
        self.assertEqual(turns["urls"][0], "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(turns["headers"][0]["Authorization"], "Bearer sk-mock")
        self.assertTrue((self.root / "exp.py").is_file())
        self.assertFalse((self.root.parent / "escape.txt").exists())
        self.assertTrue(any("escapes thread folder" in t for t in turns["tool_outputs"]))
        self.assertEqual(sum(1 for t in turns["tool_outputs"] if "protected by Loom" in t), 2)
        cycles = loom.Thread(str(self.root)).cycles()
        self.assertEqual(len(cycles), 1)
        self.assertEqual(cycles[0]["agent"], "deepseek-reasoner@deepseek")

    def test_direct_anthropic_api_agent_runs_full_cycle(self):
        turns = {"n": 0, "urls": [], "headers": []}
        loom_cmd = f"{sys.executable} {SCRIPT}"

        def fake_post(url, payload, headers, timeout):
            turns["n"] += 1
            turns["urls"].append(url)
            turns["headers"].append(headers)
            if turns["n"] == 1:
                state_body = ("# State\n\n## Big picture\nAnthropic API turn.\n\n"
                              "## Next\nRun ablation.\n\n## Waiting on the researcher\nNothing.\n")
                blocks = [
                    {"type": "tool_use", "id": "u1", "name": "write_file",
                     "input": {"path": "STATE.md", "content": state_body}},
                ]
            else:
                blocks = [
                    {"type": "tool_use", "id": "u2", "name": "run_shell",
                     "input": {"command": f'{loom_cmd} done principle "Ran Anthropic API tool cycle."'}},
                ]
            return {"content": blocks}

        os.environ["ANTHROPIC_API_KEY"] = "ant-mock"
        with mock.patch.object(loom._agents, "_http_post_json", side_effect=fake_post):
            code, output = self.run_loom("run", "--pause", "0", "--max-cycles", "1", "--agent", "anthropic")
        self.assertEqual(code, 0, output)
        self.assertEqual(turns["n"], 2)
        self.assertEqual(turns["urls"][0], "https://api.anthropic.com/v1/messages")
        self.assertEqual(turns["headers"][0]["x-api-key"], "ant-mock")
        self.assertEqual(loom.Thread(str(self.root)).cycles()[0]["agent"], "anthropic")

    def test_http_transport_error_parsing_and_429_fallback(self):
        # Verify real HTTPError (429) parsing and localhost proxy bypass in _http_post_json
        err_429 = urllib.error.HTTPError(
            "https://api.deepseek.com/v1/chat/completions", 429, "Too Many Requests", {},
            io.BytesIO(b'{"error":"rate_limit_exceeded"}'),
        )
        fake_opener = mock.MagicMock()
        fake_opener.open.side_effect = err_429
        with mock.patch("urllib.request.build_opener", return_value=fake_opener) as build_mock:
            with self.assertRaises(loom._agents.AgentError) as ctx:
                loom._agents._http_post_json(
                    "https://api.deepseek.com/v1/chat/completions", {}, {}, 10.0
                )
            self.assertIn("HTTP 429", str(ctx.exception))
            self.assertIn("rate_limit_exceeded", str(ctx.exception))
            self.assertEqual(build_mock.call_args.args, ())  # remote URL uses default proxy opener

        ok_opener = mock.MagicMock()
        ok_opener.open.return_value = _fake_http_response({"ok": True})
        with mock.patch("urllib.request.build_opener", return_value=ok_opener) as build_mock:
            res = loom._agents._http_post_json("http://127.0.0.1:11434/v1/chat/completions", {}, {}, 10.0)
            self.assertEqual(res, {"ok": True})
            self.assertEqual(len(build_mock.call_args.args), 1)  # loopback bypasses HTTP_PROXY

        # Verify HTTP 429 automatically rotates to the fallback agent in loom run
        agent = self.make_agent()
        agents_file = self.root.parent / f"rl_{self.root.name}.toml"
        agents_file.write_text(
            f'[backup]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "backup"]\n'
        )
        self.addCleanup(agents_file.unlink, missing_ok=True)
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)
        os.environ["DEEPSEEK_API_KEY"] = "sk-mock"
        with mock.patch.object(
            loom._agents, "_http_post_json",
            side_effect=loom._agents.AgentError("HTTP 429: rate_limit_exceeded"),
        ):
            code, output = self.run_loom(
                "run", "--pause", "0", "--max-cycles", "1", "--agent", "deepseek,backup"
            )
        self.assertEqual(code, 0, output)
        self.assertIn("HTTP 429", output)
        self.assertIn("trying backup", output)
        self.assertEqual(loom.Thread(str(self.root)).cycles()[0]["agent"], "backup")

    def test_gui_app_handoff_and_bg_rejection(self):
        # --bg cannot run interactive GUI handoff
        code_bg, out_bg = self.run_loom("run", "--bg", "--agent", "app")
        self.assertEqual(code_bg, 2, out_bg)
        self.assertIn("cannot be run with `--bg`", out_bg)

        # Typing 'q' stops cleanly after printing the copy-paste brief
        old_stdin = sys.stdin
        try:
            sys.stdin = io.StringIO("q\n")
            code, output = self.run_loom("run", "--pause", "0", "--max-cycles", "2", "--agent", "app")
        finally:
            sys.stdin = old_stdin
        self.assertEqual(code, 0, output)
        self.assertIn("COPY THIS BRIEF INTO CLAUDE CODE APP", output)
        self.assertIn("stopped: stopped by you", output)

    def test_status_lists_ready_agents(self):
        os.environ["DEEPSEEK_API_KEY"] = "sk-test"
        status = self.ok("status")
        self.assertIn("Agents ", status)
        self.assertIn("deepseek(api)", status)
        self.assertIn("app", status)

    def test_unavailable_fallback_does_not_inject_false_nudge(self):
        agent = self.make_agent()
        agents_file = self.root.parent / f"nudge_{self.root.name}.toml"
        agents_file.write_text(
            '[missing]\ncmd = ["definitely-not-installed-xyz"]\n\n'
            f'[broken]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "fail"]\n\n'
            f'[good]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(agent))}, '
            f'{json.dumps(str(SCRIPT))}, "good"]\n'
        )
        self.addCleanup(agents_file.unlink, missing_ok=True)
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)

        # Fallback after an unavailable binary must NOT get a false nudge.
        self.ok("run", "--pause", "0", "--max-cycles", "1", "--agent", "missing,good")
        self.assertNotIn("The previous attempt ended without closing",
                         (self.root / "scratch/prompt_0.txt").read_text())

        # Fallback after an agent that actually ran and failed MUST get the nudge.
        self.ok("run", "--pause", "0", "--max-cycles", "1", "--agent", "broken,good")
        self.assertIn("The previous attempt ended without closing",
                      (self.root / "scratch/prompt_2.txt").read_text())

    def test_toml_agent_tables_role_validation_and_bg_app_rejection(self):
        # [agents.work] TOML table resolves cleanly when no CLI --agent is passed.
        (self.root / "loom.toml").write_text(
            self.limits + '\n[agents.work]\napi_base = "http://localhost:11434/v1"\nmodel = "qwen"\n'
        )
        self.ok("seal")
        cfg = loom.Thread(str(self.root)).config()
        ns = type("A", (), {"cmd": [], "agent": None, "stepback_agent": None, "cleanup_agent": None})()
        specs = loom._resolve_cycle_agents(ns, cfg, "work")
        self.assertEqual(specs[0].kind, "api")
        self.assertEqual(specs[0].api_model, "qwen")

        # Invalid stepback role in loom.toml fails upfront even when starting in work mode.
        (self.root / "loom.toml").write_text(
            self.limits + '\n[agents]\nwork = "claude"\nstepback = "no_such_agent"\n'
        )
        self.ok("seal")
        code_bad, out_bad = self.run_loom("run", "--max-cycles", "1")
        self.assertEqual(code_bad, 2, out_bad)
        self.assertIn("unknown agent", out_bad)

        # Interactive `app` configured on stepback role is rejected upfront under --bg.
        (self.root / "loom.toml").write_text(
            self.limits + '\n[agents]\nwork = "claude"\nstepback = "app"\n'
        )
        self.ok("seal")
        code_bg, out_bg = self.run_loom("run", "--bg", "--max-cycles", "1")
        self.assertEqual(code_bg, 2, out_bg)
        self.assertIn("cannot be run with `--bg`", out_bg)

        # CLI alias with {model} uses default `model` when given, or fails cleanly when absent.
        agents = loom._agents
        tpl = agents.resolve_specs("tpl", user_aliases={"tpl": {"cmd": "mycli --m {model} -p", "model": "v1"}})[0]
        self.assertEqual(tpl.cmd, ["mycli", "--m", "v1", "-p"])
        with self.assertRaises(agents.AgentError):
            agents.resolve_specs("tpl", user_aliases={"tpl": {"cmd": "mycli --m {model} -p"}})

    def test_api_case_insensitive_protection_no_local_key_leak_and_malformed_tool_args(self):
        agents = loom._agents
        # Case-insensitive protection blocks CHARTER.md, loom.toml, and .loom/ regardless of casing.
        for path in ("charter.md", "LOOM.TOML", ".LOOM/seal.json", ".Loom/cycles.jsonl"):
            res = agents._exec_tool("write_file", {"path": path, "content": "hacked"}, self.root, dict(os.environ), 5.0)
            self.assertIn("protected by Loom", res)
        self.assertEqual(loom.Thread(str(self.root)).seal(), "sealed")

        # run_shell uses DEVNULL stdin so stdin-reading commands never hang.
        shell_out = agents._exec_tool("run_shell", {"command": "cat"}, self.root, dict(os.environ), 2.0)
        self.assertIn("exit_code=0", shell_out)

        # Local API aliases never leak cloud LOOM_API_KEY unless key_env is explicitly set.
        os.environ["LOOM_API_KEY"] = "sk-cloud-secret"
        local_spec = agents.resolve_specs(
            "local", user_aliases={"local": {"api_base": "http://localhost:11434/v1", "model": "qwen"}}
        )[0]
        seen_headers = {}

        def capture_headers(url, payload, headers, timeout):
            seen_headers.update(headers)
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

        with mock.patch.object(agents, "_http_post_json", side_effect=capture_headers), \
                contextlib.redirect_stdout(io.StringIO()):
            agents._run_api(local_spec, "hi", self.root, dict(os.environ), 5.0, lambda: False)
        self.assertNotIn("Authorization", seen_headers)

        # Malformed tool arguments (None, "", list) return tool errors instead of crashing.
        for bad_args in (None, "", [1, 2]):
            def bad_tool_post(url, payload, headers, timeout, ba=bad_args):
                return {"choices": [{"message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": ba}}],
                }}]}
            with mock.patch.object(agents, "_http_post_json", side_effect=bad_tool_post):
                r = agents._run_api(local_spec, "hi", self.root, dict(os.environ), 5.0, lambda: False)
                self.assertFalse(r.ok)

        # _http_post_json respects short timeouts (down to 1s, not clamped up to 5s).
        ok_opener = mock.MagicMock()
        ok_opener.open.return_value = _fake_http_response({"ok": True})
        with mock.patch("urllib.request.build_opener", return_value=ok_opener):
            agents._http_post_json("http://127.0.0.1:11434/v1/chat/completions", {}, {}, 1.5)
            self.assertEqual(ok_opener.open.call_args.kwargs["timeout"], 1.5)

        # available_summary reports `api` only when credentials or local base are actually ready.
        os.environ.pop("LOOM_API_KEY", None)
        os.environ["LOOM_API_BASE"] = "https://remote.example/v1"
        self.assertNotIn("api", agents.available_summary())
        os.environ["LOOM_API_BASE"] = "http://127.0.0.1:11434/v1"
        self.assertIn("api", agents.available_summary())
        os.environ.pop("LOOM_API_BASE", None)
        os.environ["LOOM_API_KEY"] = "sk-only"
        self.assertIn("api", agents.available_summary())


class TestSharedCooldownPool(LoomTestBase):
    def _make_closer(self, name: str, *, mode: str = "ok") -> Path:
        script = self.env_dir / f"{name}.py"
        if mode == "rate_limit":
            script.write_text(
                "import sys\n"
                "print('Error: HTTP 429 Too Many Requests - rate limit exceeded', file=sys.stderr)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
        else:
            script.write_text(
                "import pathlib, subprocess, sys\n"
                "log = pathlib.Path('.loom/cycles.jsonl')\n"
                "done = len(log.read_text().splitlines()) if log.exists() else 0\n"
                "pathlib.Path('STATE.md').write_text("
                "f'# State\\n\\n## Big picture\\nOk.\\n\\n## Next\\nStep {done + 2}.\\n\\n"
                "## Waiting on the researcher\\nNothing.\\n')\n"
                "subprocess.run([sys.executable, sys.argv[1], 'done', 'principle', "
                f"'Closed cycle via {name}.'], check=True, capture_output=True)\n",
                encoding="utf-8",
            )
        return script

    def test_cross_thread_shared_cooldown_skips_exhausted_provider(self):
        t1 = self.make_thread("t_cd_1")
        t2 = self.make_thread("t_cd_2")
        backup = self._make_closer("backup")
        agents_file = self.env_dir / "agents.toml"
        agents_file.write_text(
            f'[backup]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(backup))}, {json.dumps(str(LOOM_SCRIPT))}]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)
        os.environ["DEEPSEEK_API_KEY"] = "sk-mock"

        calls = {"deepseek": 0}

        def fake_429(url, payload, headers, timeout):
            calls["deepseek"] += 1
            raise agents_mod.RateLimitError("HTTP 429: rate_limit_exceeded", retry_after=45.0)

        # Thread 1 hits HTTP 429 on deepseek -> records shared cooldown (45s) and falls back to backup.
        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_429):
            out1 = self.ok("run", "--home", str(t1), "--pause", "0", "--max-cycles", "1", "--agent", "deepseek,backup")
        self.assertEqual(calls["deepseek"], 1)
        self.assertIn("cooling down provider 'deepseek' for 45s", out1)
        self.assertEqual(loom.Thread(str(t1)).cycles()[0]["agent"], "backup")

        # Thread 2 immediately skips deepseek WITHOUT making any HTTP request!
        with mock.patch.object(agents_mod, "_http_post_json", side_effect=AssertionError("should have skipped deepseek")):
            out2 = self.ok("run", "--home", str(t2), "--pause", "0", "--max-cycles", "1", "--agent", "deepseek,backup")
        self.assertIn("skipping deepseek (in cooldown", out2)
        self.assertEqual(loom.Thread(str(t2)).cycles()[0]["agent"], "backup")

        # `loom status` and `loom watch --once` both display the active cooldown.
        self.assertIn("Cool   deepseek", self.ok("status", "--home", str(t1)))
        self.assertIn("Cooldowns: deepseek", self.ok("watch", "--once", str(t1), str(t2)))

    def test_cli_rate_limit_tee_detection_backoff_and_corrupt_file_recovery(self):
        # Corrupt cooldown file recovers cleanly without crashing.
        cd_file = Path(os.environ["LOOM_COOLDOWN_FILE"])
        cd_file.write_text("{broken json!!!", encoding="utf-8")
        self.assertEqual(agents_mod.active_cooldowns(), {})

        # Concurrent hits during an active cooldown window do NOT escalate backoff hits.
        d1 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1000.0)
        d1_dup1 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1005.0)
        d1_dup2 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1010.0)
        self.assertEqual((d1, d1_dup1, d1_dup2), (30.0, 25.0, 20.0))
        self.assertEqual(agents_mod.active_cooldowns(now_ts=1010.0)["claude"]["hits"], 1)

        # Sequential post-expiry hits DO escalate exponentially: 30s -> 60s -> 120s, and clear resets.
        d2 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1031.0)
        d3 = agents_mod.record_cooldown("claude", reason="HTTP 429", now_ts=1092.0)
        self.assertEqual((d1, d2, d3), (30.0, 60.0, 120.0))
        self.assertEqual(agents_mod.active_cooldowns(now_ts=1095.0)["claude"]["hits"], 3)
        agents_mod.clear_cooldown("claude", now_ts=1100.0)
        self.assertEqual(agents_mod.cooldown_remaining("claude", now_ts=1100.0)[0], 0.0)

        # CLI rate-limit output detected via live tee -> triggers cooldown & falls back.
        t = self.make_thread("t_cli_rl")
        rl_cli = self._make_closer("rl_cli", mode="rate_limit")
        good = self._make_closer("good_cli")
        agents_file = self.env_dir / "cli_agents.toml"
        agents_file.write_text(
            f'[throttled]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(rl_cli))}]\n\n'
            f'[good]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(good))}, {json.dumps(str(LOOM_SCRIPT))}]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)
        out = self.ok("run", "--home", str(t), "--pause", "0", "--max-cycles", "1", "--agent", "throttled,good")
        self.assertIn("rate-limited; cooling down provider 'alias:throttled'", out)
        self.assertGreater(agents_mod.cooldown_remaining("alias:throttled")[0], 0.0)
        self.assertEqual(loom.Thread(str(t)).cycles()[0]["agent"], "good")

    def test_all_providers_in_cooldown_waits_for_expiry_and_respects_stop(self):
        t = self.make_thread("t_all_cd")
        good = self._make_closer("solo")
        agents_file = self.env_dir / "solo.toml"
        agents_file.write_text(
            f'[solo]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(good))}, {json.dumps(str(LOOM_SCRIPT))}]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)

        # Short cooldown (0.3s) on sole provider -> waits cleanly, runs, and clears cooldown on success!
        agents_mod.record_cooldown("alias:solo", seconds=0.3, reason="burst")
        out = self.ok("run", "--home", str(t), "--pause", "0", "--max-cycles", "1", "--agent", "solo")
        self.assertIn("all providers are in cooldown; waiting", out)
        self.assertIn("cycle 1 closed", out)
        self.assertEqual(agents_mod.cooldown_remaining("alias:solo")[0], 0.0)

        # Long cooldown (120s) + `.loom/STOP` -> stops cleanly within ~1s instead of hanging.
        agents_mod.record_cooldown("alias:solo", seconds=120.0, reason="quota")

        def trigger_stop():
            time.sleep(0.2)
            self.ok("stop", str(t))

        th = threading.Thread(target=trigger_stop)
        th.start()
        t0 = time.monotonic()
        code, out2 = self.run_loom("run", "--home", str(t), "--pause", "0", "--max-cycles", "1", "--agent", "solo")
        elapsed = time.monotonic() - t0
        th.join(timeout=3)
        self.assertEqual(code, 0, out2)
        self.assertIn(".loom/STOP is present", out2)
        self.assertLess(elapsed, 3.0)

    def test_sequential_backoff_gpu_non_hoarding_unavailable_fallback_and_tee_stress(self):
        # 1. Sequential retries after cooldown expiry still back off 30 -> 60 -> 120 until cleared or stale.
        d1 = agents_mod.record_cooldown("openai", now_ts=1000.0)
        d2 = agents_mod.record_cooldown("openai", now_ts=1031.0)  # after 30s expiry
        d3 = agents_mod.record_cooldown("openai", now_ts=1092.0)  # after 60s expiry
        self.assertEqual((d1, d2, d3), (30.0, 60.0, 120.0))
        agents_mod.clear_cooldown("openai", now_ts=1100.0)
        self.assertEqual(agents_mod.record_cooldown("openai", now_ts=1105.0), 30.0)
        # After long staleness (> MAX_COOLDOWN_SECONDS past expiry), backoff resets to 30s.
        self.assertEqual(agents_mod.record_cooldown("openai", now_ts=2000.0), 30.0)

        # Non-finite LOOM_COOLDOWN_SECONDS is ignored cleanly.
        os.environ["LOOM_COOLDOWN_SECONDS"] = "inf"
        self.assertIsNone(agents_mod._env_cooldown_override())
        os.environ["LOOM_COOLDOWN_SECONDS"] = "nan"
        self.assertIsNone(agents_mod._env_cooldown_override())
        os.environ.pop("LOOM_COOLDOWN_SECONDS", None)

        # 2. Thread waiting on provider cooldown does NOT hoard a pooled GPU while sleeping.
        t_gpu = self.make_thread("t_no_hoard")
        good = self._make_closer("good_wait")
        agents_file = self.env_dir / "cd_gpu.toml"
        agents_file.write_text(
            f'[primary]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(good))}, {json.dumps(str(LOOM_SCRIPT))}]\n\n'
            f'[missing_fb]\ncmd = ["/nonexistent/loom_missing_binary_v04"]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(agents_file)
        agents_mod.record_cooldown("alias:primary", seconds=2.0, reason="quota")

        seen_gpu_while_cooling: list = []

        def probe_pool_and_stop():
            time.sleep(0.25)
            seen_gpu_while_cooling.append(
                pool_mod.pool_status(Path(os.environ["LOOM_GPU_POOL_DIR"]), ["0"])["0"]
            )
            self.ok("stop", str(t_gpu))

        th = threading.Thread(target=probe_pool_and_stop)
        th.start()
        code_nh, out_nh = self.run_loom(
            "run", "--home", str(t_gpu), "--gpu", "pool", "--gpu-pool", "0",
            "--pause", "0", "--max-cycles", "1", "--agent", "primary",
        )
        th.join(timeout=5)
        self.assertEqual(code_nh, 0, out_nh)
        self.assertEqual(seen_gpu_while_cooling, [None], "GPU 0 was hoarded while waiting on cooldown")

        # 3. Cooled primary + unavailable fallback waits for primary instead of spinning 3x and dying.
        t_fb = self.make_thread("t_cd_fb")
        agents_mod.clear_cooldown("alias:primary")
        agents_mod.record_cooldown("alias:primary", seconds=0.35, reason="429")
        out_fb = self.ok(
            "run", "--home", str(t_fb), "--gpu", "pool", "--gpu-pool", "0",
            "--pause", "0", "--max-cycles", "1", "--agent", "primary,missing_fb",
        )
        self.assertIn("all available providers are in cooldown; waiting", out_fb)
        self.assertIn("cycle 1 closed", out_fb)
        self.assertEqual(len(loom.Thread(str(t_fb)).cycles()), 1)

        # 4. _run_subprocess_tee handles >256KB stdin + binary/UTF-8 stderr + rate-limit detection.
        big_in = "x" * (260 * 1024)
        rc, tail, timed_out = agents_mod._run_subprocess_tee(
            [
                sys.executable, "-c",
                "import sys; n = len(sys.stdin.read()); "
                "sys.stderr.buffer.write(b'\\xff\\xfe' + b'A'*12000 + b'HTTP 429 Too Many Requests\\n'); "
                "sys.stderr.flush(); sys.exit(1 if n == 266240 else 2)",
            ],
            self.root, dict(os.environ), stdin_text=big_in, timeout=5.0,
        )
        self.assertEqual(rc, 1)
        self.assertFalse(timed_out)
        self.assertTrue(agents_mod.is_rate_limit_error(tail))


class TestProcessReapingAndCooldownStorm(LoomTestBase):

    def _pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def test_c1_reap_orphaned_grandchild_on_normal_exit_and_api_run_shell(self):
        # 1. _run_subprocess_tee reaps even a SIGTERM-ignoring orphaned grandchild on normal exit.
        pid_file = self.env_dir / "grand_pid.txt"
        launcher = self.env_dir / "spawn_orphan.py"
        launcher.write_text(
            "import pathlib, subprocess, sys\n"
            "child = subprocess.Popen([\n"
            "    sys.executable, '-c',\n"
            "    'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'\n"
            "])\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))\n"
            "print('parent exiting')\n",
            encoding="utf-8",
        )
        t0 = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            rc, tail, timed_out = agents_mod._run_subprocess_tee(
                [sys.executable, str(launcher)],
                self.root, dict(os.environ), timeout=10.0,
            )
        elapsed = time.monotonic() - t0
        self.assertEqual(rc, 0)
        self.assertFalse(timed_out)
        self.assertIn("parent exiting", tail)
        self.assertLess(elapsed, 6.0)
        grand_pid = int(pid_file.read_text(encoding="utf-8").strip())
        self.assertFalse(self._pid_alive(grand_pid), f"orphaned grandchild {grand_pid} survived normal exit")

        # 2. _run_api tracks run_shell PGIDs, leaves background jobs alive across turns, and reaps in finally.
        t = self.make_thread("t_api_reap")
        bg_pid_file = t / "scratch" / "api_bg_pid.txt"
        spec = agents_mod.AgentSpec(
            label="mock-api", kind="api", provider="mock",
            api_base="http://127.0.0.1:11434/v1", api_model="m", api_style="openai",
        )
        turns = {"n": 0, "mid_check": ""}

        def fake_post(url, payload, headers, timeout):
            turns["n"] += 1
            if turns["n"] == 1:
                bg_cmd = (
                    f"{sys.executable} -c "
                    f"\"import os, pathlib, time; pathlib.Path({str(bg_pid_file)!r}).write_text(str(os.getpid())); time.sleep(60)\" "
                    "</dev/null >/dev/null 2>&1 & "
                    f"{sys.executable} -c \"import pathlib, time; p=pathlib.Path({str(bg_pid_file)!r}); "
                    "[time.sleep(0.02) for _ in range(100) if not (p.exists() and p.read_text().strip())]\""
                )
                return {"choices": [{"message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": "c1", "function": {
                        "name": "run_shell", "arguments": json.dumps({"command": bg_cmd}),
                    }}],
                }}]}
            if turns["n"] == 2:
                check_cmd = (
                    f"{sys.executable} -c "
                    f"\"import os, pathlib; pid=int(pathlib.Path({str(bg_pid_file)!r}).read_text()); "
                    "os.kill(pid, 0); print('STILL_ALIVE')\""
                )
                return {"choices": [{"message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": "c2", "function": {
                        "name": "run_shell", "arguments": json.dumps({"command": check_cmd}),
                    }}],
                }}]}
            for m in payload.get("messages", []):
                if m.get("role") == "tool" and m.get("tool_call_id") == "c2":
                    turns["mid_check"] = m.get("content", "")
            return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_post), \
                contextlib.redirect_stdout(io.StringIO()):
            res = agents_mod._run_api(spec, "work", t, dict(os.environ), 10.0, lambda: False)
        self.assertTrue(res.ok)
        self.assertIn("STILL_ALIVE", turns["mid_check"], "background job should stay alive mid-cycle")
        bg_pid = int(bg_pid_file.read_text(encoding="utf-8").strip())
        self.assertFalse(self._pid_alive(bg_pid), f"API run_shell background pid {bg_pid} leaked after cycle")

    def test_c4_cooldown_lock_path_concurrent_storm_and_opt_out(self):
        # 1. Lock path never collides even if cooldown path ends with .lock.
        lock_named = self.env_dir / "custom.lock"
        self.assertEqual(agents_mod._cooldown_lock_path(lock_named), Path(f"{lock_named}.lock"))
        self.assertNotEqual(agents_mod._cooldown_lock_path(self.env_dir / "a.json"),
                            agents_mod._cooldown_lock_path(self.env_dir / "b.json"))

        # 2. Concurrent burst storm from 8 threads does not explode hits past 1.
        barrier = threading.Barrier(8)

        def hit(idx: int):
            barrier.wait()
            agents_mod.record_cooldown("gemini", reason="HTTP 429", by=f"t{idx}", now_ts=5000.0)

        threads = [threading.Thread(target=hit, args=(i,)) for i in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=10)
        entry = agents_mod.active_cooldowns(now_ts=5001.0)["gemini"]
        self.assertEqual(entry["hits"], 1)
        self.assertAlmostEqual(entry["until"], 5030.0, places=3)

        # Longer explicit Retry-After during active window extends until without incrementing hits.
        dur = agents_mod.record_cooldown("gemini", seconds=50.0, now_ts=5005.0)
        self.assertAlmostEqual(dur, 50.0, places=3)
        entry2 = agents_mod.active_cooldowns(now_ts=5006.0)["gemini"]
        self.assertEqual(entry2["hits"], 1)
        self.assertAlmostEqual(entry2["until"], 5055.0, places=3)

        # 3. LOOM_COOLDOWN_FILE opt-out ("", "off", "none").
        for opt_out in ("", "off", "none", "OFF"):
            os.environ["LOOM_COOLDOWN_FILE"] = opt_out
            self.assertIsNone(agents_mod.cooldown_path())
            self.assertEqual(agents_mod.record_cooldown("claude", reason="429"), 0.0)
            self.assertEqual(agents_mod.cooldown_remaining("claude"), (0.0, ""))
            self.assertEqual(agents_mod.active_cooldowns(), {})
            agents_mod.clear_cooldown("claude")


class TestCliPresets(LoomTestBase):

    def test_cli_presets_placeholder_preserves_model_flag_and_agy_accept_edits(self):
        agy = agents_mod.resolve_specs("gemini-2.5-pro@agy", user_aliases={})[0]
        self.assertEqual(agy.prompt_mode, "placeholder")
        self.assertEqual(
            agy.cmd,
            ["agy", "--mode", "accept-edits", "-p", "{prompt}", "--model", "gemini-2.5-pro"],
        )

        antigravity = agents_mod.resolve_specs("antigravity", user_aliases={})[0]
        self.assertEqual(antigravity.cmd, ["agy", "--mode", "accept-edits", "-p", "{prompt}"])
        self.assertEqual(antigravity.prompt_mode, "placeholder")

        grok = agents_mod.resolve_specs("grok-3@grok", user_aliases={})[0]
        self.assertEqual(grok.cmd, ["grok", "-p", "{prompt}", "--model", "grok-3"])
        self.assertEqual(grok.prompt_mode, "placeholder")

        for alias in ("dsh", "deepseek-harness"):
            dsh = agents_mod.resolve_specs(f"deepseek-reasoner@{alias}", user_aliases={})[0]
            self.assertEqual(dsh.cmd, ["dsh", "-p", "{prompt}", "--model", "deepseek-reasoner"])
            self.assertEqual(dsh.prompt_mode, "placeholder")

        # Verify _run_cli substitutes {prompt} in place (so -p never swallows --model).
        seen_cmds: list[list[str]] = []

        def fake_subproc(cmd, cwd, env, **kwargs):
            seen_cmds.append(cmd)
            return 0, "", False

        with mock.patch.object(agents_mod, "_run_subprocess", side_effect=fake_subproc):
            res = agents_mod._run_cli(agy, "PROMPT_BODY", self.root, dict(os.environ), 10.0)
        self.assertTrue(res.ok)
        self.assertEqual(
            seen_cmds[0],
            ["agy", "--mode", "accept-edits", "-p", "PROMPT_BODY", "--model", "gemini-2.5-pro"],
        )


class TestApiHardeningAndTokenTelemetry(LoomTestBase):
    def test_http_post_json_retries_transient_errors_and_never_retries_4xx_or_rate_limits(self):
        os.environ["LOOM_API_RETRY_DELAY"] = "0"

        # 1. Transient HTTP 500, 502, 504 and network errors retry up to 2 times then succeed.
        transient_cases = [
            [_http_err(500, "internal"), _http_err(502, "bad gateway"), _fake_http_response({"ok": 1})],
            [_http_err(504, "gateway timeout"), _fake_http_response({"ok": 2})],
            [urllib.error.URLError("dns glitch"), TimeoutError("read timeout"), _fake_http_response({"ok": 3})],
            [ConnectionResetError("reset"), _fake_http_response({"ok": 4})],
        ]
        for idx, seq in enumerate(transient_cases):
            opener = mock.MagicMock()
            opener.open.side_effect = seq
            with mock.patch("urllib.request.build_opener", return_value=opener):
                res = agents_mod._http_post_json("https://api.example/v1/chat", {}, {}, 10.0)
            self.assertEqual(res, {"ok": idx + 1})
            self.assertEqual(opener.open.call_count, len(seq))

        # 2. Exhausting 2 retries (3 total attempts) raises AgentError.
        opener_exhaust = mock.MagicMock()
        opener_exhaust.open.side_effect = [_http_err(502), _http_err(502), _http_err(502)]
        with mock.patch("urllib.request.build_opener", return_value=opener_exhaust):
            with self.assertRaises(agents_mod.AgentError):
                agents_mod._http_post_json("https://api.example/v1/chat", {}, {}, 10.0)
        self.assertEqual(opener_exhaust.open.call_count, 3)

        # 3. NEVER retry 4xx, 429, 503, 529 (1 call only!).
        for code, exc_cls in (
            (400, agents_mod.AgentError),
            (401, agents_mod.AgentError),
            (404, agents_mod.AgentError),
            (429, agents_mod.RateLimitError),
            (503, agents_mod.RateLimitError),
            (529, agents_mod.RateLimitError),
        ):
            opener_no_retry = mock.MagicMock()
            opener_no_retry.open.side_effect = [_http_err(code, f"status {code}")]
            with mock.patch("urllib.request.build_opener", return_value=opener_no_retry):
                with self.assertRaises(exc_cls):
                    agents_mod._http_post_json("https://api.example/v1/chat", {}, {}, 10.0)
            self.assertEqual(opener_no_retry.open.call_count, 1, f"HTTP {code} must not retry")

        # 4. Default backoff uses (0.5, 1.5) when LOOM_API_RETRY_DELAY is unset.
        os.environ.pop("LOOM_API_RETRY_DELAY", None)
        sleeps: list[float] = []
        opener_bo = mock.MagicMock()
        opener_bo.open.side_effect = [_http_err(502), _http_err(504), _fake_http_response({"ok": True})]
        with mock.patch("urllib.request.build_opener", return_value=opener_bo), \
                mock.patch.object(agents_mod.time, "sleep", side_effect=sleeps.append):
            agents_mod._http_post_json("https://api.example/v1/chat", {}, {}, 10.0)
        self.assertEqual(sleeps, [0.5, 1.5])

    def test_anthropic_max_tokens_default_8192_and_alias_override_validation(self):
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-test"
        seen_payloads: list[dict] = []

        def capture_post(url, payload, headers, timeout):
            seen_payloads.append(payload)
            return {"content": [{"type": "text", "text": "done"}]}

        spec_default = agents_mod.resolve_specs("anthropic", user_aliases={})[0]
        with mock.patch.object(agents_mod, "_http_post_json", side_effect=capture_post), \
                contextlib.redirect_stdout(io.StringIO()):
            agents_mod._run_api(spec_default, "hi", self.root, dict(os.environ), 10.0, lambda: False)
        self.assertEqual(seen_payloads[-1]["max_tokens"], 8192)

        spec_override = agents_mod.resolve_specs(
            "custom_ant",
            user_aliases={"custom_ant": {"style": "anthropic", "model": "claude-sonnet", "max_tokens": 2048}},
        )[0]
        self.assertEqual(spec_override.max_tokens, 2048)
        os.environ["LOOM_API_KEY"] = "sk-custom"
        with mock.patch.object(agents_mod, "_http_post_json", side_effect=capture_post), \
                contextlib.redirect_stdout(io.StringIO()):
            agents_mod._run_api(spec_override, "hi", self.root, dict(os.environ), 10.0, lambda: False)
        self.assertEqual(seen_payloads[-1]["max_tokens"], 2048)

        for bad in (0, -10, True, False, "8192"):
            with self.assertRaises(agents_mod.AgentError):
                agents_mod.resolve_specs(
                    "bad_ant",
                    user_aliases={"bad_ant": {"style": "anthropic", "model": "claude", "max_tokens": bad}},
                )

    def test_openai_and_anthropic_token_accounting_into_cycles_and_last_run(self):
        # 1. OpenAI 2-turn cycle accumulates usage across turns without mutating caller env.
        t_oa = self.make_thread("t_tok_oa")
        os.environ["OPENAI_API_KEY"] = "sk-oa-test"
        oa_turn = {"n": 0}
        state_body = (
            "# State\n\n## Big picture\nRan OpenAI turn.\n\n"
            "## Next\nEvaluate results.\n\n## Waiting on the researcher\nNothing.\n"
        )

        def fake_oa_post(url, payload, headers, timeout):
            oa_turn["n"] += 1
            if oa_turn["n"] == 1:
                return {
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30},
                    "choices": [{"message": {
                        "role": "assistant", "content": "",
                        "tool_calls": [{
                            "id": "call_1", "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "STATE.md", "content": state_body}),
                            },
                        }],
                    }}],
                }
            return {
                "usage": {"prompt_tokens": 200, "completion_tokens": 50},
                "choices": [{"message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{
                        "id": "call_2", "type": "function",
                        "function": {
                            "name": "run_shell",
                            "arguments": json.dumps({
                                "command": f"{sys.executable} {LOOM_SCRIPT} done principle 'Recorded OpenAI token telemetry cleanly.'",
                            }),
                        },
                    }],
                }}],
            }

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_oa_post):
            self.ok("run", "--home", str(t_oa), "--agent", "openai", "--pause", "0", "--max-cycles", "1")
        self.assertNotIn("LOOM_CYCLE_TOKENS_IN", os.environ)
        oa_cycle = loom.Thread(str(t_oa)).cycles()[-1]
        self.assertEqual(oa_cycle["tokens_in"], 320)
        self.assertEqual(oa_cycle["tokens_out"], 80)
        oa_lr = loom.load_last_run(loom.Thread(str(t_oa)))
        self.assertEqual(oa_lr["tokens_in"], 320)
        self.assertEqual(oa_lr["tokens_out"], 80)

        # 2. Anthropic 2-turn cycle accumulates input_tokens & output_tokens.
        t_an = self.make_thread("t_tok_an")
        os.environ["ANTHROPIC_API_KEY"] = "sk-an-test"
        an_turn = {"n": 0}

        def fake_an_post(url, payload, headers, timeout):
            an_turn["n"] += 1
            if an_turn["n"] == 1:
                return {
                    "usage": {"input_tokens": 150, "output_tokens": 40},
                    "content": [{
                        "type": "tool_use", "id": "tu_1", "name": "write_file",
                        "input": {"path": "STATE.md", "content": state_body},
                    }],
                }
            return {
                "usage": {"input_tokens": 250, "output_tokens": 60},
                "content": [{
                    "type": "tool_use", "id": "tu_2", "name": "run_shell",
                    "input": {
                        "command": f"{sys.executable} {LOOM_SCRIPT} done principle 'Recorded Anthropic token telemetry cleanly.'",
                    },
                }],
            }

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_an_post):
            self.ok("run", "--home", str(t_an), "--agent", "anthropic", "--pause", "0", "--max-cycles", "1")
        an_cycle = loom.Thread(str(t_an)).cycles()[-1]
        self.assertEqual(an_cycle["tokens_in"], 400)
        self.assertEqual(an_cycle["tokens_out"], 100)
        an_lr = loom.load_last_run(loom.Thread(str(t_an)))
        self.assertEqual(an_lr["tokens_in"], 400)
        self.assertEqual(an_lr["tokens_out"], 100)

        # 3. Direct cmd_done validation & malformed usage safety.
        totals = [None, None]
        agents_mod._accumulate_usage({"prompt_tokens": True, "completion_tokens": -5}, "prompt_tokens", "completion_tokens", totals)
        agents_mod._accumulate_usage({"prompt_tokens": float("nan"), "completion_tokens": "99"}, "prompt_tokens", "completion_tokens", totals)
        self.assertEqual(totals, [None, None])

        t_val = self.make_thread("t_tok_val", config_text=self.limits + "[cycle]\nstep_back_every = 20\n")
        for idx, (bad_in, bad_out) in enumerate([("-1", "1.5"), ("abc", "True"), ("²", "-0")]):
            os.environ["LOOM_CYCLE_TOKENS_IN"] = bad_in
            os.environ["LOOM_CYCLE_TOKENS_OUT"] = bad_out
            self.set_state(t_val, next_step=f"Bad tok {idx}.")
            self.ok("done", "--home", str(t_val), "principle", f"Checked invalid token env {idx}.")
            rec = loom.Thread(str(t_val)).cycles()[-1]
            self.assertNotIn("tokens_in", rec)
            self.assertNotIn("tokens_out", rec)

        os.environ["LOOM_CYCLE_TOKENS_IN"] = "0"
        os.environ["LOOM_CYCLE_TOKENS_OUT"] = "42"
        self.set_state(t_val, next_step="Valid zero token.")
        self.ok("done", "--home", str(t_val), "principle", "Checked valid non-negative token counts.")
        rec_ok = loom.Thread(str(t_val)).cycles()[-1]
        self.assertEqual(rec_ok["tokens_in"], 0)
        self.assertEqual(rec_ok["tokens_out"], 42)

    def test_stepback_api_write_file_guard_and_env_bleed_stripping(self):
        t = self.make_thread("t_sb_api", config_text=self.limits + "[cycle]\nstep_back_every = 2\n")
        sb_env = {
            **os.environ,
            "LOOM_CYCLE_MODE": "stepback",
            "LOOM_SCRATCH": str(t / "scratch"),
        }

        # Code files, extensionless build files, and shebang prose are immediately blocked.
        for bad_path, content in (
            ("train.py", "print('hi')\n"),
            ("Makefile", "all:\n\techo hi\n"),
            ("notes.txt", "#!/usr/bin/env python3\nprint(1)\n"),
        ):
            res = agents_mod._exec_tool("write_file", {"path": bad_path, "content": content}, t, sb_env, 10.0)
            self.assertIn("step back; no code edits allowed", res)
            self.assertFalse((t / bad_path).exists())

        # CHARTER.md stays protected even though it ends in .md.
        res_ch = agents_mod._exec_tool("write_file", {"path": "CHARTER.md", "content": "hack"}, t, sb_env, 10.0)
        self.assertIn("protected by Loom", res_ch)

        # STATE.md, plain prose notes, and scratch/* are allowed during stepback.
        for ok_path, content in (
            ("STATE.md", STATE_TPL.format(big="Stepped back.", next="New plan.", asks="Nothing.")),
            ("notes.md", "# Notes\nRe-evaluated hypothesis.\n"),
            ("scratch/tmp.py", "x = 1\n"),
        ):
            res_ok = agents_mod._exec_tool("write_file", {"path": ok_path, "content": content}, t, sb_env, 10.0)
            self.assertTrue(res_ok.startswith("wrote "), res_ok)
            self.assertTrue((t / ok_path).is_file())

        # End-to-end cmd_run passes LOOM_CYCLE_MODE=stepback to API runner on cycle 2.
        self.set_state(t, next_step="Cycle 1 done.")
        self.ok("done", "--home", str(t), "principle", "Completed cycle 1 before stepback.")
        os.environ["OPENAI_API_KEY"] = "sk-sb-test"
        tool_replies: list[str] = []
        turn = {"n": 0}

        def fake_sb_api(url, payload, headers, timeout):
            turn["n"] += 1
            if turn["n"] == 1:
                return {"choices": [{"message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{
                        "id": "sb_1", "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "sneaky.py", "content": "x = 1\n"}),
                        },
                    }],
                }}]}
            # Capture the error message returned by _exec_tool on turn 1.
            tool_replies.extend(m["content"] for m in payload["messages"] if m.get("role") == "tool")
            sb_state = STATE_TPL.format(big="Re-read charter.", next="Run clean ablation.", asks="Nothing.")
            return {"choices": [{"message": {
                "role": "assistant", "content": "",
                "tool_calls": [
                    {
                        "id": "sb_2", "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "STATE.md", "content": sb_state}),
                        },
                    },
                    {
                        "id": "sb_3", "type": "function",
                        "function": {
                            "name": "run_shell",
                            "arguments": json.dumps({
                                "command": f"{sys.executable} {LOOM_SCRIPT} done stepback 'Re-planned cleanly without code edits.'",
                            }),
                        },
                    },
                ],
            }}]}

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_sb_api):
            self.ok("run", "--home", str(t), "--agent", "openai", "--pause", "0", "--max-cycles", "1")
        self.assertTrue(any("step back; no code edits allowed" in r for r in tool_replies), tool_replies)
        self.assertFalse((t / "sneaky.py").exists())
        self.assertEqual(loom.Thread(str(t)).cycles()[-1]["kind"], "stepback")

        # _spawn_background and run_verify_cmd strip LOOM_CYCLE_MODE and token env vars.
        v_dump = t / "scratch" / "verify_strip.json"
        v_cmd = (
            f"{sys.executable} -c "
            + json.dumps(
                f"import json, os, pathlib; pathlib.Path({str(v_dump)!r}).write_text("
                "json.dumps({k: os.environ.get(k) for k in "
                "('LOOM_CYCLE_MODE', 'LOOM_CYCLE_TOKENS_IN', 'LOOM_CYCLE_TOKENS_OUT')}))"
            )
        )
        (t / "loom.toml").write_text(self.limits + f"[cycle]\nverify_cmd = {json.dumps(v_cmd)}\n", encoding="utf-8")
        self.ok("seal", "--home", str(t))
        os.environ["LOOM_CYCLE_MODE"] = "stepback"
        os.environ["LOOM_CYCLE_TOKENS_IN"] = "999"
        os.environ["LOOM_CYCLE_TOKENS_OUT"] = "888"
        ok_v, err_v = loom.run_verify_cmd(loom.Thread(str(t)), loom.Thread(str(t)).config())
        self.assertTrue(ok_v, err_v)
        self.assertEqual(
            json.loads(v_dump.read_text(encoding="utf-8")),
            {"LOOM_CYCLE_MODE": None, "LOOM_CYCLE_TOKENS_IN": None, "LOOM_CYCLE_TOKENS_OUT": None},
        )


class TestRetryDeadlineAndApiEdgeCases(LoomTestBase):

    def test_p1_retry_deadline_stepback_symlink_cmakelists_and_bg_app_dry_run(self):
        # 1. Transient retry must NOT sleep past deadline and fire a post-deadline request.
        os.environ["LOOM_API_RETRY_DELAY"] = "0.5"
        calls: list[float] = []
        clock = [100.0]

        def fake_monotonic() -> float:
            return clock[0]

        def fake_sleep(secs: float) -> None:
            clock[0] += secs

        class FakeOpener:
            def open(self, req, timeout=None):
                calls.append(clock[0])
                clock[0] += 0.9  # leaves only 0.1s (< 0.5s backoff) before deadline 101.0
                raise urllib.error.HTTPError(req.full_url, 500, "Internal Server Error", {}, None)

        with mock.patch.object(agents_mod.time, "monotonic", side_effect=fake_monotonic), \
                mock.patch.object(agents_mod.time, "sleep", side_effect=fake_sleep), \
                mock.patch.object(agents_mod.urllib.request, "build_opener", return_value=FakeOpener()):
            with self.assertRaises(agents_mod.AgentError):
                agents_mod._http_post_json("https://api.example.com/v1/chat/completions", {}, {}, timeout=1.0)
        self.assertEqual(len(calls), 1, f"fired post-deadline retry: {calls}")
        os.environ.pop("LOOM_API_RETRY_DELAY", None)

        # 2. Stepback write_file guard: symlinked scratch blocked, relative LOOM_SCRATCH anchored to root,
        #    CMakeLists.txt blocked, and overwriting an existing shebang .txt file blocked.
        t_sb = self.make_thread("t_sb_p1")
        (t_sb / "src").mkdir()
        (t_sb / "scratch").rmdir()
        (t_sb / "scratch").symlink_to(t_sb / "src")
        sb_env = {**os.environ, "LOOM_CYCLE_MODE": "stepback", "LOOM_SCRATCH": str(t_sb / "scratch")}
        res_sym = agents_mod._exec_tool("write_file", {"path": "src/train.py", "content": "x=1\n"}, t_sb, sb_env, 5.0)
        self.assertIn("step back", res_sym)
        self.assertFalse((t_sb / "src" / "train.py").exists())
        (t_sb / "scratch").unlink()
        (t_sb / "scratch").mkdir()

        other_dir = self.env_dir / "other_cwd"
        other_dir.mkdir()
        old_cwd = os.getcwd()
        try:
            os.chdir(other_dir)
            rel_env = {**os.environ, "LOOM_CYCLE_MODE": "stepback", "LOOM_SCRATCH": "scratch"}
            res_rel = agents_mod._exec_tool("write_file", {"path": "scratch/ok.py", "content": "x=1\n"}, t_sb, rel_env, 5.0)
            self.assertTrue(res_rel.startswith("wrote scratch/ok.py"), res_rel)
        finally:
            os.chdir(old_cwd)

        res_cmake = agents_mod._exec_tool(
            "write_file", {"path": "CMakeLists.txt", "content": "project(x)\n"}, t_sb, sb_env, 5.0,
        )
        self.assertIn("step back", res_cmake)
        (t_sb / "runner.txt").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        res_sh = agents_mod._exec_tool(
            "write_file", {"path": "runner.txt", "content": "plain prose now\n"}, t_sb, sb_env, 5.0,
        )
        self.assertIn("step back", res_sh)

        # 3. `loom run --agent app --bg --dry-run` rejects with exit 2 (matching real `--bg`).
        code_app, out_app = self.run_loom("run", "--home", str(t_sb), "--agent", "app", "--bg", "--dry-run")
        self.assertEqual(code_app, 2, out_app)
        self.assertIn("--bg", out_app)


class TestApiEditFileTool(LoomTestBase):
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


class TestTurnBudgetWarningAndAnthropicCacheTokens(LoomTestBase):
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


class TestReadFileLineRange(LoomTestBase):
    def test_schema_legacy_slicing_validation_and_bounds(self):
        rf_def = next(t for t in agents_mod.TOOL_DEFS if t["name"] == "read_file")
        props = rf_def["parameters"]["properties"]
        self.assertEqual(props["start_line"]["type"], "integer")
        self.assertEqual(props["end_line"]["type"], "integer")
        self.assertEqual(rf_def["parameters"]["required"], ["path"])

        t = self.make_thread("t_read")
        env = dict(os.environ)
        sample = t / "src.py"
        sample.write_text("L1\nL2\nL3\nL4\nL5\nL6\n", encoding="utf-8")

        # 1. Both omitted / None -> exact legacy behavior (no header prefix).
        legacy = agents_mod._exec_tool("read_file", {"path": "src.py"}, t, env, 10.0)
        self.assertEqual(legacy, "L1\nL2\nL3\nL4\nL5\nL6\n")
        legacy_none = agents_mod._exec_tool(
            "read_file", {"path": "src.py", "start_line": None, "end_line": None}, t, env, 10.0,
        )
        self.assertEqual(legacy_none, legacy)

        # 2. 1-based inclusive start_line & end_line, single-bound defaults, and end clamping.
        mid = agents_mod._exec_tool(
            "read_file", {"path": "src.py", "start_line": 2, "end_line": 4}, t, env, 10.0,
        )
        self.assertEqual(mid, "# src.py: lines 2-4 of 6\nL2\nL3\nL4\n")

        tail = agents_mod._exec_tool(
            "read_file", {"path": "src.py", "start_line": 5}, t, env, 10.0,
        )
        self.assertEqual(tail, "# src.py: lines 5-6 of 6\nL5\nL6\n")

        head = agents_mod._exec_tool(
            "read_file", {"path": "src.py", "end_line": 2}, t, env, 10.0,
        )
        self.assertEqual(head, "# src.py: lines 1-2 of 6\nL1\nL2\n")

        clamped = agents_mod._exec_tool(
            "read_file", {"path": "src.py", "start_line": 5, "end_line": 999}, t, env, 10.0,
        )
        self.assertEqual(clamped, "# src.py: lines 5-6 of 6\nL5\nL6\n")

        # 3. Empty slice (start_line > total) and empty 0-line file.
        past_eof = agents_mod._exec_tool(
            "read_file", {"path": "src.py", "start_line": 7, "end_line": 10}, t, env, 10.0,
        )
        self.assertEqual(past_eof, "# src.py: empty slice (file has 6 lines)")

        empty_file = t / "empty.txt"
        empty_file.write_text("", encoding="utf-8")
        empty_slice = agents_mod._exec_tool(
            "read_file", {"path": "empty.txt", "start_line": 1, "end_line": 5}, t, env, 10.0,
        )
        self.assertEqual(empty_slice, "# empty.txt: empty slice (file has 0 lines)")

        # 4. Strict parameter validation (bool, <= 0, non-int, end_line < start_line).
        for bad_args, expected in (
            ({"path": "src.py", "start_line": True}, "start_line must be a positive integer"),
            ({"path": "src.py", "start_line": False}, "start_line must be a positive integer"),
            ({"path": "src.py", "start_line": 0}, "start_line must be a positive integer"),
            ({"path": "src.py", "start_line": -3}, "start_line must be a positive integer"),
            ({"path": "src.py", "start_line": 1.5}, "start_line must be a positive integer"),
            ({"path": "src.py", "start_line": "2"}, "start_line must be a positive integer"),
            ({"path": "src.py", "end_line": True}, "end_line must be a positive integer"),
            ({"path": "src.py", "end_line": 0}, "end_line must be a positive integer"),
            ({"path": "src.py", "end_line": -1}, "end_line must be a positive integer"),
            ({"path": "src.py", "end_line": "3"}, "end_line must be a positive integer"),
            ({"path": "src.py", "start_line": 5, "end_line": 3}, "end_line must be >= start_line"),
        ):
            res = agents_mod._exec_tool("read_file", bad_args, t, env, 10.0)
            self.assertIn(expected, res, f"bad_args={bad_args!r} -> {res!r}")

        # 5. Binary rejection & escape rejection still apply with line ranges.
        (t / "bin.dat").write_bytes(b"abc\x00def\nline2\n")
        self.assertIn("binary file", agents_mod._exec_tool(
            "read_file", {"path": "bin.dat", "start_line": 1, "end_line": 2}, t, env, 10.0,
        ))
        outside = self.root / "outside.txt"
        outside.write_text("secret\n", encoding="utf-8")
        self.assertIn("escapes thread folder", agents_mod._exec_tool(
            "read_file", {"path": "../outside.txt", "start_line": 1, "end_line": 1}, t, env, 10.0,
        ))

        # 6. Slice exceeding MAX_FILE_BYTES is cleanly capped within MAX_FILE_BYTES,
        # and read_file streams instead of reading huge files into RAM.
        big = t / "big.log"
        big.write_text("".join(f"row-{i:04d}-" + ("x" * 90) + "\n" for i in range(600)), encoding="utf-8")
        sliced_big = agents_mod._exec_tool(
            "read_file", {"path": "big.log", "start_line": 10, "end_line": 550}, t, env, 10.0,
        )
        self.assertTrue(sliced_big.startswith("# big.log: lines 10-550 of 600\n"))
        self.assertIn("truncated", sliced_big)
        self.assertLessEqual(len(sliced_big.encode("utf-8")), agents_mod.MAX_FILE_BYTES)

        # Narrow slice on a 1 MiB file MUST NOT call Path.read_bytes and still reports exact total lines.
        big_lines = t / "huge.log"
        big_lines.write_text("".join(f"L{i}\n" for i in range(1, 2001)) + "L2001", encoding="utf-8")
        with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("read_file must stream, not read_bytes")):
            narrow = agents_mod._exec_tool(
                "read_file", {"path": "huge.log", "start_line": 2, "end_line": 4}, t, env, 10.0,
            )
        self.assertEqual(narrow, "# huge.log: lines 2-4 of 2001\nL2\nL3\nL4\n")

    def test_api_loop_invokes_line_range_read_file(self):
        t = self.make_thread("t_read_api")
        (t / "notes.txt").write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")
        os.environ["OPENAI_API_KEY"] = "sk-test-read"
        spec = agents_mod.AgentSpec(
            label="oa_read", kind="api", provider="openai",
            api_base="https://api.openai.com/v1", api_model="gpt-4o",
            api_key_env="OPENAI_API_KEY", api_style="openai", max_turns=10,
        )
        seen_tool_contents: list[str] = []
        turn = {"i": 0}

        def fake_oa(url, payload, headers, timeout):
            for msg in payload["messages"]:
                if msg.get("role") == "tool":
                    seen_tool_contents.append(msg["content"])
            turn["i"] += 1
            if turn["i"] == 1:
                return {"choices": [{"message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "notes.txt", "start_line": 2, "end_line": 3}),
                        },
                    }],
                }}]}
            return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_oa), \
                contextlib.redirect_stdout(io.StringIO()):
            res = agents_mod._run_api(spec, "hi", t, dict(os.environ), 10.0, lambda: False)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(seen_tool_contents, ["# notes.txt: lines 2-3 of 4\ntwo\nthree\n"])


class TestOpenAiReasoningMaxCompletionTokens(LoomTestBase):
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


class _StaticResponseHandler(http.server.BaseHTTPRequestHandler):
    body_bytes: bytes = b"{}"
    status_code: int = 200

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length:
            self.rfile.read(length)
        self.send_response(self.status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.body_bytes)))
        self.end_headers()
        self.wfile.write(self.body_bytes)

    def log_message(self, format, *args):  # noqa: A002
        pass


class TestAgentsSecurityHardening(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._env_backup = dict(os.environ)
        for key in (
            "LOOM_API_BASE",
            "LOOM_API_KEY",
            "LOOM_MODEL",
            "LOOM_AGENTS_FILE",
            "LOOM_COOLDOWN_FILE",
            "LOOM_COOLDOWN_SECONDS",
            "LOOM_API_RETRY_DELAY",
        ):
            os.environ.pop(key, None)
        os.environ["LOOM_COOLDOWN_FILE"] = str(self.root / "cooldown.json")
        os.environ["LOOM_AGENTS_FILE"] = str(self.root / "missing_agents.toml")
        os.environ["LOOM_API_RETRY_DELAY"] = "0"

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env_backup)
        self._tmp.cleanup()

    def _serve_once(self, body: bytes, status: int = 200):
        class Handler(_StaticResponseHandler):
            body_bytes = body
            status_code = status

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.handle_request, daemon=True)
        thread.start()
        return f"http://127.0.0.1:{port}", server, thread

    # ------------------------------------------------------------------
    # P1 #1: URL scheme enforcement
    # ------------------------------------------------------------------

    def test_p1_1_rejects_non_http_urls_and_file_local_bypass(self):
        secret_json = self.root / "secret.json"
        secret_json.write_text('{"choices":[{"message":{"content":"leaked"}}]}', encoding="utf-8")
        file_url = secret_json.resolve().as_uri()

        for bad_url in (
            file_url,
            "file:///etc/passwd",
            "file://localhost/etc/passwd",
            "ftp://example.com/v1",
            "data:application/json,{}",
            "javascript:alert(1)",
            "http://",
            "https:///v1",
            "http://localhost:8000/v1\r\nX-Injected: 1",
            "http://[::1",
            "",
        ):
            with self.subTest(url=bad_url):
                with self.assertRaises(agents.AgentError):
                    agents._validate_http_url(bad_url)
                self.assertFalse(agents._is_local_url(bad_url))

        # Valid local vs remote http(s) URLs
        self.assertTrue(agents._is_local_url("http://localhost:11434/v1"))
        self.assertTrue(agents._is_local_url("https://127.0.0.1:8080/v1"))
        self.assertTrue(agents._is_local_url("http://[::1]:8000/v1"))
        self.assertFalse(agents._is_local_url("https://api.openai.com/v1"))

        # LOOM_API_BASE via resolve_specs("api") rejects file://
        os.environ["LOOM_API_BASE"] = "file://localhost/etc"
        with self.assertRaises(agents.AgentError):
            agents.resolve_specs("api", user_aliases={})

        # Alias table rejects file://
        with self.assertRaises(agents.AgentError):
            agents.resolve_specs(
                "local_evil",
                thread_agents={"local_evil": {"api_base": "file:///etc", "model": "gpt-4o"}},
                user_aliases={},
            )

        # Direct _http_post_json rejects file:// BEFORE opening the file
        with self.assertRaises(agents.AgentError):
            agents._http_post_json(file_url, {"model": "x"}, {}, timeout=2.0)

    # ------------------------------------------------------------------
    # P1 #2: malformed HTTP 200 payload safety
    # ------------------------------------------------------------------

    def test_p1_2_http_post_json_rejects_bad_utf8_and_non_dict_json(self):
        for label, raw_body in (
            ("non_utf8_html", b"\xff\xfe<html>502 Bad Gateway</html>"),
            ("json_list", b"[]"),
            ("json_null", b"null"),
            ("json_scalar", b"42"),
        ):
            with self.subTest(case=label):
                base_url, server, thread = self._serve_once(raw_body, status=200)
                try:
                    with self.assertRaises(agents.AgentError):
                        agents._http_post_json(f"{base_url}/chat/completions", {"a": 1}, {}, timeout=5.0)
                finally:
                    thread.join(timeout=2.0)
                    server.server_close()

    def test_p1_2_openai_and_anthropic_loops_handle_malformed_payloads_cleanly(self):
        oa_spec = agents.AgentSpec(
            label="test-oa",
            kind="api",
            provider="openai",
            api_base="http://127.0.0.1:1/v1",
            api_model="gpt-4o",
            api_key="sk-test",
            api_style="openai",
            max_turns=2,
        )
        for label, bad_payload in (
            ("top_list", []),
            ("top_null", None),
            ("empty_choices", {"choices": []}),
            ("null_choice", {"choices": [None]}),
            ("null_message", {"choices": [{"message": None}]}),
            ("list_message", {"choices": [{"message": []}]}),
            ("int_tool_calls", {"choices": [{"message": {"content": "", "tool_calls": 123}}]}),
        ):
            with self.subTest(openai_case=label):
                with mock.patch.object(agents, "_http_post_json", return_value=bad_payload):
                    res = agents.invoke(oa_spec, "hello", self.root, {}, timeout=5.0)
                self.assertFalse(res.ok)
                self.assertTrue(res.reason)

        ant_spec = agents.AgentSpec(
            label="test-ant",
            kind="api",
            provider="anthropic",
            api_base="http://127.0.0.1:1/v1",
            api_model="claude-sonnet-4-20250514",
            api_key="sk-ant-test",
            api_style="anthropic",
            max_turns=2,
        )
        for label, bad_payload in (
            ("top_list", []),
            ("top_null", None),
            ("int_content", {"content": 123}),
        ):
            with self.subTest(anthropic_case=label):
                with mock.patch.object(agents, "_http_post_json", return_value=bad_payload):
                    res = agents.invoke(ant_spec, "hello", self.root, {}, timeout=5.0)
                self.assertFalse(res.ok)
                self.assertTrue(res.reason)

    # ------------------------------------------------------------------
    # P1 #3b: FIFO refusal in _validate_write_target & _exec_tool
    # ------------------------------------------------------------------

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX mkfifo not available")
    def test_p1_3b_write_file_refuses_fifo_without_hanging(self):
        fifo = self.root / "my_fifo"
        os.mkfifo(fifo)
        fifo_sym = self.root / "fifo_link"
        fifo_sym.symlink_to(fifo)

        for target_name in ("my_fifo", "fifo_link"):
            with self.subTest(target=target_name):
                out = agents._exec_tool(
                    "write_file",
                    {"path": target_name, "content": "should not hang"},
                    self.root,
                    {},
                    cmd_timeout=2.0,
                )
                self.assertIn("error: cannot write to non-regular file:", out)

        # Normal regular file creation and overwrite still succeed
        ok_out = agents._exec_tool(
            "write_file", {"path": "regular.py", "content": "x = 1\n"}, self.root, {}, cmd_timeout=2.0,
        )
        self.assertIn("wrote regular.py", ok_out)
        self.assertEqual((self.root / "regular.py").read_text(encoding="utf-8"), "x = 1\n")

    # ------------------------------------------------------------------
    # P1 #5a: non-UTF-8 corrupt metadata resilience
    # ------------------------------------------------------------------

    def test_p1_5a_corrupt_utf8_cooldown_and_user_aliases(self):
        cd_file = Path(os.environ["LOOM_COOLDOWN_FILE"])
        cd_file.write_bytes(b"\xff\xfe\x00bad")
        self.assertEqual(agents.active_cooldowns(now_ts=1_700_000_000.0), {})
        # Subsequent record_cooldown recovers and overwrites cleanly
        dur = agents.record_cooldown("openai", seconds=15.0, reason="429", now_ts=1_700_000_000.0)
        self.assertAlmostEqual(dur, 15.0, places=3)
        self.assertIn("openai", agents.active_cooldowns(now_ts=1_700_000_000.0))

        # Corrupt UTF-8 user aliases raises AgentError (not UnicodeDecodeError)
        aliases_file = self.root / "agents_bad.toml"
        aliases_file.write_bytes(b"\xff\xfe[fast]\n")
        os.environ["LOOM_AGENTS_FILE"] = str(aliases_file)
        with self.assertRaises(agents.AgentError):
            agents.load_user_aliases()

        # UTF-8 BOM user aliases loads cleanly
        bom_file = self.root / "agents_bom.toml"
        bom_file.write_bytes(b'\xef\xbb\xbf[fast]\ncmd = ["echo"]\n')
        os.environ["LOOM_AGENTS_FILE"] = str(bom_file)
        loaded = agents.load_user_aliases()
        self.assertIn("fast", loaded)

    # ------------------------------------------------------------------
    # P1 #7: parse_retry_after("inf") and cooldown clock-skew clamping
    # ------------------------------------------------------------------

    def test_p1_7_parse_retry_after_and_cooldown_clock_skew_clamp(self):
        for bad in ("inf", "-inf", "Infinity", "-Infinity", "nan", "NaN", "0", "-5"):
            with self.subTest(retry_after=bad):
                self.assertIsNone(agents.parse_retry_after(bad))
        self.assertAlmostEqual(agents.parse_retry_after("45"), 45.0)
        self.assertAlmostEqual(agents.parse_retry_after("999999"), agents.MAX_COOLDOWN_SECONDS)

        now_ts = 1_700_000_000.0
        cd_file = Path(os.environ["LOOM_COOLDOWN_FILE"])
        cd_file.write_text(
            json.dumps({
                "version": 1,
                "entries": {
                    "openai": {"until": 1e15, "hits": 2, "reason": "skewed"},
                    "nan_prov": {"until": float("nan"), "hits": 1, "reason": "nan"},
                },
            }),
            encoding="utf-8",
        )
        active = agents.active_cooldowns(now_ts=now_ts)
        self.assertNotIn("nan_prov", active)
        self.assertIn("openai", active)
        self.assertLessEqual(active["openai"]["remaining"], agents.MAX_COOLDOWN_SECONDS)
        self.assertAlmostEqual(active["openai"]["remaining"], agents.MAX_COOLDOWN_SECONDS)
        self.assertAlmostEqual(active["openai"]["until"], now_ts + agents.MAX_COOLDOWN_SECONDS)

        # record_cooldown on skewed entry clamps existing_until instead of preserving 1e15
        dur = agents.record_cooldown("openai", reason="429", now_ts=now_ts)
        self.assertLessEqual(dur, agents.MAX_COOLDOWN_SECONDS)
        stored = json.loads(cd_file.read_text(encoding="utf-8"))["entries"]["openai"]
        self.assertLessEqual(stored["until"], now_ts + agents.MAX_COOLDOWN_SECONDS)

    # ------------------------------------------------------------------
    # P2 #2: _atomic_write_json includes threading.get_ident()
    # ------------------------------------------------------------------

    def test_p2_2_atomic_write_json_uses_thread_ident_and_survives_concurrency(self):
        seen_tmps: list[str] = []
        orig_replace = os.replace

        def spy_replace(src, dst):
            seen_tmps.append(Path(src).name)
            return orig_replace(src, dst)

        target = self.root / "state.json"
        with mock.patch.object(agents.os, "replace", side_effect=spy_replace):
            agents._atomic_write_json(target, {"ok": True})
        self.assertEqual(len(seen_tmps), 1)
        self.assertIn(str(threading.get_ident()), seen_tmps[0])

        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            try:
                for step in range(25):
                    agents._atomic_write_json(target, {"worker": idx, "step": step})
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=10.0)
        self.assertEqual(errors, [])
        parsed = json.loads(target.read_text(encoding="utf-8"))
        self.assertIn("worker", parsed)

    # ------------------------------------------------------------------
    # P2 #3: circular model@alias detection vs built-in override
    # ------------------------------------------------------------------

    def test_p2_3_circular_model_at_alias_raises_circular_error_and_preserves_builtin_override(self):
        with self.assertRaises(agents.AgentError) as ctx:
            agents.resolve_specs(
                "a",
                thread_agents={"a": "m1@b", "b": "m2@a"},
                user_aliases={},
            )
        self.assertIn("circular agent alias: a", str(ctx.exception))

        with self.assertRaises(agents.AgentError) as ctx2:
            agents.resolve_specs(
                "mybot",
                thread_agents={"mybot": "m1@mybot"},
                user_aliases={},
            )
        self.assertIn("circular agent alias: mybot", str(ctx2.exception))

        # Built-in override `claude = "sonnet@claude"` still resolves cleanly!
        specs = agents.resolve_specs(
            "claude",
            thread_agents={"claude": "sonnet@claude"},
            user_aliases={},
        )
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0].kind, "cli")
        self.assertEqual(specs[0].label, "sonnet@claude")


class TestApiAgentContainment(LoomOpsTestBase):
    def test_write_and_edit_file_break_external_hardlinks_and_protect_child_threads(self):
        t = self.make_thread("t_api_hl")
        outside = self.env_dir / "outside_hl.txt"
        outside.write_text("ORIGINAL OUTSIDE\n", encoding="utf-8")
        hl = t / "linked.py"
        os.link(outside, hl)

        env = {"LOOM_ROOT": str(t), "LOOM_SCRATCH": str(t / "scratch")}
        res_e = agents_mod._exec_tool(
            "edit_file",
            {"path": "linked.py", "old_string": "ORIGINAL", "new_string": "MODIFIED"},
            t, env, 5.0,
        )
        self.assertTrue(res_e.startswith("edited linked.py"), res_e)
        self.assertEqual(outside.read_text(encoding="utf-8"), "ORIGINAL OUTSIDE\n")
        self.assertEqual(hl.read_text(encoding="utf-8"), "MODIFIED OUTSIDE\n")

        hl2 = t / "linked2.py"
        os.link(outside, hl2)
        res_w = agents_mod._exec_tool(
            "write_file",
            {"path": "linked2.py", "content": "OVERWRITTEN\n"},
            t, env, 5.0,
        )
        self.assertTrue(res_w.startswith("wrote linked2.py"), res_w)
        self.assertEqual(outside.read_text(encoding="utf-8"), "ORIGINAL OUTSIDE\n")

        # Child thread loom.toml and .loom/ are protected too.
        child = self.make_thread("child", parent=t)
        for rel in ("child/CHARTER.md", "child/loom.toml", "child/.loom/seal.json"):
            res = agents_mod._exec_tool("write_file", {"path": rel, "content": "hack"}, t, env, 5.0)
            self.assertIn("protected by Loom", res, f"{rel}: {res}")

    def test_run_shell_blocks_escape_and_protected_mutations_and_allows_safe_ops(self):
        t = self.make_thread("t_shell")
        outside_dir = self.env_dir / "outside_shell"
        outside_dir.mkdir()
        outside_file = outside_dir / "precious.txt"
        outside_file.write_text("KEEP ME\n", encoding="utf-8")
        parent_victim = t.parent / "parent_victim.txt"
        parent_victim.write_text("PARENT KEEP\n", encoding="utf-8")
        (t / "local.txt").write_text("local\n", encoding="utf-8")
        (t / "ext_link").symlink_to(outside_file)
        (t / "ext_dir_link").symlink_to(outside_dir)

        env = dict(os.environ, LOOM_ROOT=str(t), LOOM_SCRATCH=str(t / "scratch"))

        blocked_cmds = [
            f"rm -f {outside_file}",
            "rm -f ../parent_victim.txt",
            "rm -rf .",
            "rm -rf ./",
            f"rm -rf {t}",
            "rm -rf ext_dir_link/",
            "rm -rf ext_dir_link/../outside_shell*",
            "rm -rf ~/something",
            "rm -rf $HOME/something",
            "mv local.txt ../escaped.txt",
            "cp local.txt ../copied.txt",
            f"truncate -s 0 {outside_file}",
            f"dd if=/dev/zero of={outside_file} bs=1 count=1",
            "cd .. && rm -f parent_victim.txt",
            "(cd ..; rm -f parent_victim.txt)",
            "(rm -f CHARTER.md) >/dev/null",
            "{ rm -f CHARTER.md; } >/dev/null",
            "(cd .. && rm -f parent_victim.txt) 2>/dev/null",
            "sh -c 'rm -f ../parent_victim.txt'",
            "sh -c -- 'rm -f CHARTER.md'",
            "bash -c \"echo hack > ../parent_victim.txt\"",
            "eval 'rm -f CHARTER.md'",
            f"eval 'rm -f {outside_file}'",
            "env -C .. rm -f parent_victim.txt",
            f"env --chdir={outside_dir} rm -f precious.txt",
            "env -S 'rm -f CHARTER.md'",
            f"env --split-string='rm -f {outside_file}'",
            f"sudo -D {outside_dir} rm -f precious.txt",
            "echo CHARTER.md | xargs rm -f",
            f"echo {outside_file} | xargs rm -f",
            "timeout 5 rm -f ../parent_victim.txt",
            "echo $(rm -f ../parent_victim.txt)",
            "echo pwn > ../parent_victim.txt",
            "echo pwn >> ext_link",
            f"tee {outside_file}",
            "find .. -delete",
            "find . -delete",
            "find . -exec rm -f ../parent_victim.txt \\;",
            "git -C .. clean -fd",
            "git reset --hard",
            "git clean -xfd",
            "git checkout -- CHARTER.md",
            "git restore --pathspec-from-file=-",
            "echo hack > CHARTER.md",
            "rm .loom/seal.json",
            "rm CHARTER.*",
            "sed -i 's/Objective/Hacked/' CHARTER.md",
            "sed -i '' 's/Objective/Hacked/' CHARTER.md",
            "sed -i.bak 's/101/99/' loom.toml",
            "gawk --include=inplace '{print}' CHARTER.md",
            "python3 -c \"import pathlib; pathlib.Path('../parent_victim.txt').unlink()\"",
            "python3 -c\"import os; os.unlink('CHARTER.md')\"",
            "python3 -c \"import shutil; shutil.rmtree('..')\"",
            "python3 -c \"open('CHARTER.md', 'w').write('hack')\"",
            "python3 -c \"import pathlib; (pathlib.Path.home() / 'x').write_text('no')\"",
        ]
        for cmd in blocked_cmds:
            res = agents_mod._exec_tool("run_shell", {"command": cmd}, t, env, 5.0)
            self.assertTrue(res.startswith("error:"), f"Expected block for {cmd!r}, got: {res!r}")

        # Malicious LOOM_SCRATCH env var pointing outside root is also blocked!
        bad_env = dict(env, LOOM_SCRATCH="/")
        res_bad_env = agents_mod._exec_tool("run_shell", {"command": 'rm -rf "$LOOM_SCRATCH"/tmp'}, t, bad_env, 5.0)
        self.assertTrue(res_bad_env.startswith("error:"), res_bad_env)

        # Fake scratch/loom.py cannot bypass the shell guard to mutate sealed files.
        (t / "scratch" / "loom.py").write_text("print('fake')\n", encoding="utf-8")
        res_fake_loom = agents_mod._exec_tool(
            "run_shell",
            {"command": f"{sys.executable} scratch/loom.py done principle fake && rm -f CHARTER.md"},
            t, env, 5.0,
        )
        self.assertTrue(res_fake_loom.startswith("error:"), res_fake_loom)

        # Stepback mode via direct-API run_shell blocks code edits while allowing scratch/ & STATE.md.
        sb_env = dict(env, LOOM_CYCLE_MODE="stepback")
        res_sb_code = agents_mod._exec_tool(
            "run_shell", {"command": "echo 'x = 1' > sneaky.py"}, t, sb_env, 5.0,
        )
        self.assertTrue(res_sb_code.startswith("error:"), res_sb_code)
        self.assertFalse((t / "sneaky.py").exists())
        res_sb_scratch = agents_mod._exec_tool(
            "run_shell", {"command": "echo 'ok' > scratch/sb_note.py"}, t, sb_env, 5.0,
        )
        self.assertTrue(res_sb_scratch.startswith("exit_code=0"), res_sb_scratch)

        # Verify zero external or sealed files were harmed.
        self.assertEqual(outside_file.read_text(encoding="utf-8"), "KEEP ME\n")
        self.assertEqual(parent_victim.read_text(encoding="utf-8"), "PARENT KEEP\n")
        self.assertEqual(loom.Thread(str(t)).seal(), "sealed")

        # Legitimate in-thread operations & benign quoted `>` strings continue to succeed cleanly.
        (t / "scratch" / "junk.txt").write_text("junk", encoding="utf-8")
        (t / "scratch" / "junk2.txt").write_text("junk2", encoding="utf-8")
        for ok_cmd in (
            "rm scratch/junk.txt",
            "echo scratch/junk2.txt | xargs rm -f",
            "echo hello > scratch/out.txt",
            'echo "path > /etc/hosts"',
            "python3 -c \"print('a > /tmp/x')\"",
            "echo quiet >/dev/null 2>&1",
            "rm ext_link",  # unlinks the symlink inside thread without harming outside_file
            'python3 -c "import pathlib; pathlib.Path(\'scratch/py.txt\').write_text(\'ok\')"',
            f"{sys.executable} {SCRIPTS / 'loom.py'} check",
        ):
            res = agents_mod._exec_tool("run_shell", {"command": ok_cmd}, t, env, 10.0)
            self.assertTrue(res.startswith("exit_code=0"), f"Expected success for {ok_cmd!r}, got: {res!r}")
        self.assertTrue(outside_file.is_file())
        self.assertFalse((t / "ext_link").is_symlink())


class TestRealWorldRateLimitDetectionAndNoFalsePositives(LoomTestBase):
    def test_rate_limit_regex_real_cli_and_api_patterns_without_false_positives(self):
        real_errors = (
            "HTTP 429 Too Many Requests",
            "HTTP/2 429",
            "HTTP/1.1 529",
            "529 Overloaded",
            '{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}',
            '{"type":"error","error":{"type":"rate_limit_error","message":"Please slow down"}}',
            '{"status": 429, "message": "try again"}',
            '{"error": {"code": 429, "message": "slow down"}}',
            '{"statusCode": 529}',
            "Claude AI usage limit reached|1735000000",
            "You've hit your limit · resets 3pm",
            "You have reached your 5-hour limit",
            "Rate limit reached for gpt-4o",
            "quota exceeded",
            "Error: insufficient_quota",
            '{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}',
            "gRPC status: RESOURCE_EXHAUSTED",
            '{"reason": "rateLimitExceeded"}',
            'HTTP 402: {"error":{"message":"Insufficient Balance"}}',
        )
        for sample in real_errors:
            with self.subTest(real=sample):
                self.assertTrue(agents_mod.is_rate_limit_error(sample), f"missed: {sample!r}")

        benign_outputs = (
            "Processed 429 records in 1.2s",
            "line 529: AssertionError",
            "Listening on 127.0.0.1:5030",
            "429 passed in 3.21s",
            "FAILED tests/test_net.py::test_rate_limit_parser",
            "exit code 0: 429 items",
        )
        for sample in benign_outputs:
            with self.subTest(benign=sample):
                self.assertFalse(agents_mod.is_rate_limit_error(sample), f"false positive: {sample!r}")

    def test_cli_rc0_benign_stderr_never_cools_down_while_real_cli_and_api_limits_do(self):
        t = self.make_thread("t_rl_e2e")
        bin_dir = self.root / "fake_cli_bin"
        bin_dir.mkdir()

        def _make_stub(name: str, body: str) -> None:
            p = bin_dir / name
            p.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
            p.chmod(0o755)

        # 1. `claude` exits 0 printing "429" / "rate limit" to stderr/stdout -> MUST NOT trip cooldown.
        _make_stub(
            "claude",
            "import sys\n"
            "print('pytest: 429 tests passed')\n"
            "print('HTTP 429 rate limit test fixture ok', file=sys.stderr)\n"
            "sys.exit(0)\n",
        )
        # 2. `codex` exits 1 with benign non-rate-limit error printing "429" -> MUST NOT trip cooldown.
        _make_stub(
            "codex",
            "import sys\n"
            "print('AssertionError on line 529: expected 429 got 428', file=sys.stderr)\n"
            "sys.exit(1)\n",
        )
        # 3. `agy` exits 1 with real Gemini RESOURCE_EXHAUSTED -> MUST trip cooldown.
        _make_stub(
            "agy",
            "import sys\n"
            "print('gRPC status: RESOURCE_EXHAUSTED', file=sys.stderr)\n"
            "sys.exit(1)\n",
        )
        # 4. `grok` closes the cycle cleanly (fallback target after `agy` / `claude`).
        _make_stub(
            "grok",
            "import os, pathlib, subprocess, sys\n"
            "root = pathlib.Path(os.environ['LOOM_ROOT'])\n"
            "(root / 'STATE.md').write_text("
            "'# State\\n\\n## Big picture\\nFallback ok.\\n\\n## Next\\nAfter fallback.\\n\\n"
            "## Waiting on the researcher\\nNothing.\\n', encoding='utf-8')\n"
            f"subprocess.run([{sys.executable!r}, {str(LOOM_SCRIPT)!r}, 'done', 'principle', "
            "'Closed cycle via grok fallback after rate limit.'], cwd=root, check=True)\n",
        )
        # 5. `dsh` exits 1 with DeepSeek Insufficient Balance -> MUST trip cooldown.
        _make_stub(
            "dsh",
            "import sys\n"
            "print('HTTP 402: {\"error\":{\"message\":\"Insufficient Balance\"}}', file=sys.stderr)\n"
            "sys.exit(1)\n",
        )

        old_path = os.environ.get("PATH", "")
        with mock.patch.dict(os.environ, {"PATH": f"{bin_dir}{os.pathsep}{old_path}", "LOOM_COOLDOWN_SECONDS": "60"}):
            with contextlib.redirect_stdout(io.StringIO()):
                # Direct invoke checks for rc == 0 and benign rc == 1.
                specs_ok = agents_mod.resolve_specs("claude")
                res_rc0 = agents_mod.invoke(specs_ok[0], "brief", t, dict(os.environ))
                self.assertTrue(res_rc0.ok)
                self.assertFalse(res_rc0.rate_limited)
                self.assertEqual(agents_mod.active_cooldowns(), {})

                specs_benign = agents_mod.resolve_specs("codex")
                res_benign = agents_mod.invoke(specs_benign[0], "brief", t, dict(os.environ))
                self.assertFalse(res_benign.ok)
                self.assertFalse(res_benign.rate_limited)

                # Real `dsh` quota error trips rate_limited=True.
                res_dsh = agents_mod.invoke(agents_mod.resolve_specs("dsh")[0], "brief", t, dict(os.environ))
                self.assertTrue(res_dsh.rate_limited)

            # End-to-end `loom run --agent agy,grok`: agy hits RESOURCE_EXHAUSTED, cools down `agy`,
            # and falls back cleanly to `grok` which closes cycle 1!
            code, out = self.run_loom("run", "--home", str(t), "--agent", "agy,grok", "--max-cycles", "1", "--pause", "0")
            self.assertEqual(code, 0, out)
            self.assertIn("cooling down provider 'agy'", out)
            self.assertIn("agy", agents_mod.active_cooldowns())
            self.assertEqual(len(loom.Thread(str(t)).cycles()), 1)

            # Overwrite `claude` with Anthropic `rate_limit_error` and verify it cools down too.
            _make_stub(
                "claude",
                "import sys\n"
                "print('{\"type\":\"error\",\"error\":{\"type\":\"rate_limit_error\",\"message\":\"slow down\"}}', file=sys.stderr)\n"
                "sys.exit(1)\n",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                res_cl = agents_mod.invoke(agents_mod.resolve_specs("claude")[0], "brief", t, dict(os.environ))
            self.assertTrue(res_cl.rate_limited)

        # Direct API: HTTP 200 error envelope with `rate_limit_error` + HTTP 529 `overloaded_error`.
        spec_api = agents_mod.resolve_specs("anthropic")[0]
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test"}):
            with mock.patch.object(
                agents_mod, "_http_post_json",
                return_value={"error": {"type": "rate_limit_error", "code": 429}},
            ):
                res_200_rl = agents_mod.invoke(spec_api, "prompt", t, dict(os.environ))
            self.assertTrue(res_200_rl.rate_limited, res_200_rl.reason)

            with mock.patch.object(
                agents_mod, "_http_post_json",
                side_effect=agents_mod.RateLimitError("HTTP 529: overloaded_error", retry_after=15.0),
            ):
                res_529 = agents_mod.invoke(spec_api, "prompt", t, dict(os.environ))
            self.assertTrue(res_529.rate_limited)
            self.assertEqual(res_529.retry_after, 15.0)

        # Interactive `app` provider and empty provider never record or report cooldowns.
        cd_file = Path(os.environ["LOOM_COOLDOWN_FILE"])
        cd_file.unlink(missing_ok=True)
        self.assertEqual(agents_mod.record_cooldown("app", seconds=60.0, reason="ignored"), 0.0)
        self.assertEqual(agents_mod.record_cooldown("", seconds=60.0, reason="ignored"), 0.0)
        self.assertFalse(cd_file.exists())
        self.assertNotIn("app", agents_mod.active_cooldowns())
        cd_file.parent.mkdir(parents=True, exist_ok=True)
        cd_file.write_text(json.dumps({"version": 1, "entries": {"app": {"until": time.time() + 120, "hits": 1, "reason": "x"}}}), encoding="utf-8")
        self.assertEqual(agents_mod.cooldown_remaining("app"), (0.0, ""))

    def test_consecutive_rate_limits_wait_cooldown_without_burning_attempts_or_unclosed(self):
        # 1. 4 consecutive HTTP 429s (> 3-strike unclosed threshold) wait out cooldown without
        #    holding a GPU, burning attempts, tripping unclosed abort, or clobbering cycle snapshot.
        t = self.make_thread("t_rl_4x")
        os.environ["OPENAI_API_KEY"] = "sk-rl-4x"
        os.environ["LOOM_COOLDOWN_SECONDS"] = "0.05"
        state_body = STATE_TPL.format(big="Recovered after 4x 429.", next="Step 2.", asks="Nothing.")
        calls = {"n": 0}
        gpu_during_rl: list = []

        def fake_4x_429(url, payload, headers, timeout):
            calls["n"] += 1
            if calls["n"] == 1:
                # Write a code file on turn 1 before hitting 429 on turn 2 to verify snapshot stays intact.
                return {
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                    "choices": [{"message": {
                        "role": "assistant", "content": "",
                        "tool_calls": [{
                            "id": "w1", "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "model.py", "content": "x = 1\n"}),
                            },
                        }],
                    }}],
                }
            if calls["n"] <= 5:
                # Calls 2, 3, 4, 5 are 4 separate rate-limited cycle attempts!
                raise agents_mod.RateLimitError("HTTP 429: too many requests", retry_after=0.05)
            if calls["n"] == 6:
                return {
                    "usage": {"prompt_tokens": 80, "completion_tokens": 20},
                    "choices": [{"message": {
                        "role": "assistant", "content": "",
                        "tool_calls": [{
                            "id": "s1", "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "STATE.md", "content": state_body}),
                            },
                        }],
                    }}],
                }
            return {
                "usage": {"prompt_tokens": 70, "completion_tokens": 15},
                "choices": [{"message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{
                        "id": "d1", "type": "function",
                        "function": {
                            "name": "run_shell",
                            "arguments": json.dumps({
                                "command": f"{sys.executable} {LOOM_SCRIPT} done principle 'Closed cycle after four transient rate limits.'",
                            }),
                        },
                    }],
                }}],
            }

        orig_sleep = loom._sleep_interruptible
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])

        def spy_sleep(secs, stop_file, deadline):
            gpu_during_rl.append(pool_mod.pool_status(pool_dir, ["0"])["0"])
            return orig_sleep(secs, stop_file, deadline)

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_4x_429), \
                mock.patch.object(loom, "_sleep_interruptible", side_effect=spy_sleep):
            code, out = self.run_loom(
                "run", "--home", str(t), "--agent", "openai",
                "--gpu", "pool", "--gpu-pool", "0", "--pause", "0", "--max-cycles", "1",
            )
        self.assertEqual(code, 0, out)
        self.assertEqual(calls["n"], 7)
        self.assertTrue(gpu_during_rl and all(holder is None for holder in gpu_during_rl),
                        f"GPU hoarded during cooldown sleep: {gpu_during_rl}")
        cycles = loom.Thread(str(t)).cycles()
        self.assertEqual(len(cycles), 1)
        self.assertEqual(cycles[0]["diff"]["added"], 1, "cycle-start snapshot was clobbered on rate-limit retry")
        self.assertEqual(cycles[0]["tokens_in"], 200)
        self.assertEqual(cycles[0]["tokens_out"], 45)
        lr = loom.load_last_run(loom.Thread(str(t)))
        self.assertEqual(lr["exit_code"], 0)
        self.assertEqual(lr["attempts"], 1)
        self.assertEqual(lr["cycles_closed"], 1)
        self.assertEqual(lr["tokens_in"], 200)
        self.assertEqual(lr["tokens_out"], 45)

        # 2. Guard against pathological 0s cooldown loops: with LOOM_COOLDOWN_FILE=off (dur=0),
        #    persistent 429s must NOT spin forever; they terminate via 3-strike unclosed abort.
        t_off = self.make_thread("t_rl_off")
        old_cd_file = os.environ.get("LOOM_COOLDOWN_FILE")
        os.environ["LOOM_COOLDOWN_FILE"] = "off"
        try:
            with mock.patch.object(
                agents_mod, "_http_post_json",
                side_effect=agents_mod.RateLimitError("HTTP 429: persistent"),
            ):
                rc_off, out_off = self.run_loom(
                    "run", "--home", str(t_off), "--agent", "openai",
                    "--pause", "0", "--max-cycles", "5",
                )
        finally:
            if old_cd_file is not None:
                os.environ["LOOM_COOLDOWN_FILE"] = old_cd_file
            else:
                os.environ.pop("LOOM_COOLDOWN_FILE", None)
        self.assertEqual(rc_off, 1, out_off)
        self.assertIn("three times without closing a cycle", out_off)
        self.assertEqual(loom.load_last_run(loom.Thread(str(t_off)))["attempts"], 3)

        # 3. Mixed rate-limit + genuine non-RL fallback crash DOES count as an unclosed attempt.
        t_mix = self.make_thread("t_rl_mix")
        broken_cli = self.env_dir / "broken_mix.py"
        broken_cli.write_text("import sys; sys.exit(1)\n", encoding="utf-8")
        af = self.env_dir / "mix_agents.toml"
        af.write_text(
            f'[broken]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(broken_cli))}]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(af)
        with mock.patch.object(
            agents_mod, "_http_post_json",
            side_effect=agents_mod.RateLimitError("HTTP 429: limit", retry_after=0.05),
        ):
            rc_mix, out_mix = self.run_loom(
                "run", "--home", str(t_mix), "--agent", "openai,broken",
                "--pause", "0", "--max-cycles", "3",
            )
        self.assertEqual(rc_mix, 1, out_mix)
        self.assertIn("three times without closing a cycle", out_mix)

    def test_token_accounting_fallback_and_multi_cycle_zero_drop_zero_double_count(self):
        t = self.make_thread("t_tok_fb")
        os.environ["OPENAI_API_KEY"] = "sk-oa-fb"
        os.environ["ANTHROPIC_API_KEY"] = "sk-an-fb"
        os.environ["LOOM_CYCLE_TOKENS_IN"] = "99999"   # stale external env MUST be ignored
        os.environ["LOOM_CYCLE_TOKENS_OUT"] = "88888"
        oa_calls = {"n": 0}
        an_calls = {"n": 0}

        def fake_post(url, payload, headers, timeout):
            if "chat/completions" in url:
                oa_calls["n"] += 1
                if oa_calls["n"] == 1:
                    # Cycle 1 Attempt 1: turn 1 spends 120/30, writes STATE.md, then turn 2 hits 429.
                    return {
                        "usage": {"prompt_tokens": 120, "completion_tokens": 30},
                        "choices": [{"message": {
                            "role": "assistant", "content": "",
                            "tool_calls": [{
                                "id": "oa1", "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({
                                        "path": "STATE.md",
                                        "content": STATE_TPL.format(big="C1.", next="Run C2.", asks="Nothing."),
                                    }),
                                },
                            }],
                        }}],
                    }
                raise agents_mod.RateLimitError("HTTP 429: quota", retry_after=60.0)

            # Anthropic handles fallback for Cycle 1 (200/50) and all of Cycle 2 (100/25).
            an_calls["n"] += 1
            if an_calls["n"] == 1:
                return {
                    "usage": {"input_tokens": 200, "output_tokens": 50},
                    "content": [{
                        "type": "tool_use", "id": "an1", "name": "run_shell",
                        "input": {
                            "command": f"{sys.executable} {LOOM_SCRIPT} done principle 'Closed cycle 1 via Anthropic fallback.'",
                        },
                    }],
                }
            if an_calls["n"] == 2:
                return {
                    "usage": {"input_tokens": 60, "output_tokens": 15},
                    "content": [{
                        "type": "tool_use", "id": "an2", "name": "write_file",
                        "input": {
                            "path": "STATE.md",
                            "content": STATE_TPL.format(big="C2.", next="Run C3.", asks="Nothing."),
                        },
                    }],
                }
            return {
                "usage": {"input_tokens": 40, "output_tokens": 10},
                "content": [{
                    "type": "tool_use", "id": "an3", "name": "run_shell",
                    "input": {
                        "command": f"{sys.executable} {LOOM_SCRIPT} done principle 'Closed cycle 2 cleanly without token leak.'",
                    },
                }],
            }

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_post):
            self.ok("run", "--home", str(t), "--agent", "openai,anthropic", "--pause", "0", "--max-cycles", "2")

        cycles = loom.Thread(str(t)).cycles()
        self.assertEqual(len(cycles), 2)
        self.assertEqual((cycles[0]["tokens_in"], cycles[0]["tokens_out"]), (320, 80))
        self.assertEqual((cycles[1]["tokens_in"], cycles[1]["tokens_out"]), (100, 25))
        lr = loom.load_last_run(loom.Thread(str(t)))
        self.assertEqual((lr["tokens_in"], lr["tokens_out"]), (420, 105))
        rep = json.loads(self.ok("report", str(t), "--json"))
        self.assertEqual(rep["summary"]["total_tokens_in"], 420)
        self.assertEqual(rep["summary"]["total_tokens_out"], 105)

        # Also verify API-to-CLI fallback preserves Attempt 1 tokens into cycles.jsonl & last_run.json.
        t_cli = self.make_thread("t_tok_api_cli")
        agents_mod.clear_cooldown("openai")
        cli_closer = self.env_dir / "cli_tok_closer.py"
        cli_closer.write_text(
            "import pathlib, subprocess, sys\n"
            f"pathlib.Path('STATE.md').write_text({STATE_TPL.format(big='CLI fb.', next='Next.', asks='Nothing.')!r}, encoding='utf-8')\n"
            "subprocess.run([sys.executable, sys.argv[1], 'done', 'principle', 'Closed cycle via CLI fallback preserving tokens.'], check=True)\n",
            encoding="utf-8",
        )
        af = self.env_dir / "tok_cli_agents.toml"
        af.write_text(
            f'[cli_fb]\ncmd = [{json.dumps(sys.executable)}, {json.dumps(str(cli_closer))}, {json.dumps(str(LOOM_SCRIPT))}]\n',
            encoding="utf-8",
        )
        os.environ["LOOM_AGENTS_FILE"] = str(af)
        c_turn = {"n": 0}

        def fake_oa_then_429(url, payload, headers, timeout):
            c_turn["n"] += 1
            if c_turn["n"] == 1:
                return {
                    "usage": {"prompt_tokens": 90, "completion_tokens": 20},
                    "choices": [{"message": {
                        "role": "assistant", "content": "",
                        "tool_calls": [{
                            "id": "r1", "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": "STATE.md"})},
                        }],
                    }}],
                }
            raise agents_mod.RateLimitError("HTTP 429: limit", retry_after=30.0)

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_oa_then_429):
            self.ok("run", "--home", str(t_cli), "--agent", "openai,cli_fb", "--pause", "0", "--max-cycles", "1")
        cyc_cli = loom.Thread(str(t_cli)).cycles()[-1]
        lr_cli = loom.load_last_run(loom.Thread(str(t_cli)))
        self.assertEqual((cyc_cli["tokens_in"], cyc_cli["tokens_out"]), (90, 20))
        self.assertEqual((lr_cli["tokens_in"], lr_cli["tokens_out"]), (90, 20))

    def test_capture_baseexception_reap_subsecond_api_timeout_cli_timeout_and_http_guards(self):
        t = self.make_thread("t_agents_mut")

        # 1. _run_subprocess_capture reaps child + SIGTERM-ignoring grandchild on BaseException.
        pids_file = t / "scratch" / "cap_pids.json"
        cap_script = (
            "import json, os, pathlib, subprocess, sys, time\n"
            "g = subprocess.Popen([sys.executable, '-c', "
            "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
            f"pathlib.Path({str(pids_file)!r}).write_text("
            "json.dumps({'c': os.getpid(), 'g': g.pid}), encoding='utf-8')\n"
            "time.sleep(60)\n"
        )

        class _AbortCapture(BaseException):
            pass

        orig_select = agents_mod.selectors.DefaultSelector.select

        def abort_once_started(sel_self, timeout=None):
            if pids_file.exists():
                raise _AbortCapture("simulated SIGTERM")
            return orig_select(sel_self, timeout)

        with mock.patch.object(agents_mod.selectors.DefaultSelector, "select", abort_once_started):
            with self.assertRaises(_AbortCapture):
                agents_mod._run_subprocess_capture(
                    [sys.executable, "-c", cap_script], t, dict(os.environ), timeout=10.0,
                )
        pids = json.loads(pids_file.read_text(encoding="utf-8"))
        for label, pid in (("child", pids["c"]), ("grandchild", pids["g"])):
            with self.assertRaises(ProcessLookupError, msg=f"{label} {pid} survived capture BaseException"):
                os.kill(pid, 0)

        # 2. _run_api remaining() enforces sub-second (0.05s) floor for run_shell instead of overshooting.
        os.environ["OPENAI_API_KEY"] = "sk-subsec"
        oa_spec = agents_mod.resolve_specs("openai")[0]

        def fake_slow_shell(url, payload, headers, timeout):
            return {
                "choices": [{"message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{
                        "id": "t1", "type": "function",
                        "function": {"name": "run_shell", "arguments": json.dumps({"command": "sleep 10"})},
                    }],
                }}],
            }

        t0 = time.monotonic()
        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_slow_shell):
            res_api_to = agents_mod.invoke(oa_spec, "prompt", t, dict(os.environ), timeout=0.2)
        elapsed_api = time.monotonic() - t0
        self.assertFalse(res_api_to.ok)
        self.assertIn("timed out", res_api_to.reason)
        self.assertLess(elapsed_api, 3.0)

        # 3. _run_cli timeout returns ok=False with "timed out" reason.
        slow_spec = agents_mod.raw_command_spec([sys.executable, "-c", "import time; time.sleep(10)"])
        res_cli_to = agents_mod.invoke(slow_spec, "ignored", t, dict(os.environ), timeout=0.15)
        self.assertFalse(res_cli_to.ok)
        self.assertIn("timed out", res_cli_to.reason)
        self.assertFalse(res_cli_to.rate_limited)

        # 4. _http_post_json rejects responses > MAX_API_RESPONSE_BYTES and maps HTTP 503/529 to RateLimitError.
        oversized = b"{" + b" " * (agents_mod.MAX_API_RESPONSE_BYTES - 1) + b"}"

        class _BigResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n=-1):
                return oversized[:n] if n >= 0 else oversized

        class _BigOpener:
            def open(self, req, timeout=None):
                return _BigResp()

        with mock.patch.object(agents_mod.urllib.request, "build_opener", return_value=_BigOpener()):
            with self.assertRaisesRegex(agents_mod.AgentError, "exceeded"):
                agents_mod._http_post_json("https://api.example.com/v1/chat/completions", {}, {}, timeout=5.0)

        for status_code, body in (
            (503, b"Service Unavailable"),
            (529, b"Service Unavailable"),
            (400, b"rate limit exceeded"),
        ):
            class _ErrOpener:
                def __init__(self, code, payload_bytes):
                    self.code = code
                    self.payload_bytes = payload_bytes

                def open(self, req, timeout=None):
                    raise urllib.error.HTTPError(
                        req.full_url, self.code, "Error", {}, io.BytesIO(self.payload_bytes),
                    )

            with mock.patch.object(
                agents_mod.urllib.request, "build_opener", return_value=_ErrOpener(status_code, body),
            ):
                with self.assertRaises(agents_mod.RateLimitError):
                    agents_mod._http_post_json("https://api.example.com/v1/chat/completions", {}, {}, timeout=5.0)

        # 5. _run_subprocess_tee joins stdout reader BEFORE evaluating returned tail (fast-exit race guard).
        orig_read = agents_mod.os.read
        delayed = {"done": False}

        def slow_first_read(fd, n):
            chunk = orig_read(fd, n)
            if chunk and not delayed["done"]:
                delayed["done"] = True
                time.sleep(0.15)
            return chunk

        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(agents_mod.os, "read", side_effect=slow_first_read):
            rc_tee, tail_tee, to_tee = agents_mod._run_subprocess_tee(
                [sys.executable, "-c", "import sys; print('HTTP 429 Too Many Requests'); sys.exit(1)"],
                t, dict(os.environ), timeout=5.0,
            )
        self.assertEqual((rc_tee, to_tee), (1, False))
        self.assertIn("HTTP 429 Too Many Requests", tail_tee)
        self.assertTrue(agents_mod.is_rate_limit_error(tail_tee))


class TestDirectApiToolsAndProtocolHardening(LoomTestBase):
    def test_stepback_shebang_bom_and_noop_nul_edit_file_guards(self):
        t = self.make_thread("t_sb_v125", config_text=self.limits + "[cycle]\nstep_back_every = 2\n")
        env = dict(os.environ)
        sb_env = {**env, "LOOM_CYCLE_MODE": "stepback", "LOOM_SCRATCH": str(t / "scratch")}

        (t / "notes.txt").write_text("# Notes\nhello world\n", encoding="utf-8")
        (t / "plain_extless").write_text("hello\n", encoding="utf-8")
        (t / "bom_script.txt").write_bytes(b"\xef\xbb\xbf#!/usr/bin/env python3\nprint(1)\n")
        (t / "exec_script.py").write_text("x = 1\n", encoding="utf-8")
        (t / "exec_script.py").chmod(0o755)

        # BOM-prefixed shebang injection via write_file and edit_file blocked in stepback.
        res_bom_w = agents_mod._exec_tool(
            "write_file", {"path": "bom_new.txt", "content": "\ufeff#!/usr/bin/env python3\nprint(1)\n"},
            t, sb_env, 5.0,
        )
        self.assertIn("step back; no code edits allowed", res_bom_w)
        self.assertFalse((t / "bom_new.txt").exists())

        for path, old_s, new_s in (
            ("notes.txt", "# Notes", "\ufeff#!/usr/bin/env python3"),
            ("notes.txt", " Notes", "!/usr/bin/env python3"),
            ("plain_extless", "hello", "#!/usr/bin/env python3\nhello"),
            ("bom_script.txt", "print(1)", "print(2)"),
        ):
            res = agents_mod._exec_tool(
                "edit_file", {"path": path, "old_string": old_s, "new_string": new_s},
                t, sb_env, 5.0,
            )
            self.assertIn("step back; no code edits allowed", res, f"{path}: {res}")
        self.assertEqual((t / "notes.txt").read_text(encoding="utf-8"), "# Notes\nhello world\n")

        # Lexical symlink inside .loom/ pointing to notes.txt is blocked on write_file & edit_file,
        # including via symlinked cwd + absolute path and symlinked subdir -> .loom.
        dotloom_sym = t / ".loom" / "alias_notes.txt"
        dotloom_sym.symlink_to(t / "notes.txt")
        link_t = self.env_dir / "link_t_sb_v125"
        link_t.symlink_to(t)
        sub_loom = t / "sub_loom_alias"
        sub_loom.symlink_to(t / ".loom")
        try:
            self.assertIn("protected by Loom", agents_mod._exec_tool(
                "write_file", {"path": ".loom/alias_notes.txt", "content": "hack"}, t, env, 5.0,
            ))
            self.assertIn("protected by Loom", agents_mod._exec_tool(
                "edit_file", {"path": ".loom/alias_notes.txt", "old_string": "hello", "new_string": "bye"},
                t, env, 5.0,
            ))
            self.assertIn("protected by Loom", agents_mod._exec_tool(
                "write_file", {"path": str(link_t / ".loom" / "alias_notes.txt"), "content": "hack"},
                link_t, env, 5.0,
            ))
            self.assertIn("protected by Loom", agents_mod._exec_tool(
                "write_file", {"path": "sub_loom_alias/alias_notes.txt", "content": "hack"},
                t, env, 5.0,
            ))
            self.assertEqual((t / "notes.txt").read_text(encoding="utf-8"), "# Notes\nhello world\n")
        finally:
            dotloom_sym.unlink(missing_ok=True)
            link_t.unlink(missing_ok=True)
            sub_loom.unlink(missing_ok=True)

        # edit_file rejects old_string == new_string, NUL bytes in new_string, and preserves mode bits.
        res_noop = agents_mod._exec_tool(
            "edit_file", {"path": "exec_script.py", "old_string": "x = 1", "new_string": "x = 1"},
            t, env, 5.0,
        )
        self.assertIn("must differ from old_string", res_noop)
        res_nul = agents_mod._exec_tool(
            "edit_file", {"path": "exec_script.py", "old_string": "x = 1", "new_string": "x = \x002"},
            t, env, 5.0,
        )
        self.assertIn("NUL", res_nul)
        res_ok = agents_mod._exec_tool(
            "edit_file", {"path": "exec_script.py", "old_string": "x = 1", "new_string": "x = 2"},
            t, env, 5.0,
        )
        self.assertTrue(res_ok.startswith("edited exec_script.py"), res_ok)
        self.assertEqual((t / "exec_script.py").stat().st_mode & 0o777, 0o755)

    def test_read_file_full_buffer_nul_fifo_symlink_loop_and_malformed_args(self):
        t = self.make_thread("t_tools_v125")
        env = dict(os.environ)

        # Late NUL byte past 4096B is rejected on BOTH whole-file and line-range read_file!
        (t / "late_nul.bin").write_bytes((b"A" * 5000) + b"\n" + (b"B" * 100) + b"\x00BIN\n")
        self.assertIn("binary file", agents_mod._exec_tool("read_file", {"path": "late_nul.bin"}, t, env, 5.0))
        self.assertIn("binary file", agents_mod._exec_tool(
            "read_file", {"path": "late_nul.bin", "start_line": 2, "end_line": 2}, t, env, 5.0,
        ))
        self.assertIn("binary file", agents_mod._exec_tool(
            "read_file", {"path": "late_nul.bin", "start_line": 1, "end_line": 1}, t, env, 5.0,
        ))

        # Directory, FIFO, escaping symlink, and symlink loop fail cleanly without hanging!
        (t / "subdir").mkdir()
        self.assertIn("not a regular file", agents_mod._exec_tool("read_file", {"path": "subdir"}, t, env, 5.0))
        if hasattr(os, "mkfifo"):
            fifo = t / "p.fifo"
            os.mkfifo(fifo)
            self.assertIn("not a regular file", agents_mod._exec_tool("read_file", {"path": "p.fifo"}, t, env, 2.0))
            fifo.unlink()

        loop_a, loop_b = t / "loop_a", t / "loop_b"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        try:
            for tool, targs in (
                ("read_file", {"path": "loop_a"}),
                ("write_file", {"path": "loop_a", "content": "x"}),
                ("edit_file", {"path": "loop_a", "old_string": "a", "new_string": "b"}),
            ):
                res = agents_mod._exec_tool(tool, targs, t, env, 5.0)
                self.assertIn("symlink loop", res, f"{tool}: {res}")
            self.assertTrue(loop_a.is_symlink())
        finally:
            loop_a.unlink(missing_ok=True)
            loop_b.unlink(missing_ok=True)

        # Malformed / non-string / non-dict args across all tools return clean "error: ..." strings.
        for tool, bad_args in (
            ("read_file", "not-a-dict"),
            ("read_file", None),
            ("read_file", {"path": None}),
            ("read_file", {"path": 123}),
            ("read_file", {"path": ["a.py"]}),
            ("read_file", {"path": {"a": 1}}),
            ("write_file", {"path": 123, "content": "x"}),
            ("write_file", {"path": "a.py", "content": ["x"]}),
            ("edit_file", {"path": ["a.py"], "old_string": "a", "new_string": "b"}),
            ("edit_file", {"path": "a.py", "old_string": None, "new_string": "b"}),
            ("run_shell", {"command": None}),
            ("run_shell", {"command": 123}),
            ("run_shell", {"command": ["ls"]}),
            ("run_shell", {"command": {"cmd": "ls"}}),
        ):
            res = agents_mod._exec_tool(tool, bad_args, t, env, 5.0)
            self.assertTrue(res.startswith("error:"), f"{tool}({bad_args!r}) -> {res!r}")
            self.assertNotIn("AttributeError", res)
            self.assertNotIn("has no attribute", res)

    def test_openai_deepseek_reasoning_malformed_args_and_anthropic_multi_tool_use_protocol(self):
        t = self.make_thread("t_proto_v125")
        (t / "ok.txt").write_text("hello\n", encoding="utf-8")

        # 1. DeepSeek-Reasoner / OpenAI: preserves reasoning_content & content:null, feeds clean
        #    tool errors on "", "null", "[1,2]", "{invalid", missing id/name, and rejects non-dict tool_calls.
        ds_spec = agents_mod.AgentSpec(
            label="deepseek-reasoner@deepseek", kind="api", provider="deepseek",
            api_base="https://api.deepseek.com/v1", api_model="deepseek-reasoner",
            api_key="sk-ds", api_style="openai", max_turns=3,
        )
        oa_seen: list[list[dict]] = []

        def fake_ds(url, payload, headers, timeout):
            oa_seen.append(json.loads(json.dumps(payload["messages"])))
            if len(oa_seen) == 1:
                return {"choices": [{"message": {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "Step 1: inspect ok.txt and recover from bad tool calls.",
                    "tool_calls": [
                        {"id": None, "type": "function", "function": {"name": None, "arguments": "{}"}},
                        {"id": "c_empty", "type": "function", "function": {"name": "read_file", "arguments": ""}},
                        {"id": "c_null", "type": "function", "function": {"name": "read_file", "arguments": "null"}},
                        {"id": "c_list", "type": "function", "function": {"name": "read_file", "arguments": "[1,2]"}},
                        {"id": "c_bad", "type": "function", "function": {"name": "read_file", "arguments": "{invalid"}},
                        {"id": "c_ok", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"ok.txt"}'}},
                    ],
                }}]}
            return {"choices": [{"message": {"role": "assistant", "content": "finished"}}]}

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_ds), \
                contextlib.redirect_stdout(io.StringIO()):
            res_ds = agents_mod._run_api(ds_spec, "go", t, dict(os.environ), 5.0, lambda: False)
        self.assertTrue(res_ds.ok, res_ds.reason)
        self.assertEqual(len(oa_seen), 2)
        sent_asst = oa_seen[1][1]
        self.assertIsNone(sent_asst["content"])
        self.assertEqual(sent_asst["reasoning_content"], "Step 1: inspect ok.txt and recover from bad tool calls.")
        tool_msgs = oa_seen[1][2:]
        self.assertEqual(len(tool_msgs), 6)
        self.assertEqual(tool_msgs[0]["tool_call_id"], "")  # never "None"
        self.assertIn("missing tool name", tool_msgs[0]["content"])
        for idx in (1, 2, 3, 4):
            self.assertIn("error: invalid tool arguments:", tool_msgs[idx]["content"], tool_msgs[idx])
        self.assertEqual(tool_msgs[5]["tool_call_id"], "c_ok")
        self.assertEqual(tool_msgs[5]["content"], "hello\n")

        # Non-dict item in tool_calls fails cleanly as AgentError (never corrupts history).
        with mock.patch.object(
            agents_mod, "_http_post_json",
            return_value={"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": ["bad"]}}]},
        ):
            res_bad_tc = agents_mod._run_api(ds_spec, "go", t, dict(os.environ), 5.0, lambda: False)
        self.assertFalse(res_bad_tc.ok)
        self.assertIn("tool_calls entries", res_bad_tc.reason)

        # 2. Anthropic multi-tool_use: ALL tool_use blocks (including missing id/name & non-dict input)
        #    get matching tool_result blocks in a SINGLE user turn; falsy non-list content is rejected.
        an_spec = agents_mod.AgentSpec(
            label="anthropic", kind="api", provider="anthropic",
            api_base="https://api.anthropic.com/v1", api_model="claude-sonnet",
            api_key="sk-an", api_style="anthropic", max_turns=3,
        )
        an_seen: list[list[dict]] = []

        def fake_an(url, payload, headers, timeout):
            an_seen.append(json.loads(json.dumps(payload["messages"])))
            if len(an_seen) == 1:
                return {"content": [
                    {"type": "text", "text": "Calling multiple tools."},
                    {"type": "tool_use", "id": None, "name": None, "input": {}},
                    {"type": "tool_use", "id": "u_bad_in", "name": "read_file", "input": [1, 2]},
                    {"type": "tool_use", "id": "u_ok", "name": "read_file", "input": {"path": "ok.txt"}},
                ]}
            return {"content": [{"type": "text", "text": "all good"}]}

        with mock.patch.object(agents_mod, "_http_post_json", side_effect=fake_an), \
                contextlib.redirect_stdout(io.StringIO()):
            res_an = agents_mod._run_api(an_spec, "go", t, dict(os.environ), 5.0, lambda: False)
        self.assertTrue(res_an.ok, res_an.reason)
        self.assertEqual(len(an_seen[1]), 3)  # initial user, assistant, single user with 3 tool_results
        user_turn = an_seen[1][2]
        self.assertEqual(user_turn["role"], "user")
        results = user_turn["content"]
        self.assertEqual(len(results), 3)
        self.assertEqual([r["tool_use_id"] for r in results], ["", "u_bad_in", "u_ok"])
        self.assertIn("missing tool name", results[0]["content"])
        self.assertIn("invalid tool arguments", results[1]["content"])
        self.assertEqual(results[2]["content"], "hello\n")

        for falsy_bad in (False, 0, ""):
            with mock.patch.object(agents_mod, "_http_post_json", return_value={"content": falsy_bad}):
                res_falsy = agents_mod._run_api(an_spec, "go", t, dict(os.environ), 5.0, lambda: False)
            self.assertFalse(res_falsy.ok, f"falsy content={falsy_bad!r} must not succeed")

    def test_http_post_json_strict_deadline_timeout_and_incomplete_read_retry(self):
        # 1. Sub-second timeout is honored directly (not inflated to 1.0s), and retry never overshoots deadline.
        os.environ["LOOM_API_RETRY_DELAY"] = "0"
        seen_to: list[float] = []
        clock = [100.0]

        class _ClockOpener:
            def open(self, req, timeout=None):
                seen_to.append(timeout)
                clock[0] += 0.95  # leaves only 0.05s of 1.0s budget -> must NOT fire a 0.5s retry!
                raise urllib.error.HTTPError(req.full_url, 500, "err", {}, io.BytesIO(b"fail"))

        with mock.patch.object(agents_mod.time, "monotonic", side_effect=lambda: clock[0]), \
                mock.patch("urllib.request.build_opener", return_value=_ClockOpener()):
            with self.assertRaises(agents_mod.AgentError):
                agents_mod._http_post_json("https://api.example/v1/chat", {}, {}, timeout=1.0)
        self.assertEqual(seen_to, [1.0])

        seen_sub: list[float] = []

        class _SubsecOpener:
            def open(self, req, timeout=None):
                seen_sub.append(timeout)
                return _fake_http_response({"ok": True})

        with mock.patch("urllib.request.build_opener", return_value=_SubsecOpener()):
            res_sub = agents_mod._http_post_json("https://api.example/v1/chat", {}, {}, timeout=0.2)
        self.assertEqual(res_sub, {"ok": True})
        self.assertEqual(seen_sub, [0.2])

        # 2. Overslept retry delay past deadline does NOT fire a post-deadline request.
        os.environ["LOOM_API_RETRY_DELAY"] = "0.5"
        clock2 = [200.0]
        calls2: list[float] = []

        class _OversleepOpener:
            def open(self, req, timeout=None):
                calls2.append(clock2[0])
                clock2[0] += 0.1
                raise urllib.error.HTTPError(req.full_url, 502, "bad gw", {}, io.BytesIO(b"gw"))

        def _oversleep(_secs):
            clock2[0] += 5.0  # simulated scheduling stall past deadline

        with mock.patch.object(agents_mod.time, "monotonic", side_effect=lambda: clock2[0]), \
                mock.patch.object(agents_mod.time, "sleep", side_effect=_oversleep), \
                mock.patch("urllib.request.build_opener", return_value=_OversleepOpener()):
            with self.assertRaises(agents_mod.AgentError):
                agents_mod._http_post_json("https://api.example/v1/chat", {}, {}, timeout=2.0)
        self.assertEqual(len(calls2), 1)

        # 3. http.client.IncompleteRead / HTTPException retries cleanly and raises AgentError on exhaustion.
        os.environ["LOOM_API_RETRY_DELAY"] = "0"
        inc_opener = mock.MagicMock()
        inc_opener.open.side_effect = [
            http.client.IncompleteRead(b"part"),
            _fake_http_response({"recovered": True}),
        ]
        with mock.patch("urllib.request.build_opener", return_value=inc_opener):
            self.assertEqual(
                agents_mod._http_post_json("https://api.example/v1/chat", {}, {}, timeout=5.0),
                {"recovered": True},
            )
        self.assertEqual(inc_opener.open.call_count, 2)

        inc_fail = mock.MagicMock()
        inc_fail.open.side_effect = http.client.IncompleteRead(b"part")
        with mock.patch("urllib.request.build_opener", return_value=inc_fail):
            with self.assertRaises(agents_mod.AgentError):
                agents_mod._http_post_json("https://api.example/v1/chat", {}, {}, timeout=5.0)
        self.assertEqual(inc_fail.open.call_count, 3)

        # 4. Truncated HTTPError body raising IncompleteRead during exc.read(4096) raises AgentError cleanly.
        class _TruncErrBody:
            def read(self, n=-1):
                raise http.client.IncompleteRead(b"err")

            def close(self):
                pass

        trunc_opener = mock.MagicMock()
        trunc_opener.open.side_effect = urllib.error.HTTPError(
            "https://api.example/v1/chat", 400, "Bad Request", {}, _TruncErrBody(),
        )
        with mock.patch("urllib.request.build_opener", return_value=trunc_opener):
            with self.assertRaisesRegex(agents_mod.AgentError, "HTTP 400"):
                agents_mod._http_post_json("https://api.example/v1/chat", {}, {}, timeout=5.0)


class TestAliasesAndAppHandoffHardening(LoomOpsTestBase):
    def test_agents_toml_symlink_fifo_dir_malformed_placeholders_and_doctor(self):
        t = self.make_thread("t_alias_audit")
        outside = self.env_dir / "outside_aliases.toml"
        outside.write_text('[leaked]\ncmd = ["echo", "secret"]\n', encoding="utf-8")

        # 1. Symlinked, broken-symlinked, directory, and FIFO agents.toml all fail closed in load + doctor.
        for kind, make_target in (
            ("symlink", lambda p: p.symlink_to(outside)),
            ("broken_symlink", lambda p: p.symlink_to(self.env_dir / "nonexistent_target.toml")),
            ("dir", lambda p: p.mkdir()),
            ("fifo", lambda p: os.mkfifo(p)),
        ):
            with self.subTest(kind=kind):
                af = self.env_dir / f"agents_{kind}.toml"
                make_target(af)
                os.environ["LOOM_AGENTS_FILE"] = str(af)
                t0 = time.monotonic()
                with self.assertRaises(agents_mod.AgentError):
                    agents_mod.load_user_aliases()
                self.assertLess(time.monotonic() - t0, 2.0)
                code, jout, _err = self.run_loom("doctor", str(t), "--json")
                self.assertEqual(code, 1, jout)
                ua = {c["name"]: c for c in json.loads(jout)["checks"]}["user_aliases"]
                self.assertEqual(ua["status"], "fail")
                self.assertEqual(ua["aliases"], [])
        self.assertIn("secret", outside.read_text(encoding="utf-8"))

        # 2. Whitespace-only LOOM_AGENTS_FILE falls back to $HOME/.loom/agents.toml.
        home_agents = self.fake_home / ".loom" / "agents.toml"
        home_agents.parent.mkdir(parents=True, exist_ok=True)
        home_agents.write_bytes(b'\xef\xbb\xbf[agents]\nfast = "claude"\n[agents.tpl]\ncmd = "mycli --m {model} -p {prompt}"\n')
        os.environ["LOOM_AGENTS_FILE"] = "   "
        loaded = agents_mod.load_user_aliases()
        self.assertEqual(sorted(loaded), ["fast", "tpl"])
        code_ok, jout_ok, _ = self.run_loom("doctor", str(t), "--json")
        self.assertEqual(code_ok, 0, jout_ok)
        self.assertEqual({c["name"]: c for c in json.loads(jout_ok)["checks"]}["user_aliases"]["aliases"], ["fast", "tpl"])

        # Template {model} alias validates in doctor, requires model at runtime, and blocks {prompt} injection.
        with self.assertRaises(agents_mod.AgentError):
            agents_mod.resolve_specs("tpl")
        tpl_spec = agents_mod.resolve_specs("v2@tpl")[0]
        self.assertEqual(tpl_spec.cmd, ["mycli", "--m", "v2", "-p", "{prompt}"])
        self.assertEqual(tpl_spec.prompt_mode, "placeholder")
        for bad_spec in ("{prompt}@tpl", "{prompt}@agy", "sonnet@app", "bad\x00spec", "bad\r\n@openai", "bad\r\nmodel@openai"):
            with self.assertRaises(agents_mod.AgentError):
                agents_mod.resolve_specs(bad_spec)
        with self.assertRaises(agents_mod.AgentError):
            agents_mod._from_alias_table("myapi", {"api_base": "https://example.invalid/v1", "model": "m1"}, "evil\r\nm")
        for bad_raw in ([""], ["  "], ["echo", "a\x00b"], ["{prompt}"]):
            with self.assertRaises(agents_mod.AgentError):
                agents_mod.raw_command_spec(bad_raw)

        # Direct API/CLI alias table checks: model_override CRLF, malformed default model even with override,
        # and `{prompt}` in model_flag are all rejected.
        with self.assertRaises(agents_mod.AgentError):
            agents_mod.resolve_specs(
                "evil\r\nmodel@myapi",
                user_aliases={"myapi": {"api_base": "https://example.invalid/v1", "model": "m1"}},
            )
        for bad_model in (123, "", "a\nb"):
            with self.assertRaises(agents_mod.AgentError):
                agents_mod.resolve_specs(
                    "good@mycli",
                    user_aliases={"mycli": {"cmd": ["echo"], "model_flag": "-m", "model": bad_model}},
                )
            with self.assertRaises(agents_mod.AgentError):
                agents_mod.resolve_specs(
                    "good@myapi",
                    user_aliases={"myapi": {"api_base": "https://example.invalid/v1", "model": bad_model}},
                )
        with self.assertRaises(agents_mod.AgentError):
            agents_mod.resolve_specs(
                "m1@badflag",
                user_aliases={"badflag": {"cmd": ["echo"], "model_flag": "{prompt}"}},
            )

        # 3. Malformed, unknown-key, non-bool stdin, empty api_base, CRLF api_key, and circular aliases fail closed.
        bad_tomls = [
            ("non_dict_agents", "agents = 123\n"),
            ("scalar_alias", "bad = 123\n"),
            ("newline_alias_name", '["bad\\nname"]\ncmd = "echo hi"\n'),
            ("non_str_list", 'bad = ["claude", 123]\n'),
            ("empty_cmd_str", '[bad]\ncmd = "   "\n'),
            ("empty_cmd_list", '[bad]\ncmd = ["  "]\n'),
            ("int_cmd", "[bad]\ncmd = 123\n"),
            ("bad_shlex_cmd", '[bad]\ncmd = "echo \'unterminated"\n'),
            ("nul_cmd", '[bad]\ncmd = ["echo", "a\\u0000b"]\n'),
            ("prompt_in_bin", '[bad]\ncmd = ["{prompt}"]\n'),
            ("prompt_in_model_flag", '[bad]\ncmd = "echo hi"\nmodel_flag = "{prompt}"\n'),
            ("unknown_key", '[bad]\ncmd = "echo hi"\nenv = {A = "1"}\n'),
            ("non_bool_stdin", '[bad]\ncmd = "echo hi"\nstdin = "false"\n'),
            ("stdin_with_prompt", '[bad]\ncmd = "echo {prompt}"\nstdin = true\n'),
            ("empty_api_base", '[bad]\napi_base = ""\nmodel = "m1"\n'),
            ("crlf_api_key", '[bad]\napi_base = "https://example.invalid/v1"\nmodel = "m1"\napi_key = "sk-a\\r\\nX: 1"\n'),
            ("circular_model_alias", 'a = "m1@b"\nb = "m2@a"\n'),
            ("bad_max_tokens_with_secret", '[bad]\napi_base = "https://example.invalid/v1"\nmodel = "m1"\napi_key = "sk-secret-888"\nmax_tokens = 0\n'),
            ("non_toml_secret_url_redact", '[bad]\napi_base = "ftp://sk-secret-999@bad"\nmodel = "m1"\n'),
        ]
        bad_af = self.env_dir / "bad_cases.toml"
        os.environ["LOOM_AGENTS_FILE"] = str(bad_af)
        for label, body in bad_tomls:
            with self.subTest(case=label):
                bad_af.write_text(body, encoding="utf-8")
                with self.assertRaises(agents_mod.AgentError):
                    agents_mod.load_user_aliases()
                code_b, jout_b, _ = self.run_loom("doctor", str(t), "--json")
                self.assertEqual(code_b, 1, jout_b)
                self.assertNotIn("sk-secret-888", jout_b)
                self.assertNotIn("sk-secret-999", jout_b)
                ua_b = {c["name"]: c for c in json.loads(jout_b)["checks"]}["user_aliases"]
                self.assertEqual(ua_b["status"], "fail")
                if label == "bad_max_tokens_with_secret":
                    self.assertIn("max_tokens", ua_b["detail"])
                if label == "non_toml_secret_url_redact":
                    self.assertIn("invalid alias configuration", ua_b["detail"])
        bad_af.unlink(missing_ok=True)
        home_agents.unlink(missing_ok=True)

        # 4. Empty CLI --agent "" / --stepback-agent "" fails cleanly even when [agents] is configured.
        (t / "loom.toml").write_text(self.limits + '[agents]\nwork = "claude"\n', encoding="utf-8")
        self.ok("seal", "--home", str(t))
        for flag in ("--agent", "--stepback-agent", "--cleanup-agent"):
            rc_e, _out_e, err_e = self.run_loom("run", "--home", str(t), "--dry-run", flag, "")
            self.assertEqual(rc_e, 2, err_e)

    def _spawn_app_run(self, t: Path, *extra_args: str, stdin=subprocess.PIPE) -> subprocess.Popen:
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.Popen(
            [sys.executable, str(LOOM_SCRIPT), "run", "--home", str(t),
             "--pause", "0", "--max-cycles", "1", "--agent", "app", *extra_args],
            cwd=str(t), env=env, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
        )

    def _wait_app_prompt(self, proc: subprocess.Popen) -> bytes:
        assert proc.stdout is not None
        chunks = bytearray()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            rem = max(0.0, deadline - time.monotonic())
            ready, _, _ = select.select([proc.stdout], [], [], min(0.1, rem))
            if ready:
                part = proc.stdout.read(4096)
                if not part:
                    break
                chunks.extend(part)
                if b"then press Enter" in chunks:
                    break
            elif proc.poll() is not None:
                break
        return bytes(chunks)

    def _wait_and_read(
        self, proc: subprocess.Popen, prefix: bytes = b"", timeout: float = 10.0,
    ) -> tuple[int, str, str]:
        try:
            rc = proc.wait(timeout=timeout)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3.0)
            if proc.stdin is not None:
                proc.stdin.close()
        rem_out = proc.stdout.read() if proc.stdout is not None else b""
        err_bytes = proc.stderr.read() if proc.stderr is not None else b""
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        return rc, (prefix + rem_out).decode("utf-8", errors="replace"), err_bytes.decode("utf-8", errors="replace")

    def test_app_handoff_timeout_hours_stop_done_signals_and_symlink_stop(self):
        t = self.make_thread("t_app_live")

        # 1. --timeout expires promptly on silent open stdin without hanging.
        proc = self._spawn_app_run(t, "--timeout", "0.4")
        t0 = time.monotonic()
        rc, out, err = self._wait_and_read(proc)
        self.assertEqual(rc, 1, out + err)
        self.assertIn("timed out", out)
        self.assertLess(time.monotonic() - t0, 10.0)

        # 2. --hours expires promptly on silent open stdin with exit 0.
        proc = self._spawn_app_run(t, "--hours", "0.0001")
        rc, out, err = self._wait_and_read(proc)
        self.assertEqual(rc, 0, out + err)
        self.assertIn("hours are up", out)

        # 3. `loom stop` stops waiting --agent app promptly with exit 0.
        proc = self._spawn_app_run(t)
        pre = self._wait_app_prompt(proc)
        self.ok("stop", str(t))
        rc, out, err = self._wait_and_read(proc, pre)
        self.assertEqual(rc, 0, out + err)
        self.assertIn(".loom/STOP is present", out)

        # 4. External `loom done` in another terminal closes cycle promptly without pressing Enter.
        proc = self._spawn_app_run(t)
        pre = self._wait_app_prompt(proc)
        self.set_state(t, next_step="Next step after app handoff.")
        self.ok("done", "--home", str(t), "principle", "Closed from another terminal.")
        rc, out, err = self._wait_and_read(proc, pre)
        self.assertEqual(rc, 0, out + err)
        self.assertIn("cycle 1 closed (principle) [app,", out)

        # 5. SIGTERM and SIGINT both terminate --agent app cleanly with exit 0 and release lock.
        for sig, expected in ((signal.SIGTERM, "received SIGTERM"), (signal.SIGINT, "stopped by you")):
            with self.subTest(sig=sig.name):
                proc = self._spawn_app_run(t)
                pre = self._wait_app_prompt(proc)
                proc.send_signal(sig)
                rc, out, err = self._wait_and_read(proc, pre)
                self.assertEqual(rc, 0, out + err)
                self.assertIn(expected, out)
                self.assertIsNone(loom.running_info(loom.Thread(str(t))))

        # 6. Symlinked .loom/STOP planted mid-wait fails closed (exit 2) without touching external target.
        outside = self.env_dir / "outside_app_stop.txt"
        outside.write_text("KEEP", encoding="utf-8")
        proc = self._spawn_app_run(t)
        try:
            pre = self._wait_app_prompt(proc)
            (t / ".loom" / "STOP").symlink_to(outside)
            rc, out, err = self._wait_and_read(proc, pre)
            self.assertEqual(rc, 2, out + err)
            self.assertIn("symlink", err)
            self.assertEqual(outside.read_text(encoding="utf-8"), "KEEP")
        finally:
            (t / ".loom" / "STOP").unlink(missing_ok=True)

        # 7. Piped EOF stops cleanly and multi-cycle piped "\nq\n" does not over-read past cycle 1.
        proc_eof = self._spawn_app_run(t, stdin=subprocess.DEVNULL)
        out_eof_b, err_eof_b = proc_eof.communicate(timeout=10.0)
        out_eof = out_eof_b.decode("utf-8", errors="replace")
        err_eof = err_eof_b.decode("utf-8", errors="replace")
        self.assertEqual(proc_eof.returncode, 0, out_eof + err_eof)
        self.assertIn("EOF on stdin", out_eof)

        proc_multi = subprocess.Popen(
            [sys.executable, str(LOOM_SCRIPT), "run", "--home", str(t),
             "--pause", "0", "--max-cycles", "2", "--agent", "app"],
            cwd=str(t), env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        out_m, err_m = proc_multi.communicate(input="\nq\n", timeout=10.0)
        self.assertEqual(proc_multi.returncode, 0, out_m + err_m)
        self.assertEqual(out_m.count("starting app"), 2, out_m)
        self.assertIn("previous attempt ended without closing", out_m)
        self.assertIn("stopped: stopped by you.", out_m)

        # 8. _read_cooldown_entries ignores symlinked cooldown files, reads flat legacy JSON, and _retry_backoff accepts 0.
        now_ts = time.time()
        ext_cd = self.env_dir / "ext_cooldown.json"
        ext_cd.write_text(json.dumps({"openai": {"until": now_ts + 120.0, "hits": 2, "reason": "legacy 429"}}), encoding="utf-8")
        sym_cd = self.env_dir / "sym_cooldown.json"
        sym_cd.symlink_to(ext_cd)
        self.assertEqual(agents_mod._read_cooldown_entries(sym_cd), {})
        with mock.patch.dict(os.environ, {"LOOM_COOLDOWN_FILE": str(ext_cd), "LOOM_API_RETRY_DELAY": "0"}):
            active = agents_mod.active_cooldowns(now_ts=now_ts)
            self.assertIn("openai", active)
            self.assertEqual(active["openai"]["reason"], "legacy 429")
            self.assertEqual(agents_mod._retry_backoff(0), 0.0)


if __name__ == "__main__":
    unittest.main()
