"""Unit and integration tests for Loom v0.7.0 Core & Agents Slice.

Standard library only (Python 3.11+): python3 -W default -m unittest tests/test_v07_core.py -v
Covers:
  1. Version bump to 0.7.0 and verified CLI preset fidelity (`agy --mode accept-edits`,
     `{prompt}` placeholder preventing `-p` from swallowing `--model` on `agy`/`grok`/`dsh`)
  2. Transient HTTP retry in `_http_post_json` (retries 500/502/504/URLError/TimeoutError/
     ConnectionError up to 2 times; NEVER retries 4xx/429/503/529)
  3. Anthropic `max_tokens = 8192` default + optional `max_tokens` alias override & validation
  4. Real OpenAI + Anthropic token accounting (`tokens_in`/`tokens_out` in `RunResult`,
     `.loom/cycles.jsonl`, and `.loom/last_run.json`) with strict validation and env stripping
  5. Instant `stepback` code guard for API `write_file` (`LOOM_CYCLE_MODE=stepback`)
  6. `loom run --dry-run` (strictly read-only pre-flight check + exact exit codes 0/1/2)
  7. `loom up` failure-restart visibility (`(restarting after exit <rc>)`)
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
import textwrap
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"
LOOM_SCRIPT = SCRIPTS / "loom.py"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v07_core_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load("loom")
agents_mod = loom._agents
pool_mod = loom._pool

STATE_TPL = (
    "# State\n\n## Big picture\n{big}\n\n## Next\n{next}\n\n"
    "## Waiting on the researcher\n{asks}\n"
)


def _fake_http_response(payload: dict):
    raw = json.dumps(payload).encode("utf-8")

    class _Resp:
        def read(self):
            return raw

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    return _Resp()


def _http_err(code: int, body: str = "err", headers: dict | None = None) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://api.example/v1/chat/completions",
        code,
        body,
        headers or {},
        io.BytesIO(body.encode("utf-8")),
    )


class V07CoreBase(unittest.TestCase):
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


class TestVersionAndCliPresets(V07CoreBase):
    def test_version_is_0_7_0(self):
        semver = tuple(int(p) for p in loom.__version__.split("."))
        self.assertGreaterEqual(semver, (0, 7, 0))
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), f"loom {loom.__version__}")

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


class TestApiHardeningAndTokenTelemetry(V07CoreBase):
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


class TestRunDryRunAndUpRestartVisibility(V07CoreBase):
    def test_run_dry_run_is_read_only_and_enforces_exit_codes_0_1_2(self):
        pool_dir = Path(os.environ["LOOM_GPU_POOL_DIR"])
        t = self.make_thread(
            "t_dry",
            config_text=self.limits + '[cycle]\nauto_commit = true\nverify_cmd = "pytest -q"\n',
        )
        thread = loom.Thread(str(t))
        (thread.store / "STOP").write_text("keep me untouched\n", encoding="utf-8")
        snap_before = (thread.store / "snapshot.json").read_text(encoding="utf-8")
        store_before = sorted(p.name for p in thread.store.iterdir())

        os.environ["OPENAI_API_KEY"] = "sk-dry"
        agents_mod.record_cooldown("openai", seconds=45.0, reason="429")
        lease = pool_mod.acquire_static(["0"], pool_dir, {"thread": "sibling", "pid": 7777, "cycle": 1})
        self.addCleanup(lease.release)

        code, out = self.run_loom(
            "run", "--home", str(t), "--dry-run",
            "--agent", "openai,deepseek", "--gpu", "pool", "--gpu-pool", "0,1",
        )
        self.assertEqual(code, 0, out)
        self.assertIn("Dry run  t_dry (cycle 1, mode: work)", out)
        self.assertIn("Seal     sealed", out)
        self.assertIn("Budget   ok", out)
        self.assertIn("openai [cooldown ", out)
        self.assertIn("deepseek [unavailable (missing DEEPSEEK_API_KEY)]", out)
        self.assertIn("1/2 free; 0:sibling, 1:free", out)
        self.assertIn("verify_cmd=pytest -q, auto_commit=on", out)
        self.assertIn("Result   runnable", out)

        # Strictly read-only: STOP untouched, snapshot unchanged, zero run.lock / last_run.json created!
        self.assertTrue((thread.store / "STOP").is_file())
        self.assertEqual((thread.store / "snapshot.json").read_text(encoding="utf-8"), snap_before)
        self.assertEqual(sorted(p.name for p in thread.store.iterdir()), store_before)

        # Waiting thread is still runnable directly via `loom run --dry-run` -> exit 0.
        self.set_state(t, next_step="Wait for decision.", asks="Proceed with lr=1e-4?")
        self.ok("done", "--home", str(t), "waiting", "Paused waiting for researcher input.")
        code_w, out_w = self.run_loom("run", "--home", str(t), "--dry-run", "--agent", "openai")
        self.assertEqual(code_w, 0, out_w)

        # Unsealed thread -> exit 1 (blocked).
        t_uns = self.make_thread("t_dry_uns", seal=False)
        code_u, out_u = self.run_loom("run", "--home", str(t_uns), "--dry-run", "--agent", "openai")
        self.assertEqual(code_u, 1, out_u)
        self.assertIn("Seal     unsealed", out_u)
        self.assertIn("Blocked", out_u)

        # Finished thread with unchanged Next -> exit 1; updated Next -> exit 0.
        t_fin = self.make_thread("t_dry_fin")
        self.set_state(t_fin, next_step="None.")
        self.ok("done", "--home", str(t_fin), "finished", "Finished thread cleanly.")
        code_f1, out_f1 = self.run_loom("run", "--home", str(t_fin), "--dry-run", "--agent", "openai")
        self.assertEqual(code_f1, 1, out_f1)
        self.assertIn("already finished", out_f1)
        self.set_state(t_fin, next_step="Reopened extra check.")
        code_f2, out_f2 = self.run_loom("run", "--home", str(t_fin), "--dry-run", "--agent", "openai")
        self.assertEqual(code_f2, 0, out_f2)

        # Disk full without auto_clean_scratch -> exit 1; with auto_clean_scratch -> exit 0.
        t_disk = self.make_thread(
            "t_dry_disk",
            config_text="[resources]\ndisk_clean_at = 80\ndisk_stop_at = 90\nauto_clean_scratch = false\n",
        )
        loom.disk = lambda _p: (95, 2 ** 30)
        code_d1, out_d1 = self.run_loom("run", "--home", str(t_disk), "--dry-run", "--agent", "openai")
        self.assertEqual(code_d1, 1, out_d1)
        self.assertIn("disk is 95% full", out_d1)

        (t_disk / "loom.toml").write_text(
            "[resources]\ndisk_clean_at = 80\ndisk_stop_at = 90\nauto_clean_scratch = true\n",
            encoding="utf-8",
        )
        self.ok("seal", "--home", str(t_disk))
        code_d2, out_d2 = self.run_loom("run", "--home", str(t_disk), "--dry-run", "--agent", "openai")
        self.assertEqual(code_d2, 0, out_d2)
        loom.disk = lambda _p: (40, 500 * 2 ** 30)

        # Invalid agent / GPU config -> exit 2.
        code_bad_ag, _ = self.run_loom("run", "--home", str(t), "--dry-run", "--agent", "no-such-agent")
        self.assertEqual(code_bad_ag, 2)
        code_bad_gpu, _ = self.run_loom(
            "run", "--home", str(t), "--dry-run", "--agent", "openai", "--gpu", "pool:3", "--gpu-pool", "0,1",
        )
        self.assertEqual(code_bad_gpu, 2)

    def test_loom_up_surfaces_restarting_after_exit_note_on_dry_run_and_launch(self):
        ws = self.root / "ws_restart"
        ws.mkdir()
        t_failed = self.make_thread("ws_restart/t_failed")
        t_clean = self.make_thread("ws_restart/t_clean")

        # Cause a real exit-1 failure on t_failed so last_run.json records exit_code = 1.
        code, _ = self.run_loom(
            "run", "--home", str(t_failed), "--pause", "0", "--max-cycles", "1",
            "--", sys.executable, "-c", "pass",
        )
        self.assertEqual(code, 1)

        closer = self.env_dir / "up_restart_closer.py"
        closer.write_text(
            textwrap.dedent("""\
                import pathlib, subprocess, sys
                pathlib.Path("STATE.md").write_text(
                    "# State\\n\\n## Big picture\\nRecovered.\\n\\n## Next\\nNone.\\n\\n"
                    "## Waiting on the researcher\\nNothing.\\n", encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, sys.argv[1], "done", "finished", "Recovered and finished cleanly."],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )

        dry_out = self.ok(
            "up", str(ws), "--dry-run", "--pause", "0", "--max-cycles", "1",
            "--", sys.executable, str(closer), str(LOOM_SCRIPT),
        )
        self.assertIn("t_failed: would start", dry_out)
        self.assertIn("(restarting after exit 1)", dry_out)
        for line in dry_out.splitlines():
            if line.startswith("t_clean:"):
                self.assertNotIn("restarting after exit", line)

        up_out = self.ok(
            "up", str(ws), "--pause", "0", "--max-cycles", "1",
            "--", sys.executable, str(closer), str(LOOM_SCRIPT),
        )
        self.assertIn("(restarting after exit 1)", up_out)
        self.assertIn("Portfolio: started 2, skipped 0, failed 0.", up_out)

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if all(
                len(loom.Thread(str(f)).cycles()) == 1 and loom.running_info(loom.Thread(str(f))) is None
                for f in (t_failed, t_clean)
            ):
                break
            time.sleep(0.05)
        for f in (t_failed, t_clean):
            self.assertEqual(len(loom.Thread(str(f)).cycles()), 1)
            self.assertIsNone(loom.running_info(loom.Thread(str(f))))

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


if __name__ == "__main__":
    unittest.main()
