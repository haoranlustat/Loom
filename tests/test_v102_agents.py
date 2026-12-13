"""Regression tests for Loom v1.0.2 agent security & reliability fixes in `skills/loom/scripts/agents.py`.

Standard library only (Python 3.11+):
  python3 -W default -m unittest tests/test_v102_agents.py -v

Covers all v1.0.2 Track A findings:
  - P1 #1: HTTP/HTTPS URL scheme enforcement (`_validate_http_url`, `_is_local_url`,
           `resolve_specs`, `_from_alias_table`, `_http_post_json`) blocking `file://` local reads
  - P1 #2: Malformed HTTP 200 payload safety (non-UTF-8 body, non-dict JSON, null/list `message`,
           non-list `tool_calls`, non-dict Anthropic payload)
  - P1 #3b: Non-regular file / FIFO refusal in `_validate_write_target` & `_exec_tool` (`os.mkfifo`)
  - P1 #5a: Non-UTF-8 corrupt metadata resilience (`cooldown.json` -> `{}`, `agents.toml` -> `AgentError`)
  - P1 #7: `parse_retry_after("inf"/"nan")` -> `None` and `MAX_COOLDOWN_SECONDS` clock-skew clamp
  - P2 #2: `_atomic_write_json` thread-unique temp filename (`threading.get_ident()`)
  - P2 #3: Circular `model@alias` cycle detection (`circular agent alias` while preserving built-in override)
"""
from __future__ import annotations

import http.server
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v102_agents_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


agents = _load("agents")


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


class TestV102AgentsHardening(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
