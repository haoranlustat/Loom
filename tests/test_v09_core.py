"""Unit and integration tests for Loom v0.9.0 Core & JSON CLI Track.

Standard library only (Python 3.11+): python3 -W default -m unittest tests/test_v09_core.py -v
Covers:
  1. Version bump to 0.9.0
  2. Optional line-range `read_file(path, start_line?, end_line?)` in agents.py
     (legacy compatibility, 1-based inclusive slicing, clamping, empty slices,
     parameter validation, binary/escape guards, MAX_FILE_BYTES cap, API loop use)
  3. `loom check --json` and `loom check --verify --json`
     (full schema, exit codes, unsealed/tampered/LOOM_IN_VERIFY=1 refusal,
     read-only .loom/ invariant, pass/fail/missing verify_cmd, budget failure)
  4. `loom status --json`
     (in-thread & out-of-thread, disk thresholds, thread quota on/off, GPUs,
     pool leases, CPU, agents, cooldowns, largest_folders with scratch marker)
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
    spec = importlib.util.spec_from_file_location(f"_test_v09_core_{name}", SCRIPTS / f"{name}.py")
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


class V09CoreBase(unittest.TestCase):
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


class TestVersionV09(V09CoreBase):
    def test_version_is_0_9_0(self):
        semver = tuple(int(p) for p in loom.__version__.split("."))
        self.assertGreaterEqual(semver, (0, 9, 0))
        res = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), f"loom {loom.__version__}")


class TestReadFileLineRange(V09CoreBase):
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


class TestCheckJson(V09CoreBase):
    EXPECTED_KEYS = {
        "thread", "ok", "sealed", "mode", "facts", "files", "max_files",
        "depth", "max_depth", "state_lines", "max_state_lines", "disk_pct",
        "clean_at", "stop_at", "thread_bytes", "thread_gb", "blocking",
        "untidy", "step_back_due", "finished",
    }

    def test_check_json_clean_unsealed_over_budget_and_stepback(self):
        # 1. Clean sealed thread with thread_gb quota enabled.
        cfg = (
            "[budget]\nfiles = 6\ndepth = 2\nstate_lines = 50\n"
            "[cycle]\nstep_back_every = 3\ndetail_streak = 2\n"
            "[resources]\ndisk_clean_at = 90\ndisk_stop_at = 95\nthread_gb = 2\n"
        )
        t = self.make_thread("t_chk_json", config_text=cfg)
        (t / "main.py").write_text("print('hi')\n", encoding="utf-8")
        code, out = self.run_loom("check", "--home", str(t), "--json")
        self.assertEqual(code, 0, out)
        data = json.loads(out)
        self.assertEqual(set(data.keys()), self.EXPECTED_KEYS)
        self.assertNotIn("verify", data)
        self.assertEqual(data["thread"], "t_chk_json")
        self.assertTrue(data["ok"])
        self.assertEqual(data["sealed"], "sealed")
        self.assertEqual(data["mode"], "work")
        self.assertEqual(data["files"], 1)
        self.assertEqual(data["max_files"], 6)
        self.assertEqual(data["depth"], 0)
        self.assertEqual(data["max_depth"], 2)
        self.assertGreater(data["state_lines"], 0)
        self.assertEqual(data["max_state_lines"], 50)
        self.assertEqual(data["disk_pct"], 40)
        self.assertEqual(data["clean_at"], 90)
        self.assertEqual(data["stop_at"], 95)
        self.assertIsInstance(data["thread_bytes"], int)
        self.assertEqual(data["thread_gb"], 2.0)
        self.assertEqual(data["blocking"], [])
        self.assertEqual(data["untidy"], [])
        self.assertIsNone(data["step_back_due"])
        self.assertFalse(data["finished"])

        # 2. Step-back due -> still exit 0, ok=True, mode="stepback".
        for idx in range(2):
            self.set_state(t, next_step=f"Detail step {idx + 1}.")
            self.ok("done", "--home", str(t), "detail", f"Ran detail step number {idx + 1} cleanly.")
        code_sb, out_sb = self.run_loom("check", "--home", str(t), "--json")
        self.assertEqual(code_sb, 0, out_sb)
        data_sb = json.loads(out_sb)
        self.assertTrue(data_sb["ok"])
        self.assertEqual(data_sb["mode"], "stepback")
        self.assertIsInstance(data_sb["step_back_due"], str)
        self.assertIn("detail", data_sb["step_back_due"])

        # 3. Over file budget -> exit 1, ok=False, mode="cleanup", untidy non-empty.
        for i in range(7):
            (t / f"extra_{i}.py").write_text("x = 1\n", encoding="utf-8")
        code_ov, out_ov = self.run_loom("check", "--home", str(t), "--json")
        self.assertEqual(code_ov, 1, out_ov)
        data_ov = json.loads(out_ov)
        self.assertFalse(data_ov["ok"])
        self.assertEqual(data_ov["mode"], "cleanup")
        self.assertEqual(data_ov["files"], 8)
        self.assertTrue(data_ov["untidy"])

        # 4. Unsealed thread -> exit 1, ok=False, sealed="unsealed", mode="stop".
        t_uns = self.make_thread("t_chk_uns_json", seal=False)
        code_u, out_u = self.run_loom("check", "--home", str(t_uns), "--json")
        self.assertEqual(code_u, 1, out_u)
        data_u = json.loads(out_u)
        self.assertFalse(data_u["ok"])
        self.assertEqual(data_u["sealed"], "unsealed")
        self.assertEqual(data_u["mode"], "stop")
        self.assertTrue(data_u["blocking"])

    def test_check_verify_json_security_exit_codes_and_read_only(self):
        # 1. Unsealed -> refuses verify_cmd, never runs it.
        t_uns = self.make_thread(
            "t_vj_uns",
            config_text=self.limits + '[cycle]\nverify_cmd = "touch scratch/pwn1.txt"\n',
            seal=False,
        )
        code_u, out_u = self.run_loom("check", "--home", str(t_uns), "--verify", "--json")
        self.assertEqual(code_u, 1, out_u)
        du = json.loads(out_u)
        self.assertFalse(du["ok"])
        self.assertEqual(du["verify"]["ran"], False)
        self.assertEqual(du["verify"]["ok"], False)
        self.assertIn("sealed", du["verify"]["detail"])
        self.assertFalse((t_uns / "scratch" / "pwn1.txt").exists())

        # 2. Tampered loom.toml -> refuses verify_cmd, never runs it.
        t_tamp = self.make_thread("t_vj_tamp")
        (t_tamp / "loom.toml").write_text(
            self.limits + '[cycle]\nverify_cmd = "touch scratch/pwn2.txt"\n',
            encoding="utf-8",
        )
        code_t, out_t = self.run_loom("check", "--home", str(t_tamp), "--verify", "--json")
        self.assertEqual(code_t, 1, out_t)
        dt = json.loads(out_t)
        self.assertFalse(dt["ok"])
        self.assertEqual(dt["sealed"], "changed")
        self.assertEqual(dt["verify"]["ran"], False)
        self.assertEqual(dt["verify"]["ok"], False)
        self.assertFalse((t_tamp / "scratch" / "pwn2.txt").exists())

        # 3. Sealed with NO verify_cmd configured -> verify.ok is None.
        t_none = self.make_thread("t_vj_none")
        code_n, out_n = self.run_loom("check", "--home", str(t_none), "--verify", "--json")
        self.assertEqual(code_n, 0, out_n)
        dn = json.loads(out_n)
        self.assertTrue(dn["ok"])
        self.assertEqual(dn["verify"]["ran"], False)
        self.assertIsNone(dn["verify"]["ok"])
        self.assertIn("No verify_cmd", dn["verify"]["detail"])

        # 4. Sealed with passing verify_cmd -> read-only on .loom/, ok=True, verify.ok=True.
        t_pass = self.make_thread(
            "t_vj_pass",
            config_text=self.limits + (
                f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, "-c", "print(\'OK_STDOUT\')"]\n'
            ),
        )
        store = loom.Thread(str(t_pass)).store
        before = {p.name: p.read_bytes() for p in store.iterdir() if p.is_file()}
        code_p, out_p = self.run_loom("check", "--home", str(t_pass), "--verify", "--json")
        self.assertEqual(code_p, 0, out_p)
        dp = json.loads(out_p)
        self.assertTrue(dp["ok"])
        self.assertEqual(dp["verify"]["ran"], True)
        self.assertEqual(dp["verify"]["ok"], True)
        after = {p.name: p.read_bytes() for p in store.iterdir() if p.is_file()}
        self.assertEqual(before, after)

        # 5. LOOM_IN_VERIFY=1 recursion guard -> refuses cleanly in JSON mode.
        os.environ["LOOM_IN_VERIFY"] = "1"
        try:
            code_r, out_r = self.run_loom("check", "--home", str(t_pass), "--verify", "--json")
        finally:
            os.environ.pop("LOOM_IN_VERIFY", None)
        self.assertEqual(code_r, 1, out_r)
        dr = json.loads(out_r)
        self.assertFalse(dr["ok"])
        self.assertEqual(dr["verify"]["ran"], False)
        self.assertEqual(dr["verify"]["ok"], False)
        self.assertIn("already running inside cycle.verify_cmd", dr["verify"]["detail"])

        # 6. Passing verify_cmd with budget problem -> exit 1, ok=False, verify.ok=True.
        for i in range(13):
            (t_pass / f"b{i}.py").write_text("x = 1\n", encoding="utf-8")
        code_pb, out_pb = self.run_loom("check", "--home", str(t_pass), "--verify", "--json")
        self.assertEqual(code_pb, 1, out_pb)
        dpb = json.loads(out_pb)
        self.assertFalse(dpb["ok"])
        self.assertEqual(dpb["verify"]["ran"], True)
        self.assertEqual(dpb["verify"]["ok"], True)
        self.assertTrue(dpb["untidy"])

        # 7. Failing verify_cmd -> exit 1, ok=False, verify.ran=True, verify.ok=False, detail captures error.
        t_fail = self.make_thread(
            "t_vj_fail",
            config_text=self.limits + (
                f'[cycle]\nverify_cmd = [{json.dumps(sys.executable)}, "-c", '
                '"import sys; print(\'BAD_LOSS_NAN\'); sys.exit(2)"]\n'
            ),
        )
        code_f, out_f = self.run_loom("check", "--home", str(t_fail), "--verify", "--json")
        self.assertEqual(code_f, 1, out_f)
        df = json.loads(out_f)
        self.assertFalse(df["ok"])
        self.assertEqual(df["verify"]["ran"], True)
        self.assertEqual(df["verify"]["ok"], False)
        self.assertIn("BAD_LOSS_NAN", df["verify"]["detail"])


class TestStatusJson(V09CoreBase):
    def test_status_json_outside_and_inside_thread(self):
        # 1. Outside any thread (plain directory).
        plain = self.root / "plain_dir"
        plain.mkdir()
        (plain / "scratch").mkdir()
        (plain / "scratch" / "blob.bin").write_bytes(b"0" * 2048)
        code_out, out_out = self.run_loom("status", "--home", str(plain), "--json")
        self.assertEqual(code_out, 0, out_out)
        d_out = json.loads(out_out)
        self.assertEqual(
            set(d_out.keys()),
            {"root", "has_thread", "disk", "thread", "gpus", "pool", "cpu", "agents", "cooldowns", "largest_folders"},
        )
        self.assertEqual(Path(d_out["root"]).resolve(), plain.resolve())
        self.assertFalse(d_out["has_thread"])
        self.assertIsNone(d_out["thread"])
        self.assertEqual(d_out["disk"]["used_pct"], 40)
        self.assertEqual(d_out["disk"]["free_bytes"], 500 * 2 ** 30)
        self.assertEqual(d_out["disk"]["status"], "fine")
        self.assertIsInstance(d_out["agents"], list)
        self.assertIn("cores", d_out["cpu"])
        self.assertTrue(any(f["name"] == "scratch" and f["scratch"] is True for f in d_out["largest_folders"]))

        # 2. Inside a thread with thread_gb > 0, mocked GPUs, active pool lease, and cooldown.
        cfg = (
            "[resources]\ndisk_clean_at = 35\ndisk_stop_at = 90\n"
            "thread_gb = 1\ngpu_pool = \"0,1\"\n"
        )
        t = self.make_thread("t_stat", config_text=cfg)
        (t / "scratch" / "tmp.bin").write_bytes(b"x" * 4096)
        (t / "data").mkdir(exist_ok=True)
        (t / "data" / "ds.bin").write_bytes(b"y" * 1024)

        loom.gpus = lambda: [{"index": "0", "busy": 15, "used": 1024 * 2 ** 20, "total": 24576 * 2 ** 20}]
        pool_dir = pool_mod.default_pool_dir(t)
        lease = pool_mod.acquire_static(["0"], pool_dir, {"thread": "t_stat", "pid": os.getpid(), "cycle": 1})
        try:
            agents_mod.record_cooldown("openai", seconds=120.0, reason="HTTP 429")
            code_in, out_in = self.run_loom("status", "--home", str(t), "--json")
        finally:
            lease.release()

        self.assertEqual(code_in, 0, out_in)
        d_in = json.loads(out_in)
        self.assertTrue(d_in["has_thread"])
        self.assertEqual(d_in["disk"]["status"], "clean up first")
        self.assertEqual(d_in["disk"]["clean_at"], 35)
        self.assertEqual(d_in["disk"]["stop_at"], 90)
        self.assertIsNotNone(d_in["thread"])
        self.assertEqual(d_in["thread"]["limit_gb"], 1.0)
        self.assertEqual(d_in["thread"]["status"], "fine")
        self.assertGreater(d_in["thread"]["bytes"], 4096)
        self.assertEqual(len(d_in["gpus"]), 1)
        self.assertEqual(d_in["gpus"][0]["index"], "0")
        self.assertIn("0", d_in["pool"])
        self.assertEqual(d_in["pool"]["0"]["mode"], "static")
        self.assertIsNone(d_in["pool"]["1"])
        self.assertIn("openai", d_in["cooldowns"])
        names = {f["name"]: f for f in d_in["largest_folders"]}
        self.assertIn("scratch", names)
        self.assertTrue(names["scratch"]["scratch"])
        self.assertIn("data", names)
        self.assertFalse(names["data"]["scratch"])

        # 3. Inside a thread with thread_gb = 0 -> thread is None (zero quota overhead).
        t0 = self.make_thread("t_stat0", config_text=self.limits + "thread_gb = 0\n")
        code_0, out_0 = self.run_loom("status", "--home", str(t0), "--json")
        self.assertEqual(code_0, 0, out_0)
        self.assertIsNone(json.loads(out_0)["thread"])

        # 4. Nonexistent --home raises clean LoomError (exit 2), never raw FileNotFoundError traceback.
        missing = self.root / "does_not_exist_status"
        res_missing = subprocess.run(
            [sys.executable, str(LOOM_SCRIPT), "status", "--home", str(missing), "--json"],
            capture_output=True, text=True,
        )
        self.assertEqual(res_missing.returncode, 2)
        self.assertIn("folder not found", res_missing.stderr)


if __name__ == "__main__":
    unittest.main()
