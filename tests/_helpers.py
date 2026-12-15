"""Shared stdlib-only test harness for the Loom test suite.

Loads Loom's core script and sibling modules once so all 6 domain-aligned test
modules share identical module references, isolated temporary environments, and
clean tearDown guarantees without touching `~/.loom`, `~/.claude`, or `/tmp`.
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
import unittest
import urllib.error
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"
LOOM_SCRIPT = SCRIPTS / "loom.py"
HOOKS_SCRIPT = SCRIPTS / "hooks.py"
INSTALL_SCRIPT = REPO_ROOT / "install.sh"
PORTFOLIO_RUN_SH = REPO_ROOT / "examples" / "portfolio" / "run.sh"

STATE_TPL = (
    "# State\n\n## Big picture\n{big}\n\n## Next\n{next}\n\n"
    "## Waiting on the researcher\n{asks}\n"
)
STATE = "# State\n\n## Big picture\nOn track.\n\n## Next\n{next}\n\n## Waiting on the researcher\n{asks}\n"
METRICS_JSON = '{\n  "acc_new": 0.8412,\n  "acc_old": 0.8382,\n  "seeds": [0, 1, 2]\n}\n'

AGENT = r"""
import pathlib, subprocess, sys
loom, mode = sys.argv[1], sys.argv[2]
pathlib.Path("prompt.txt").write_text(sys.argv[-1])
if mode == "silent":
    sys.exit(0)
log = pathlib.Path(".loom/cycles.jsonl")
done = len(log.read_text().splitlines()) if log.exists() else 0
brief = subprocess.run([sys.executable, loom, "brief"], capture_output=True, text=True).stdout
kind = "stepback" if "This cycle: step back" in brief else "principle"
if mode == "finish" and done == 2:
    kind = "finished"
pathlib.Path("STATE.md").write_text(
    "# State\n\n## Big picture\nOn track.\n\n## Next\nStep %d.\n\n"
    "## Waiting on the researcher\nNothing.\n" % (done + 2))
subprocess.run([sys.executable, loom, "done", kind, "Took the next step toward the goal."],
               capture_output=True)
"""

SMART_AGENT = r"""
import os, pathlib, subprocess, sys, time
loom, mode = sys.argv[1], sys.argv[2]
prompt = sys.argv[-1]
attempts = pathlib.Path("scratch/attempts.log")
attempts.parent.mkdir(exist_ok=True)
count = len(attempts.read_text().splitlines()) if attempts.exists() else 0
with attempts.open("a") as h:
    h.write(f"{mode}|{os.environ.get('LOOM_CYCLE_AGENT','')}|{os.environ.get('CUDA_VISIBLE_DEVICES','')}\n")
pathlib.Path(f"scratch/prompt_{count}.txt").write_text(prompt)

if mode == "fail":
    sys.exit(1)
if mode == "sleep":
    time.sleep(5)
    sys.exit(0)
if mode == "nudge_once" and count == 0:
    sys.exit(0)
if mode == "slow_step":
    time.sleep(0.25)

log = pathlib.Path(".loom/cycles.jsonl")
done = len(log.read_text().splitlines()) if log.exists() else 0
brief = subprocess.run([sys.executable, loom, "brief"], capture_output=True, text=True).stdout
kind = "stepback" if "This cycle: step back" in brief else "principle"
pathlib.Path("STATE.md").write_text(
    "# State\n\n## Big picture\nOn track.\n\n## Next\nStep %d after %s.\n\n"
    "## Waiting on the researcher\nNothing.\n" % (done + 2, mode))
subprocess.run([sys.executable, loom, "done", kind, f"Completed step {done + 1} via {mode}."],
               check=True, capture_output=True)
"""

_ISOLATED_ENV_KEYS = (
    "LOOM_HOME",
    "LOOM_NOW",
    "LOOM_GPU",
    "LOOM_GPU_POOL",
    "LOOM_COOLDOWN_SECONDS",
    "LOOM_AGENTS_FILE",
    "LOOM_GPU_IGNORE_UTIL",
    "LOOM_CYCLE_STARTED",
    "LOOM_CYCLE_GPU",
    "LOOM_CYCLE_AGENT",
    "LOOM_CYCLE_MODE",
    "LOOM_CYCLE_TOKENS_IN",
    "LOOM_CYCLE_TOKENS_OUT",
    "LOOM_IN_VERIFY",
    "LOOM_SCRATCH",
    "LOOM_ROOT",
    "LOOM_API_BASE",
    "LOOM_API_KEY",
    "CODEX_HOME",
)


def _load_loom():
    existing = sys.modules.get("_loom_test_core")
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location("_loom_test_core", LOOM_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loom = _load_loom()
ops_mod = loom._ops
pool_mod = loom._pool
agents_mod = loom._agents
hooks_mod = loom._hooks
claims_mod = loom._claims


def git_cmd(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )


def fake_http_response(body: dict):
    raw = json.dumps(body).encode("utf-8")

    class _Resp:
        def read(self):
            return raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    return _Resp()


def http_err(code: int, body: str = "error", headers: dict | None = None) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://api.example.com/v1/chat/completions",
        code=code,
        msg=f"HTTP {code}",
        hdrs=headers or {},
        fp=io.BytesIO(body.encode("utf-8")),
    )


class LoomTestBase(unittest.TestCase):
    limits = "[resources]\ndisk_clean_at = 101\ndisk_stop_at = 101\n"
    isolate_agents_file = False
    isolate_home = False
    strip_api_keys = False
    resolve_paths = False

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env_tmp = tempfile.TemporaryDirectory()
        raw_root = Path(self._tmp.name)
        raw_env = Path(self._env_tmp.name)
        self.root = raw_root.resolve() if self.resolve_paths else raw_root
        self.env_dir = raw_env.resolve() if self.resolve_paths else raw_env
        self._cwd = os.getcwd()
        self._env_backup = dict(os.environ)
        os.chdir(self.root)
        for key in _ISOLATED_ENV_KEYS:
            os.environ.pop(key, None)
        if self.strip_api_keys:
            for key in ("DEEPSEEK_API_KEY", "XAI_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
                os.environ.pop(key, None)
        if self.isolate_home:
            self.fake_home = self.env_dir / "home"
            self.fake_home.mkdir(parents=True, exist_ok=True)
            os.environ["HOME"] = str(self.fake_home)
        os.environ["LOOM_COOLDOWN_FILE"] = str(self.env_dir / "cooldown.json")
        os.environ["LOOM_GPU_POOL_DIR"] = str(self.env_dir / "gpus")
        if self.isolate_agents_file:
            os.environ["LOOM_AGENTS_FILE"] = str(self.env_dir / "agents.toml")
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

    def ok(self, *argv) -> str:
        code, output = self.run_loom(*argv)
        self.assertEqual(code, 0, output)
        return output

    def make_thread(
        self,
        name: str | None = None,
        *,
        parent: Path | None = None,
        config_text: str | None = None,
        seal: bool = True,
    ) -> Path:
        base = parent if parent is not None else self.root
        folder = (base / name) if name else base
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

    def set_state(self, folder: Path, *, big="On track.", next_step: str | None = None, asks="Nothing."):
        self.steps += 1
        nxt = f"Step {self.steps}." if next_step is None else next_step
        (folder / "STATE.md").write_text(STATE_TPL.format(big=big, next=nxt, asks=asks), encoding="utf-8")

    def init_git_repo(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        git_cmd(folder, "init")
        git_cmd(folder, "config", "user.name", "Researcher")
        git_cmd(folder, "config", "user.email", "researcher@example.com")
        git_cmd(folder, "config", "commit.gpgsign", "false")

    def make_closer(self, name: str, *, kind: str = "principle", sleep_s: float = 0.0) -> Path:
        script = self.env_dir / f"{name}.py"
        if kind == "finished":
            next_expr = "'None.'"
            asks_expr = "'Nothing.'"
        elif kind == "waiting":
            next_expr = "f'Wait step {n}.'"
            asks_expr = "'Need researcher decision.'"
        else:
            next_expr = "f'Next step {n + 1}.'"
            asks_expr = "'Nothing.'"
        script.write_text(
            textwrap.dedent(f"""\
                import pathlib, subprocess, sys, time
                if {sleep_s} > 0:
                    time.sleep({sleep_s})
                log = pathlib.Path(".loom/cycles.jsonl")
                n = len(log.read_text(encoding="utf-8").splitlines()) + 1 if log.exists() else 1
                pathlib.Path("STATE.md").write_text(
                    f"# State\\n\\n## Big picture\\nCompleted cycle {{n}}.\\n\\n"
                    f"## Next\\n" + ({next_expr}) + "\\n\\n"
                    f"## Waiting on the researcher\\n" + ({asks_expr}) + "\\n",
                    encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, sys.argv[1], "done", {kind!r}, f"Closed cycle {{n}} via {name}."],
                    check=True, capture_output=True,
                )
            """),
            encoding="utf-8",
        )
        return script


class LoomOpsTestBase(LoomTestBase):
    """Base for ops/CLI tests expecting 3-tuple `(code, stdout, stderr)` from `run_loom`."""
    isolate_agents_file = True
    isolate_home = True
    strip_api_keys = True
    resolve_paths = True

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


class ClaimCase(unittest.TestCase):
    """Base for standalone claims-store tests."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env_tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._cwd = os.getcwd()
        os.chdir(self.root)
        self._saved_loom_env = {
            k: os.environ.get(k)
            for k in ("LOOM_COOLDOWN_FILE", "LOOM_GPU_POOL_DIR", "LOOM_HOME", "LOOM_NOW")
        }
        os.environ["LOOM_COOLDOWN_FILE"] = str(Path(self._env_tmp.name) / "cooldown.json")
        os.environ["LOOM_GPU_POOL_DIR"] = str(Path(self._env_tmp.name) / "gpus")
        for name in ("LOOM_HOME", "LOOM_NOW"):
            os.environ.pop(name, None)
        (self.root / "metrics.json").write_text(METRICS_JSON, encoding="utf-8")
        self.ok("init")

    def tearDown(self):
        os.chdir(self._cwd)
        for key, val in self._saved_loom_env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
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

    def file(self, body, name="draft.toml"):
        (self.root / name).write_text(body, encoding="utf-8")
        return name

    def refused(self, command, body, fragment):
        code, output = self.run_loom(command, self.file(body))
        self.assertEqual(code, 1, output)
        self.assertIn(fragment, output)

    def judge(self, template, claim):
        return self.ok("verdict", self.file(template.format(c=claim), "v.toml"))


class ThreadCase(ClaimCase):
    """Base for core sealed-thread lifecycle tests."""
    limits = ""

    def setUp(self):
        super().setUp()
        (self.root / "metrics.json").unlink()
        self._probes = (loom.disk, loom.gpus)
        loom.disk = lambda path: (40, 500 * 2 ** 30)
        loom.gpus = lambda: []
        charter = re.sub(r"<[^>]+>", "A sentence the researcher wrote.", loom.CHARTER_TEMPLATE)
        (self.root / "CHARTER.md").write_text(charter, encoding="utf-8")
        if self.limits:
            (self.root / "loom.toml").write_text(self.limits, encoding="utf-8")
        self.ok("seal")
        self.steps = 0

    def tearDown(self):
        loom.disk, loom.gpus = self._probes
        super().tearDown()

    def plan(self, asks="Nothing."):
        self.steps += 1
        (self.root / "STATE.md").write_text(STATE.format(next=f"Step {self.steps}.", asks=asks), encoding="utf-8")

    def cycle(self, kind, note="Ran the experiment the charter asks for."):
        self.plan()
        return self.ok("done", kind, note)

    def no(self, *argv, says):
        code, output = self.run_loom(*argv)
        self.assertEqual(code, 1, output)
        self.assertIn(says, output)
        return output
