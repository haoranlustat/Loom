"""Tests for Loom v1.0.0 shell guard hardening in `skills/loom/scripts/hooks.py`.

Standard library only (Python 3.11+):
  python3 -W default -m unittest tests/test_v10_hooks.py -v

Covers all 3 hardened shell bypass classes across Claude Code, Codex, and Antigravity:
  1. Wrapper command unwrapping (`env`, `command`, `exec`, `nice`, `nohup`, `timeout`, `sudo`,
     chained wrappers, `env -C`, `env -S`, `sudo -D`, and benign `command -v`)
  2. In-place editor flag completeness (`sed --in-place`, `sed --in-place=.bak`, `sed -ni`,
     `sed -Ei`, `perl -pi`, `perl -pie`, `perl -i.bak`, `awk -i inplace`, `gawk --include=inplace`,
     while allowing read-only `sed`/`perl`/`awk` without in-place flags)
  3. Destructive `git` guards (`git rm`, `git mv`, `git checkout`, `git restore`, `git clean`,
     `git reset --hard`, `git -C <dir>`, `--work-tree=...`, hardlinks/symlinks, parent-repo
     `git -C .. reset --hard`, while allowing benign `git status`/`diff`/`log`/`add`/`commit`/
     `checkout -b`/`checkout main`/`checkout -- train.py`/`restore train.py`/`clean -nd`/`clean -fd scratch`)
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "skills" / "loom" / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_v10_hooks_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


import sys  # noqa: E402

loom = _load("loom")
hooks_mod = loom._hooks


class TestV10ShellGuardHardening(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
