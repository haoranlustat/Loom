"""Heterogeneous agent runners for Loom: CLIs, direct APIs, and GUI app handoff.

Standard library only, Python 3.11+. Lets one researcher switch freely across
Claude Code (CLI or App), Codex, Antigravity, Grok Build, DeepSeek Harness,
direct model APIs (DeepSeek, xAI, OpenAI, Gemini, Anthropic, OpenAI-compatible),
or custom shell commands — per thread, per cycle role, or as a fallback chain.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


class AgentError(Exception):
    pass


# Built-in CLI harnesses: name -> (binary, base_args, model_flag, prompt_mode)
# prompt_mode: "stdin" (pipe prompt to stdin), "stdin_dash" (append "-" and pipe),
#              "arg" (append prompt as final positional argument).
CLI_PRESETS: dict[str, tuple[str, list[str], str, str]] = {
    "claude": (
        "claude",
        ["-p", "--permission-mode", "acceptEdits",
         "--allowedTools", "Bash,Read,Edit,Write,Glob,Grep",
         "--no-session-persistence"],
        "--model",
        "stdin",
    ),
    "codex": (
        "codex",
        ["exec", "--sandbox", "workspace-write", "--skip-git-repo-check", "--ephemeral"],
        "-m",
        "stdin_dash",
    ),
    "agy": ("agy", ["-p"], "--model", "arg"),
    "antigravity": ("agy", ["-p"], "--model", "arg"),
    "grok": ("grok", ["-p"], "--model", "arg"),
    "dsh": ("dsh", ["-p"], "--model", "arg"),
    "deepseek-harness": ("dsh", ["-p"], "--model", "arg"),
}

# Built-in zero-dependency direct API presets: name -> (env_key, base_url, default_model, style)
API_PRESETS: dict[str, tuple[str, str, str, str]] = {
    "deepseek": ("DEEPSEEK_API_KEY", "https://api.deepseek.com/v1", "deepseek-chat", "openai"),
    "xai": ("XAI_API_KEY", "https://api.x.ai/v1", "grok-3", "openai"),
    "grok-api": ("XAI_API_KEY", "https://api.x.ai/v1", "grok-3", "openai"),
    "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1", "gpt-4o", "openai"),
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai",
               "gemini-2.5-flash", "openai"),
    "anthropic": ("ANTHROPIC_API_KEY", "https://api.anthropic.com/v1",
                  "claude-sonnet-4-20250514", "anthropic"),
    "api": ("LOOM_API_KEY", "https://api.openai.com/v1", "gpt-4o", "openai"),
}

API_HINTS = {
    "grok": "for xAI API instead of Grok Build CLI, use --agent xai with XAI_API_KEY",
    "dsh": "for DeepSeek API instead of DeepSeek Harness CLI, use --agent deepseek with DEEPSEEK_API_KEY",
    "deepseek-harness": "for DeepSeek API, use --agent deepseek with DEEPSEEK_API_KEY",
}

MAX_FILE_BYTES = 32768
MAX_OUTPUT_CHARS = 16384
DEFAULT_API_TURNS = 24
PROTECTED_FILES = {"CHARTER.md", "loom.toml"}
PROTECTED_FILES_LOWER = {name.lower() for name in PROTECTED_FILES}
POSIX_SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}


@dataclass
class AgentSpec:
    label: str
    kind: str  # "cli" | "api" | "app" | "raw"
    cmd: list[str] = field(default_factory=list)
    prompt_mode: str = "arg"  # "arg" | "stdin" | "stdin_dash" | "placeholder"
    add_cd_flag: str = ""     # e.g. "-C" for codex exec
    api_base: str = ""
    api_model: str = ""
    api_key_env: str = ""
    api_key: str = ""
    api_style: str = "openai"  # "openai" | "anthropic"
    max_turns: int = DEFAULT_API_TURNS


@dataclass
class RunResult:
    ok: bool
    reason: str = ""
    unavailable: bool = False  # binary or API key missing (never ran)
    stopped: bool = False      # user requested stop (e.g. GUI app handoff)


def load_user_aliases() -> dict:
    raw = os.environ.get("LOOM_AGENTS_FILE")
    path = Path(raw).expanduser() if raw else Path.home() / ".loom" / "agents.toml"
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise AgentError(f"{path} is not valid TOML: {exc}")
    if isinstance(data.get("agents"), dict) and len(data) == 1:
        return data["agents"]
    return data


def _split_specs(raw: str | list[str]) -> list[str]:
    if isinstance(raw, list):
        items = [str(part).strip() for part in raw]
    else:
        items = [part.strip() for part in str(raw).split(",")]
    cleaned = [item for item in items if item]
    if not cleaned:
        raise AgentError("empty agent specification")
    return cleaned


def resolve_specs(
    spec: str | list[str],
    thread_agents: dict | None = None,
    user_aliases: dict | None = None,
) -> list[AgentSpec]:
    """Expand a spec string or fallback list into concrete AgentSpec entries."""
    aliases: dict = {}
    if user_aliases is None:
        aliases.update(load_user_aliases())
    else:
        aliases.update(user_aliases)
    if thread_agents:
        aliases.update(thread_agents)

    out: list[AgentSpec] = []

    def expand(item: str, seen: frozenset[str], model_override: str | None = None) -> None:
        token = item.strip()
        if not token:
            raise AgentError("empty agent specification")
        if token in aliases:
            if token in seen:
                raise AgentError(f"circular agent alias: {token}")
            entry = aliases[token]
            if isinstance(entry, str):
                for sub in _split_specs(entry):
                    expand(sub, seen | {token}, model_override)
                return
            if isinstance(entry, list):
                for sub in _split_specs(entry):
                    expand(sub, seen | {token}, model_override)
                return
            if isinstance(entry, dict):
                out.append(_from_alias_table(token, entry, model_override))
                return
            raise AgentError(f"invalid agent alias {token!r}")

        if "@" in token:
            raw_model, raw_provider = token.rsplit("@", 1)
            if not raw_model.strip() or not raw_provider.strip():
                raise AgentError(f"invalid model@provider spec: {token!r}")
            local_model, provider = raw_model.strip(), raw_provider.strip()
        else:
            local_model, provider = None, token
        model = model_override or local_model
        provider_key = provider.lower()

        if provider in aliases and provider not in seen:
            expand(provider, seen | {token}, model)
            return

        if provider_key == "app":
            out.append(AgentSpec(label="app", kind="app"))
            return

        if provider_key in CLI_PRESETS:
            binary, base_args, model_flag, pmode = CLI_PRESETS[provider_key]
            cmd = [binary, *base_args]
            if model:
                cmd.extend([model_flag, model])
            label = f"{model}@{provider_key}" if model else provider_key
            out.append(AgentSpec(
                label=label, kind="cli", cmd=cmd, prompt_mode=pmode,
                add_cd_flag="-C" if provider_key == "codex" else "",
            ))
            return

        if provider_key in API_PRESETS:
            env_key, default_base, default_model, style = API_PRESETS[provider_key]
            if provider_key == "api":
                base = os.environ.get("LOOM_API_BASE", "").strip() or default_base
                chosen_model = model or os.environ.get("LOOM_MODEL", "").strip() or default_model
            else:
                base = default_base
                chosen_model = model or default_model
            label = f"{chosen_model}@{provider_key}" if model else provider_key
            out.append(AgentSpec(
                label=label, kind="api", api_base=base, api_model=chosen_model,
                api_key_env=env_key, api_style=style,
            ))
            return

        raise AgentError(
            f"unknown agent {token!r}. Use claude, codex, agy, grok, dsh, "
            "deepseek, xai, openai, gemini, anthropic, api, app, "
            "model@provider (e.g. sonnet@claude), a fallback list (claude,codex), "
            "or a raw command after `--`."
        )

    for item in _split_specs(spec):
        expand(item, frozenset())
    return out


def _from_alias_table(name: str, entry: dict, model_override: str | None) -> AgentSpec:
    if "cmd" in entry:
        raw_cmd = entry["cmd"]
        cmd = shlex.split(raw_cmd) if isinstance(raw_cmd, str) else [str(x) for x in raw_cmd]
        if not cmd:
            raise AgentError(f"agent alias {name!r}: `cmd` must not be empty")
        default_model = str(entry.get("model") or "").strip() or None
        chosen_model = model_override or default_model
        has_model_placeholder = any("{model}" in part for part in cmd)
        if has_model_placeholder:
            if not chosen_model:
                raise AgentError(
                    f"agent alias {name!r} requires a model "
                    f"(use model@{name} or set `model` in its config)"
                )
            cmd = [part.replace("{model}", chosen_model) for part in cmd]
        elif chosen_model:
            if entry.get("model_flag"):
                cmd.extend([str(entry["model_flag"]), chosen_model])
            elif model_override:
                raise AgentError(
                    f"agent alias {name!r} does not accept a model override "
                    "(add `model_flag` or `{model}` in its config)"
                )
        if entry.get("stdin"):
            pmode = "stdin"
        elif any("{prompt}" in part for part in cmd):
            pmode = "placeholder"
        else:
            pmode = "arg"
        label = f"{model_override}@{name}" if model_override else name
        return AgentSpec(label=label, kind="cli", cmd=cmd, prompt_mode=pmode)
    if "api_base" in entry or "model" in entry:
        style = str(entry.get("style", "openai")).strip().lower()
        if style not in ("openai", "anthropic"):
            raise AgentError(f"agent alias {name!r}: `style` must be 'openai' or 'anthropic'")
        default_base = "https://api.anthropic.com/v1" if style == "anthropic" \
            else "https://api.openai.com/v1"
        api_base = str(entry.get("api_base") or default_base)
        if "key_env" in entry and entry["key_env"] is not None:
            key_env = str(entry["key_env"]).strip()
        elif _is_local_url(api_base):
            key_env = ""  # never leak a cloud LOOM_API_KEY to localhost endpoints
        else:
            key_env = "LOOM_API_KEY"
        raw_turns = entry.get("max_turns", DEFAULT_API_TURNS)
        if isinstance(raw_turns, bool) or not isinstance(raw_turns, int) or raw_turns < 1:
            raise AgentError(f"agent alias {name!r}: `max_turns` must be an integer >= 1")
        return AgentSpec(
            label=f"{model_override}@{name}" if model_override else name,
            kind="api",
            api_base=api_base,
            api_model=model_override or str(entry.get("model") or "gpt-4o"),
            api_key_env=key_env,
            api_key=str(entry.get("api_key") or ""),
            api_style=style,
            max_turns=raw_turns,
        )
    raise AgentError(f"agent alias {name!r} must set `cmd` or `api_base`/`model`")


def raw_command_spec(command: list[str]) -> AgentSpec:
    if not command:
        raise AgentError("give an agent with --agent NAME or after --, for example: "
                         "loom run --agent claude")
    pmode = "placeholder" if any("{prompt}" in part for part in command) else "arg"
    return AgentSpec(label=Path(command[0]).name, kind="raw", cmd=list(command), prompt_mode=pmode)


def available_summary() -> list[str]:
    """List built-in CLI and API agents currently ready in this environment."""
    ready: list[str] = []
    for name in ("claude", "codex", "agy", "grok", "dsh"):
        binary = CLI_PRESETS[name][0]
        if shutil.which(binary):
            ready.append(name)
    for name in ("deepseek", "xai", "openai", "gemini", "anthropic"):
        env_key = API_PRESETS[name][0]
        if os.environ.get(env_key, "").strip():
            ready.append(f"{name}(api)")
    api_base = os.environ.get("LOOM_API_BASE", "").strip()
    api_key = os.environ.get("LOOM_API_KEY", "").strip()
    if api_key or (api_base and _is_local_url(api_base)):
        ready.append("api")
    ready.append("app")
    return ready


# ---------------------------------------------------------------------------
# subprocess execution with process-group timeout and clean cancellation
# ---------------------------------------------------------------------------

def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def _close_pipes(proc: subprocess.Popen) -> None:
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _run_subprocess(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    *,
    stdin_text: str | None = None,
    timeout: float | None = None,
    capture: bool = False,
    devnull_stdin: bool = False,
) -> tuple[int, str, bool]:
    """Run a subprocess in its own process group. Returns (returncode, output, timed_out)."""
    kwargs: dict = {
        "cwd": str(cwd),
        "env": env,
        "start_new_session": True,
        "text": True,
        "errors": "replace",
    }
    if stdin_text is not None:
        kwargs["stdin"] = subprocess.PIPE
    elif devnull_stdin:
        kwargs["stdin"] = subprocess.DEVNULL
    if capture:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.STDOUT
    proc = subprocess.Popen(cmd, **kwargs)
    try:
        out, _ = proc.communicate(
            input=stdin_text,
            timeout=timeout if timeout and timeout > 0 else None,
        )
        return proc.returncode, out or "", False
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        partial = ""
        try:
            out, _ = proc.communicate(timeout=1)
            partial = out or ""
        except Exception:
            _close_pipes(proc)
        return 124, partial, True
    except BaseException:
        _kill_group(proc)
        _close_pipes(proc)
        raise


def _run_cli(spec: AgentSpec, prompt: str, cwd: Path, env: dict[str, str],
             timeout: float | None) -> RunResult:
    cmd = list(spec.cmd)
    if spec.add_cd_flag:
        cmd.extend([spec.add_cd_flag, str(cwd)])
    stdin_text: str | None = None
    if spec.prompt_mode == "stdin":
        stdin_text = prompt
    elif spec.prompt_mode == "stdin_dash":
        cmd.append("-")
        stdin_text = prompt
    elif spec.prompt_mode == "placeholder":
        cmd = [part.replace("{prompt}", prompt) for part in cmd]
    else:
        cmd.append(prompt)

    try:
        rc, _out, timed_out = _run_subprocess(
            cmd, cwd, env, stdin_text=stdin_text, timeout=timeout, devnull_stdin=True,
        )
    except FileNotFoundError:
        base_name = spec.label.split("@")[-1].lower()
        hint = API_HINTS.get(base_name)
        extra = f" ({hint})" if hint else ""
        return RunResult(ok=False, reason=f"cannot run {cmd[0]}: not found{extra}", unavailable=True)
    except OSError as exc:
        return RunResult(ok=False, reason=f"cannot run {cmd[0]}: {exc}", unavailable=True)

    if timed_out:
        return RunResult(ok=False, reason=f"{spec.label} timed out after {int(timeout or 0)}s")
    if rc != 0:
        return RunResult(ok=False, reason=f"{spec.label} exited with code {rc}")
    return RunResult(ok=True)


# ---------------------------------------------------------------------------
# GUI app interactive handoff (Claude Code App, Antigravity App, Web UI)
# ---------------------------------------------------------------------------

def _run_app(prompt: str) -> RunResult:
    bar = "=" * 72
    print(f"\n{bar}", flush=True)
    print("COPY THIS BRIEF INTO CLAUDE CODE APP / ANTIGRAVITY / ANY CHAT:", flush=True)
    print(bar, flush=True)
    print(prompt.rstrip(), flush=True)
    print(bar, flush=True)
    print("Run this cycle in your app (ending with `loom done ...`), then press Enter "
          "(or type q to stop): ", end="", flush=True)
    reply = sys.stdin.readline()
    if reply == "":  # EOF (e.g. non-interactive / background mode)
        return RunResult(ok=False, reason="app handoff stopped (EOF on stdin)", stopped=True)
    if reply.strip().lower() in ("q", "quit", "stop"):
        return RunResult(ok=False, reason="stopped by you", stopped=True)
    return RunResult(ok=True)


# ---------------------------------------------------------------------------
# zero-dependency direct API agent (OpenAI-compatible & Anthropic Messages)
# ---------------------------------------------------------------------------

TOOL_DEFS = [
    {
        "name": "read_file",
        "description": "Read a UTF-8 text file inside the current research thread folder.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Relative file path"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write a UTF-8 text file inside the current research thread folder. "
                       "Cannot modify CHARTER.md or loom.toml.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path"},
                "content": {"type": "string", "description": "Full file contents"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_shell",
        "description": "Run a shell command in the thread folder (for experiments, `loom check`, "
                       "and closing the cycle with `loom done`).",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "Shell command to run"}},
            "required": ["command"],
        },
    },
]


def _safe_path(root: Path, raw_path: str) -> Path:
    if not raw_path or not isinstance(raw_path, str):
        raise ValueError("path must be a non-empty string")
    root_resolved = root.resolve()
    candidate = Path(raw_path)
    target = (candidate if candidate.is_absolute() else root_resolved / candidate).resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"path escapes thread folder: {raw_path}")
    return target


def _posix_shell() -> str:
    env_shell = os.environ.get("SHELL", "").strip()
    if env_shell and Path(env_shell).name in POSIX_SHELLS and Path(env_shell).is_file():
        return env_shell
    return "/bin/sh"


def _exec_tool(name: str, args: dict, cwd: Path, env: dict[str, str],
               cmd_timeout: float) -> str:
    try:
        if name == "read_file":
            target = _safe_path(cwd, args.get("path", ""))
            if not target.is_file():
                return f"error: file not found: {args.get('path', '')}"
            blob = target.read_bytes()
            if b"\x00" in blob[:4096]:
                return f"error: binary file ({len(blob)} bytes)"
            text = blob[:MAX_FILE_BYTES].decode("utf-8", errors="replace")
            if len(blob) > MAX_FILE_BYTES:
                text += f"\n...[truncated, {len(blob)} bytes total]"
            return text
        if name == "write_file":
            root_resolved = cwd.resolve()
            target = _safe_path(cwd, args.get("path", ""))
            rel = target.relative_to(root_resolved).as_posix()
            parts_lower = [part.lower() for part in Path(rel).parts]
            if rel.lower() in PROTECTED_FILES_LOWER or (parts_lower and parts_lower[0] == ".loom"):
                return f"error: {rel} is protected by Loom and cannot be edited directly."
            if target == root_resolved or target.is_dir():
                return f"error: cannot overwrite directory: {rel}"
            content = args.get("content")
            if not isinstance(content, str):
                return "error: content must be a string"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"wrote {rel} ({len(content)} chars)"
        if name == "run_shell":
            command = args.get("command", "")
            if not isinstance(command, str) or not command.strip():
                return "error: command must be a non-empty string"
            rc, output, timed_out = _run_subprocess(
                [_posix_shell(), "-c", command],
                cwd, env, timeout=cmd_timeout, capture=True, devnull_stdin=True,
            )
            if len(output) > MAX_OUTPUT_CHARS:
                output = output[:MAX_OUTPUT_CHARS] + "\n...[output truncated]"
            if timed_out:
                return f"error: command timed out after {int(cmd_timeout)}s\n{output}"
            return f"exit_code={rc}\n{output}"
        return f"error: unknown tool {name!r}"
    except Exception as exc:
        return f"error: {exc}"


def _is_local_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1")


def _http_post_json(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    # Never route loopback requests (Ollama, vLLM, local mocks) through HTTP_PROXY.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) \
        if _is_local_url(url) else urllib.request.build_opener()
    try:
        with opener.open(req, timeout=max(1.0, timeout)) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace").strip()[:240]
        except OSError:
            pass
        raise AgentError(f"HTTP {exc.code}: {body or exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise AgentError(f"request failed: {exc}") from exc


def _run_api(
    spec: AgentSpec,
    prompt: str,
    cwd: Path,
    env: dict[str, str],
    timeout: float | None,
    cycle_closed: Callable[[], bool],
) -> RunResult:
    api_key = spec.api_key or (os.environ.get(spec.api_key_env, "").strip() if spec.api_key_env else "")
    if not api_key and not _is_local_url(spec.api_base):
        return RunResult(
            ok=False,
            reason=f"{spec.label} requires {spec.api_key_env or 'an API key'} to be set",
            unavailable=True,
        )

    deadline = (time.monotonic() + timeout) if timeout and timeout > 0 else None

    def remaining() -> float:
        if deadline is None:
            return 180.0
        return max(1.0, deadline - time.monotonic())

    if spec.api_style == "anthropic":
        return _loop_anthropic(spec, api_key, prompt, cwd, env, deadline, remaining, cycle_closed)
    return _loop_openai(spec, api_key, prompt, cwd, env, deadline, remaining, cycle_closed)


def _loop_openai(
    spec: AgentSpec,
    api_key: str,
    prompt: str,
    cwd: Path,
    env: dict[str, str],
    deadline: float | None,
    remaining: Callable[[], float],
    cycle_closed: Callable[[], bool],
) -> RunResult:
    url = f"{spec.api_base.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    tools = [{"type": "function", "function": t} for t in TOOL_DEFS]
    messages: list[dict] = [{"role": "user", "content": prompt}]

    for _ in range(spec.max_turns):
        if deadline is not None and time.monotonic() >= deadline:
            return RunResult(ok=False, reason=f"{spec.label} timed out")
        try:
            data = _http_post_json(
                url,
                {"model": spec.api_model, "messages": messages, "tools": tools},
                headers,
                min(180.0, remaining()),
            )
            if isinstance(data, dict) and data.get("error"):
                raise AgentError(str(data["error"])[:240])
            msg = data["choices"][0]["message"]
        except (AgentError, KeyError, IndexError, TypeError) as exc:
            return RunResult(ok=False, reason=f"{spec.label}: {exc}")

        tool_calls = msg.get("tool_calls") or []
        assistant_entry: dict = {"role": "assistant", "content": msg.get("content") or ""}
        if tool_calls:
            assistant_entry["tool_calls"] = tool_calls
        if msg.get("reasoning_content") is not None:
            assistant_entry["reasoning_content"] = msg["reasoning_content"]
        messages.append(assistant_entry)

        if not tool_calls:
            if msg.get("content"):
                print(str(msg["content"]).strip(), flush=True)
            return RunResult(ok=True)

        for call in tool_calls:
            if deadline is not None and time.monotonic() >= deadline:
                return RunResult(ok=False, reason=f"{spec.label} timed out")
            if not isinstance(call, dict):
                continue
            fn = call.get("function") if isinstance(call.get("function"), dict) else {}
            name = str(fn.get("name", ""))
            raw_args = fn.get("arguments")
            try:
                if raw_args is None or raw_args == "":
                    parsed: dict = {}
                elif isinstance(raw_args, dict):
                    parsed = raw_args
                elif isinstance(raw_args, str):
                    parsed = json.loads(raw_args)
                else:
                    raise ValueError("tool arguments must be a JSON object")
                if not isinstance(parsed, dict):
                    raise ValueError("tool arguments must be a JSON object")
                result = _exec_tool(name, parsed, cwd, env, min(300.0, remaining()))
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                result = f"error: invalid tool arguments: {exc}"
            messages.append({
                "role": "tool",
                "tool_call_id": str(call.get("id", "")),
                "content": result,
            })
            if cycle_closed():
                return RunResult(ok=True)

    return RunResult(ok=False, reason=f"{spec.label} reached max turns ({spec.max_turns})")


def _loop_anthropic(
    spec: AgentSpec,
    api_key: str,
    prompt: str,
    cwd: Path,
    env: dict[str, str],
    deadline: float | None,
    remaining: Callable[[], float],
    cycle_closed: Callable[[], bool],
) -> RunResult:
    url = f"{spec.api_base.rstrip('/')}/messages"
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    if api_key:
        headers["x-api-key"] = api_key
    tools = [
        {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
        for t in TOOL_DEFS
    ]
    messages: list[dict] = [{"role": "user", "content": prompt}]

    for _ in range(spec.max_turns):
        if deadline is not None and time.monotonic() >= deadline:
            return RunResult(ok=False, reason=f"{spec.label} timed out")
        try:
            data = _http_post_json(
                url,
                {"model": spec.api_model, "max_tokens": 4096, "messages": messages, "tools": tools},
                headers,
                min(180.0, remaining()),
            )
            if isinstance(data, dict) and data.get("error"):
                raise AgentError(str(data["error"])[:240])
            blocks = data.get("content") or []
            if not isinstance(blocks, list):
                raise ValueError("missing content blocks")
        except (AgentError, ValueError, TypeError) as exc:
            return RunResult(ok=False, reason=f"{spec.label}: {exc}")

        messages.append({"role": "assistant", "content": blocks})
        uses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
        if not uses:
            texts = [str(b.get("text", "")).strip() for b in blocks
                     if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
            if texts:
                print("\n".join(texts), flush=True)
            return RunResult(ok=True)

        results = []
        for block in uses:
            if deadline is not None and time.monotonic() >= deadline:
                return RunResult(ok=False, reason=f"{spec.label} timed out")
            args = block.get("input") if isinstance(block.get("input"), dict) else {}
            output = _exec_tool(str(block.get("name", "")), args, cwd, env,
                                min(300.0, remaining()))
            results.append({
                "type": "tool_result",
                "tool_use_id": str(block.get("id", "")),
                "content": output,
            })
            if cycle_closed():
                return RunResult(ok=True)
        messages.append({"role": "user", "content": results})

    return RunResult(ok=False, reason=f"{spec.label} reached max turns ({spec.max_turns})")


def invoke(
    spec: AgentSpec,
    prompt: str,
    cwd: Path,
    env: dict[str, str],
    *,
    timeout: float | None = None,
    cycle_closed: Callable[[], bool] = lambda: False,
) -> RunResult:
    """Execute one cycle attempt with any resolved AgentSpec."""
    if spec.kind == "app":
        return _run_app(prompt)
    if spec.kind == "api":
        return _run_api(spec, prompt, cwd, env, timeout, cycle_closed)
    return _run_cli(spec, prompt, cwd, env, timeout)
