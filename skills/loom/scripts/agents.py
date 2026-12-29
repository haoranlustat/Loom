"""Heterogeneous agent runners for Loom: CLIs, direct APIs, and GUI app handoff.

Standard library only, Python 3.11+. Lets one researcher switch freely across
Claude Code (CLI or App), Codex, Antigravity, Grok Build, DeepSeek Harness,
direct model APIs (DeepSeek, xAI, OpenAI, Gemini, Anthropic, OpenAI-compatible),
or custom shell commands — per thread, per cycle role, or as a fallback chain.
"""
from __future__ import annotations

import codecs
import collections
import datetime as _dt
import errno
import fcntl
import http.client
import importlib.util
import json
import math
import os
import re
import selectors
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable


class AgentError(Exception):
    pass


class RateLimitError(AgentError):
    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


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
    "agy": ("agy", ["--mode", "accept-edits", "-p", "{prompt}"], "--model", "placeholder"),
    "antigravity": ("agy", ["--mode", "accept-edits", "-p", "{prompt}"], "--model", "placeholder"),
    "grok": ("grok", ["-p", "{prompt}"], "--model", "placeholder"),
    "dsh": ("dsh", ["-p", "{prompt}"], "--model", "placeholder"),
    "deepseek-harness": ("dsh", ["-p", "{prompt}"], "--model", "placeholder"),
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
MAX_EDIT_BYTES = 256 * 1024
MAX_API_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_OUTPUT_CHARS = 16384
MAX_CLI_TAIL_CHARS = 8192
DEFAULT_MAX_CAPTURE_BYTES = 64 * 1024
DEFAULT_API_TURNS = 24
DEFAULT_ANTHROPIC_MAX_TOKENS = 8192
TRANSIENT_HTTP_CODES = {500, 502, 504}
DEFAULT_API_RETRY_BACKOFFS = (0.5, 1.5)
BASE_COOLDOWN_SECONDS = 30.0
MIN_COOLDOWN_SECONDS = 1.0
MAX_COOLDOWN_SECONDS = 600.0
PROTECTED_FILES = {"CHARTER.md", "loom.toml"}
PROTECTED_FILES_LOWER = {name.lower() for name in PROTECTED_FILES}
PROSE_EXTENSIONS = {".txt", ".md", ".rst"}
WRAP_UP_WARNING = (
    "\n[loom] 3 tool turns remaining in this cycle; update STATE.md and close with `loom done ...`."
)
POSIX_SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}

RATE_LIMIT_RE = re.compile(
    r"(?:"
    r"\bhttp(?:/\d(?:\.\d)?)?[:\s=]+(?:429|503|529)\b"
    r"|\b(?:status|status_code|statuscode|error|code)(?:[\"']?\s*[:=]\s*|\s+)[\"']?(?:429|503|529)\b"
    r"|\b429\s+too\s+many\s+requests\b"
    r"|\b529\s+overloaded\b"
    r"|\btoo\s+many\s+requests\b"
    r"|\brate[\s_-]?limit(?:ed|s|_exceeded|exceeded|_error|error)?\b"
    r"|\bquota[\s_-]?exceeded\b"
    r"|\binsufficient[\s_-]?(?:quota|balance)\b"
    r"|\bresource[\s_-]?exhausted\b"
    r"|\bexceeded\s+your\s+(?:current\s+)?quota\b"
    r"|\busage\s+limit(?:\s+reached)?\b"
    r"|\b(?:hit|reached)\s+your\s+(?:[\w-]+\s+){0,2}limit\b"
    r"|\bcredit\s+balance\s+is\s+too\s+low\b"
    r"|\bout\s+of\s+credits\b"
    r"|\boverloaded_error\b"
    r"|\bservice\s+overloaded\b"
    r")",
    re.IGNORECASE,
)


@dataclass
class AgentSpec:
    label: str
    kind: str  # "cli" | "api" | "app" | "raw"
    provider: str = ""
    cmd: list[str] = field(default_factory=list)
    prompt_mode: str = "arg"  # "arg" | "stdin" | "stdin_dash" | "placeholder"
    add_cd_flag: str = ""     # e.g. "-C" for codex exec
    api_base: str = ""
    api_model: str = ""
    api_key_env: str = ""
    api_key: str = ""
    api_style: str = "openai"  # "openai" | "anthropic"
    max_turns: int = DEFAULT_API_TURNS
    max_tokens: int | None = None


@dataclass
class RunResult:
    ok: bool
    reason: str = ""
    unavailable: bool = False  # binary or API key missing (never ran)
    stopped: bool = False      # user requested stop (e.g. GUI app handoff)
    rate_limited: bool = False
    retry_after: float | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None


# ---------------------------------------------------------------------------
# shared provider rate-limit cooldown pool (~/.loom/cooldown.json)
# ---------------------------------------------------------------------------

def is_rate_limit_error(text: str) -> bool:
    return bool(text and RATE_LIMIT_RE.search(text))


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        secs = float(raw)
        if math.isfinite(secs) and secs > 0:
            return min(MAX_COOLDOWN_SECONDS, max(MIN_COOLDOWN_SECONDS, secs))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
        if when.tzinfo is None:
            when = when.replace(tzinfo=_dt.timezone.utc)
        delta = (when - _dt.datetime.now(_dt.timezone.utc)).total_seconds()
        if delta > 0:
            return min(MAX_COOLDOWN_SECONDS, max(MIN_COOLDOWN_SECONDS, delta))
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _env_cooldown_override() -> float | None:
    raw = os.environ.get("LOOM_COOLDOWN_SECONDS", "").strip()
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val) and val > 0:
                return val
        except ValueError:
            pass
    return None


def cooldown_path() -> Path | None:
    if "LOOM_COOLDOWN_FILE" not in os.environ:
        return Path.home() / ".loom" / "cooldown.json"
    raw = os.environ.get("LOOM_COOLDOWN_FILE", "").strip()
    if raw.lower() in ("", "off", "none"):
        return None
    return Path(raw).expanduser()


def _cooldown_lock_path(path: Path) -> Path:
    lock_path = Path(f"{path}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    return lock_path


def _load_sibling(name: str, *, required_attr: str = ""):
    mod_name = f"_loom_{name}"
    existing = sys.modules.get(mod_name)
    if existing is not None and (not required_attr or hasattr(existing, required_attr)):
        return existing
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise AgentError(f"missing {name} module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_pool = _load_sibling("pool", required_attr="_open_lockfile")
_open_lockfile = _pool._open_lockfile
_atomic_write_bytes = _pool._atomic_write_bytes
_atomic_write_json = _pool._atomic_write_json


def _read_cooldown_entries(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            return {}
        entries = raw.get("entries") if isinstance(raw.get("entries"), dict) else raw
        out: dict[str, dict] = {}
        for key, entry in entries.items():
            if isinstance(key, str) and isinstance(entry, dict) and "until" in entry:
                out[key] = entry
        return out
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}


def _finite_number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def _safe_hits(value, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if parsed >= 0 else default


def active_cooldowns(now_ts: float | None = None) -> dict[str, dict]:
    """Return currently active (unexpired) provider cooldowns with remaining seconds."""
    path = cooldown_path()
    if path is None:
        return {}
    ts = time.time() if now_ts is None else now_ts
    data = _read_cooldown_entries(path)
    active: dict[str, dict] = {}
    for provider, entry in data.items():
        until = _finite_number(entry.get("until"))
        if until is None:
            continue
        rem = until - ts
        if rem > 0:
            clamped_rem = min(MAX_COOLDOWN_SECONDS, rem)
            active[provider] = {
                "until": min(until, ts + MAX_COOLDOWN_SECONDS),
                "remaining": clamped_rem,
                "hits": max(1, _safe_hits(entry.get("hits"), 1)),
                "reason": str(entry.get("reason", "")),
                "by_thread": str(entry.get("by_thread") or entry.get("by") or ""),
            }
    return active


def cooldown_remaining(provider: str, now_ts: float | None = None) -> tuple[float, str]:
    """Return (seconds_remaining, reason) if provider is cooled down, else (0.0, '')."""
    if not provider or provider == "app":
        return 0.0, ""
    entry = active_cooldowns(now_ts).get(provider)
    if not entry:
        return 0.0, ""
    return entry["remaining"], entry["reason"]


def record_cooldown(
    provider: str,
    *,
    seconds: float | None = None,
    reason: str = "",
    by: str = "",
    now_ts: float | None = None,
) -> float:
    """Atomically record a shared provider cooldown with exponential backoff."""
    if not provider or provider == "app":
        return 0.0
    path = cooldown_path()
    if path is None:
        return 0.0
    ts = time.time() if now_ts is None else now_ts
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = _cooldown_lock_path(path)
    with _open_lockfile(lock_path) as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            data = _read_cooldown_entries(path)
            # Keep active entries and recently-expired hit counters (within MAX_COOLDOWN_SECONDS)
            # so sequential retries after an expired cooldown still back off exponentially until success.
            pruned: dict[str, dict] = {}
            for k, v in data.items():
                until_val = _finite_number(v.get("until"))
                if until_val is not None and (until_val + MAX_COOLDOWN_SECONDS) > ts:
                    pruned[k] = v
            prev_entry = pruned.get(provider, {})
            prev_hits = _safe_hits(prev_entry.get("hits"), 0)
            raw_existing = _finite_number(prev_entry.get("until"))
            existing_until = min(raw_existing, ts + MAX_COOLDOWN_SECONDS) if raw_existing is not None else 0.0
            env_override = _env_cooldown_override()
            explicit_secs = _finite_number(seconds) if seconds is not None else None
            if explicit_secs is not None and explicit_secs > 0:
                explicit_secs = min(MAX_COOLDOWN_SECONDS, explicit_secs)
            else:
                explicit_secs = None

            if existing_until > ts:
                # Active cooldown already exists (e.g., concurrent sibling hits on the same burst):
                # keep hit count steady and only extend if an explicit longer Retry-After arrived.
                hits = max(1, prev_hits)
                until = max(existing_until, ts + explicit_secs) if explicit_secs is not None else existing_until
                duration = max(0.0, until - ts)
            else:
                hits = prev_hits + 1
                if explicit_secs is not None:
                    duration = explicit_secs
                elif env_override is not None:
                    duration = env_override
                else:
                    exp = min(max(0, hits - 1), 20)
                    duration = min(MAX_COOLDOWN_SECONDS, BASE_COOLDOWN_SECONDS * (2 ** exp))
                until = ts + duration

            pruned[provider] = {
                "until": until,
                "hits": hits,
                "reason": (reason[:200] if reason else str(prev_entry.get("reason", ""))[:200]),
                "by_thread": by or str(prev_entry.get("by_thread") or ""),
                "updated_at": _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            _atomic_write_json(path, {"version": 1, "entries": pruned})
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    return duration


def clear_cooldown(provider: str, now_ts: float | None = None) -> None:
    """Clear a provider's cooldown entry after a successful run."""
    if not provider:
        return
    path = cooldown_path()
    if path is None or not path.is_file():
        return
    ts = time.time() if now_ts is None else now_ts
    lock_path = _cooldown_lock_path(path)
    with _open_lockfile(lock_path) as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            data = _read_cooldown_entries(path)
            if provider not in data:
                return
            pruned: dict[str, dict] = {}
            for k, v in data.items():
                if k == provider:
                    continue
                until_val = _finite_number(v.get("until"))
                if until_val is not None and (until_val + MAX_COOLDOWN_SECONDS) > ts:
                    pruned[k] = v
            _atomic_write_json(path, {"version": 1, "entries": pruned})
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def load_user_aliases() -> dict:
    raw = os.environ.get("LOOM_AGENTS_FILE")
    path = Path(raw).expanduser() if raw else Path.home() / ".loom" / "agents.toml"
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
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

        if provider in aliases:
            if provider in seen:
                if provider_key not in CLI_PRESETS and provider_key not in API_PRESETS and provider_key != "app":
                    raise AgentError(f"circular agent alias: {provider}")
            else:
                expand(provider, seen | {token}, model)
                return

        if provider_key == "app":
            out.append(AgentSpec(label="app", kind="app", provider=""))
            return

        if provider_key in CLI_PRESETS:
            binary, base_args, model_flag, pmode = CLI_PRESETS[provider_key]
            cmd = [binary, *base_args]
            if model:
                cmd.extend([model_flag, model])
            label = f"{model}@{provider_key}" if model else provider_key
            out.append(AgentSpec(
                label=label, kind="cli", provider=binary, cmd=cmd, prompt_mode=pmode,
                add_cd_flag="-C" if provider_key == "codex" else "",
            ))
            return

        if provider_key in API_PRESETS:
            env_key, default_base, default_model, style = API_PRESETS[provider_key]
            if provider_key == "api":
                base = _validate_http_url(os.environ.get("LOOM_API_BASE", "").strip() or default_base)
                chosen_model = model or os.environ.get("LOOM_MODEL", "").strip() or default_model
                host = (urllib.parse.urlparse(base).hostname or "api").lower()
                canon_provider = f"api:{host}"
            else:
                base = default_base
                chosen_model = model or default_model
                canon_provider = "xai" if provider_key == "grok-api" else provider_key
            label = f"{chosen_model}@{provider_key}" if model else provider_key
            out.append(AgentSpec(
                label=label, kind="api", provider=canon_provider, api_base=base, api_model=chosen_model,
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
        explicit_provider = str(entry.get("provider") or "").strip().lower()
        provider = explicit_provider or f"alias:{name.lower()}"
        return AgentSpec(label=label, kind="cli", provider=provider, cmd=cmd, prompt_mode=pmode)
    if "api_base" in entry or "model" in entry:
        style = str(entry.get("style", "openai")).strip().lower()
        if style not in ("openai", "anthropic"):
            raise AgentError(f"agent alias {name!r}: `style` must be 'openai' or 'anthropic'")
        default_base = "https://api.anthropic.com/v1" if style == "anthropic" \
            else "https://api.openai.com/v1"
        api_base = _validate_http_url(str(entry.get("api_base") or default_base))
        if "key_env" in entry and entry["key_env"] is not None:
            key_env = str(entry["key_env"]).strip()
        elif _is_local_url(api_base):
            key_env = ""  # never leak a cloud LOOM_API_KEY to localhost endpoints
        else:
            key_env = "LOOM_API_KEY"
        raw_turns = entry.get("max_turns", DEFAULT_API_TURNS)
        if isinstance(raw_turns, bool) or not isinstance(raw_turns, int) or raw_turns < 1:
            raise AgentError(f"agent alias {name!r}: `max_turns` must be an integer >= 1")
        raw_max_tokens = entry.get("max_tokens")
        if raw_max_tokens is not None and (
            isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int) or raw_max_tokens < 1
        ):
            raise AgentError(f"agent alias {name!r}: `max_tokens` must be an integer >= 1")
        explicit_provider = str(entry.get("provider") or "").strip().lower()
        host = (urllib.parse.urlparse(api_base).hostname or name).lower()
        provider = explicit_provider or f"api:{host}"
        return AgentSpec(
            label=f"{model_override}@{name}" if model_override else name,
            kind="api",
            provider=provider,
            api_base=api_base,
            api_model=model_override or str(entry.get("model") or "gpt-4o"),
            api_key_env=key_env,
            api_key=str(entry.get("api_key") or ""),
            api_style=style,
            max_turns=raw_turns,
            max_tokens=raw_max_tokens,
        )
    raise AgentError(f"agent alias {name!r} must set `cmd` or `api_base`/`model`")


def raw_command_spec(command: list[str]) -> AgentSpec:
    if not command:
        raise AgentError("give an agent with --agent NAME or after --, for example: "
                         "loom run --agent claude")
    pmode = "placeholder" if any("{prompt}" in part for part in command) else "arg"
    name = Path(command[0]).name
    return AgentSpec(label=name, kind="raw", provider="", cmd=list(command), prompt_mode=pmode)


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

def _pgid_alive(pgid: int, proc: subprocess.Popen | None = None) -> bool:
    if proc is not None:
        proc.poll()
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _reap_process_group(
    pgid: int,
    proc: subprocess.Popen | None = None,
    grace: float = 2.0,
) -> None:
    """Ensure every process in `pgid` (including orphaned grandchildren) exits."""
    if pgid <= 0 or pgid == os.getpgrp():
        return

    def _reap_direct_proc() -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=max(0.1, grace))
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        except OSError:
            pass

    if not _pgid_alive(pgid, proc):
        _reap_direct_proc()
        return

    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        if proc is not None:
            proc.poll()
        return
    except PermissionError:
        _reap_direct_proc()
        return
    except OSError:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    deadline = time.monotonic() + max(0.0, grace)
    while time.monotonic() < deadline:
        if not _pgid_alive(pgid, proc):
            return
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    if not _pgid_alive(pgid, proc):
        return

    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        if proc is not None:
            proc.poll()
        return
    except PermissionError:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        return
    except OSError:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass

    kill_deadline = time.monotonic() + 1.0
    while time.monotonic() < kill_deadline:
        if not _pgid_alive(pgid, proc):
            return
        time.sleep(min(0.05, max(0.0, kill_deadline - time.monotonic())))
    if proc is not None:
        proc.poll()


def _kill_group(proc: subprocess.Popen) -> None:
    _reap_process_group(proc.pid, proc, grace=2.0)


def _close_pipes(proc: subprocess.Popen) -> None:
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _run_subprocess_capture(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    *,
    stdin_text: str | None = None,
    timeout: float | None = None,
    devnull_stdin: bool = False,
    reap_group: bool = False,
    max_capture_bytes: int = DEFAULT_MAX_CAPTURE_BYTES,
    track_pgids: list[int] | None = None,
) -> tuple[int, str, bool]:
    """Capture bounded rolling tail of stdout/stderr without hanging on detached pipe holders."""
    kwargs: dict = {
        "cwd": str(cwd),
        "env": env,
        "start_new_session": True,
        "bufsize": 0,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
    }
    if stdin_text is not None:
        kwargs["stdin"] = subprocess.PIPE
    elif devnull_stdin:
        kwargs["stdin"] = subprocess.DEVNULL
    proc = subprocess.Popen(cmd, **kwargs)
    assert proc.stdout is not None
    sel: selectors.BaseSelector | None = None
    try:
        limit = max(0, int(max_capture_bytes))
        chunks: collections.deque[bytes] = collections.deque()
        buf_len = 0

        def _append_chunk(chunk: bytes) -> None:
            nonlocal buf_len
            if limit == 0 or not chunk:
                return
            if len(chunk) >= limit:
                chunks.clear()
                chunks.append(chunk[-limit:])
                buf_len = limit
                return
            chunks.append(chunk)
            buf_len += len(chunk)
            while buf_len > limit:
                overflow = buf_len - limit
                if len(chunks[0]) <= overflow:
                    buf_len -= len(chunks.popleft())
                else:
                    chunks[0] = chunks[0][overflow:]
                    buf_len -= overflow

        sel = selectors.DefaultSelector()
        stdout_fd = proc.stdout.fileno()
        os.set_blocking(stdout_fd, False)
        sel.register(stdout_fd, selectors.EVENT_READ)

        stdin_fd: int | None = None
        stdin_bytes = b""
        stdin_offset = 0
        if stdin_text is not None and proc.stdin is not None:
            stdin_bytes = stdin_text.encode("utf-8")
            if not stdin_bytes:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            else:
                stdin_fd = proc.stdin.fileno()
                os.set_blocking(stdin_fd, False)
                sel.register(stdin_fd, selectors.EVENT_WRITE)

        deadline = (time.monotonic() + timeout) if timeout and timeout > 0 else None
        eof = False
        timed_out = False
        rc: int | None = None

        while True:
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    timed_out = True
                    break
                wait = min(0.05, rem)
            else:
                wait = 0.05

            if sel.get_map():
                events = sel.select(timeout=wait)
            else:
                events = []
                try:
                    proc.wait(timeout=wait)
                except subprocess.TimeoutExpired:
                    pass
            for key, _mask in events:
                if key.fd == stdout_fd:
                    try:
                        chunk = os.read(stdout_fd, 65536)
                    except BlockingIOError:
                        continue
                    except OSError:
                        eof = True
                        sel.unregister(stdout_fd)
                        continue
                    if not chunk:
                        eof = True
                        sel.unregister(stdout_fd)
                    else:
                        _append_chunk(chunk)
                elif stdin_fd is not None and key.fd == stdin_fd:
                    try:
                        written = os.write(stdin_fd, stdin_bytes[stdin_offset:stdin_offset + 65536])
                        stdin_offset += written
                        if stdin_offset >= len(stdin_bytes):
                            sel.unregister(stdin_fd)
                            stdin_fd = None
                            if proc.stdin is not None:
                                proc.stdin.close()
                    except BlockingIOError:
                        pass
                    except OSError:
                        sel.unregister(stdin_fd)
                        stdin_fd = None
                        if proc.stdin is not None:
                            try:
                                proc.stdin.close()
                            except OSError:
                                pass

            rc = proc.poll()
            if rc is not None:
                if stdin_fd is not None:
                    try:
                        sel.unregister(stdin_fd)
                    except (KeyError, ValueError):
                        pass
                    stdin_fd = None
                    if proc.stdin is not None:
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
                if not eof:
                    drain_until = time.monotonic() + 0.05
                    while not eof:
                        rem_drain = drain_until - time.monotonic()
                        if rem_drain <= 0:
                            break
                        ready = sel.select(timeout=rem_drain)
                        if not ready:
                            break
                        for key, _mask in ready:
                            if key.fd == stdout_fd:
                                try:
                                    chunk = os.read(stdout_fd, 65536)
                                except BlockingIOError:
                                    continue
                                except OSError:
                                    eof = True
                                    sel.unregister(stdout_fd)
                                    break
                                if not chunk:
                                    eof = True
                                    sel.unregister(stdout_fd)
                                    break
                                _append_chunk(chunk)
                break

        if timed_out:
            _reap_process_group(proc.pid, proc)
            output = b"".join(chunks).decode("utf-8", errors="replace")
            return 124, output, True

        if reap_group:
            _reap_process_group(proc.pid, proc)
        elif track_pgids is not None and _pgid_alive(proc.pid, proc):
            track_pgids.append(proc.pid)

        output = b"".join(chunks).decode("utf-8", errors="replace")
        return (rc if rc is not None else 0), output, False
    except BaseException:
        _reap_process_group(proc.pid, proc)
        raise
    finally:
        if sel is not None:
            try:
                sel.close()
            except OSError:
                pass
        _close_pipes(proc)


def _run_subprocess(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    *,
    stdin_text: str | None = None,
    timeout: float | None = None,
    capture: bool = False,
    tee: bool = False,
    devnull_stdin: bool = False,
    reap_group: bool = False,
    max_capture_bytes: int = DEFAULT_MAX_CAPTURE_BYTES,
    track_pgids: list[int] | None = None,
) -> tuple[int, str, bool]:
    """Run a subprocess in its own process group. Returns (returncode, output, timed_out)."""
    if tee:
        return _run_subprocess_tee(
            cmd, cwd, env, stdin_text=stdin_text, timeout=timeout, devnull_stdin=devnull_stdin,
        )
    if capture:
        return _run_subprocess_capture(
            cmd, cwd, env,
            stdin_text=stdin_text,
            timeout=timeout,
            devnull_stdin=devnull_stdin,
            reap_group=reap_group,
            max_capture_bytes=max_capture_bytes,
            track_pgids=track_pgids,
        )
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
    proc = subprocess.Popen(cmd, **kwargs)
    try:
        out, _ = proc.communicate(
            input=stdin_text,
            timeout=timeout if timeout and timeout > 0 else None,
        )
        if reap_group:
            _reap_process_group(proc.pid, proc)
        elif track_pgids is not None and _pgid_alive(proc.pid, proc):
            track_pgids.append(proc.pid)
        return proc.returncode, out or "", False
    except subprocess.TimeoutExpired:
        _reap_process_group(proc.pid, proc)
        _close_pipes(proc)
        return 124, "", True
    except BaseException:
        _reap_process_group(proc.pid, proc)
        _close_pipes(proc)
        raise


def _run_subprocess_tee(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    *,
    stdin_text: str | None = None,
    timeout: float | None = None,
    devnull_stdin: bool = False,
) -> tuple[int, str, bool]:
    """Stream subprocess stdout/stderr live to sys.stdout while retaining tail for error detection."""
    kwargs: dict = {
        "cwd": str(cwd),
        "env": env,
        "start_new_session": True,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
    }
    if stdin_text is not None:
        kwargs["stdin"] = subprocess.PIPE
    elif devnull_stdin:
        kwargs["stdin"] = subprocess.DEVNULL
    out_stream = sys.stdout
    tail_buf: list[str] = [""]
    stdin_thread = None
    reader = None
    rc = 0
    timed_out = False
    proc = subprocess.Popen(cmd, **kwargs)
    try:
        def _feed_stdin() -> None:
            assert proc.stdin is not None
            try:
                proc.stdin.write(stdin_text.encode("utf-8"))
                proc.stdin.flush()
            except (OSError, ValueError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except (OSError, ValueError):
                    pass

        def _emit(text: str) -> None:
            if text:
                tail_buf[0] = (tail_buf[0] + text)[-MAX_CLI_TAIL_CHARS:]
                try:
                    out_stream.write(text)
                    out_stream.flush()
                except (OSError, ValueError):
                    pass

        def _drain_stdout() -> None:
            assert proc.stdout is not None
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            fd = proc.stdout.fileno()
            try:
                while True:
                    try:
                        chunk = os.read(fd, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    _emit(decoder.decode(chunk))
                _emit(decoder.decode(b"", final=True))
            finally:
                try:
                    proc.stdout.close()
                except OSError:
                    pass

        if stdin_text is not None:
            stdin_thread = threading.Thread(target=_feed_stdin, daemon=True)
            stdin_thread.start()
        reader = threading.Thread(target=_drain_stdout, daemon=True)
        reader.start()
        rc = proc.wait(timeout=timeout if timeout and timeout > 0 else None)
        _reap_process_group(proc.pid, proc)
    except subprocess.TimeoutExpired:
        _reap_process_group(proc.pid, proc)
        rc, timed_out = 124, True
    except BaseException:
        _reap_process_group(proc.pid, proc)
        raise
    finally:
        if reader is not None:
            reader.join(timeout=1.5)
        if stdin_thread is not None:
            stdin_thread.join(timeout=0.5)
        # Only close pipes whose owning worker thread has already exited to avoid fd-reuse races.
        if (reader is None or not reader.is_alive()) and proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if (stdin_thread is None or not stdin_thread.is_alive()) and proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass
    return rc, tail_buf[0], timed_out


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
        rc, tail, timed_out = _run_subprocess(
            cmd, cwd, env, stdin_text=stdin_text, timeout=timeout, tee=True, devnull_stdin=True,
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
        if is_rate_limit_error(tail):
            return RunResult(
                ok=False,
                reason=f"{spec.label} hit rate limit (exit {rc})",
                rate_limited=True,
            )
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
        "description": "Read a UTF-8 text file inside the current research thread folder. "
                       "Optionally pass 1-based inclusive start_line and/or end_line to read a slice.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path"},
                "start_line": {"type": "integer", "description": "Optional 1-based inclusive start line"},
                "end_line": {"type": "integer", "description": "Optional 1-based inclusive end line"},
            },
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
        "name": "edit_file",
        "description": "Replace a single exact substring in an existing UTF-8 text file inside the "
                       "current research thread folder. Fails if old_string is missing or matches "
                       "more than once. Cannot modify CHARTER.md or loom.toml.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path"},
                "old_string": {"type": "string", "description": "Exact unique text to replace"},
                "new_string": {"type": "string", "description": "Replacement text"},
            },
            "required": ["path", "old_string", "new_string"],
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
    if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
        raise ValueError("path must be a non-empty string")
    root_resolved = root.resolve()
    candidate = Path(raw_path)
    joined = candidate if candidate.is_absolute() else root_resolved / candidate
    try:
        target = joined.resolve()
    except RuntimeError as exc:
        raise ValueError(f"symlink loop detected: {raw_path}") from exc
    try:
        os.stat(joined)
    except OSError as st_exc:
        if st_exc.errno == errno.ELOOP:
            raise ValueError(f"symlink loop detected: {raw_path}") from st_exc
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"path escapes thread folder: {raw_path}")
    return target


def _posix_shell() -> str:
    env_shell = os.environ.get("SHELL", "").strip()
    if env_shell and Path(env_shell).name in POSIX_SHELLS and Path(env_shell).is_file():
        return env_shell
    return "/bin/sh"


def _same_inode_as_protected(target: Path, root: Path) -> str | None:
    return _load_hooks_module()._same_inode_as_sealed(target, root)


def _is_protected_rel(target: Path, root_resolved: Path) -> str | None:
    try:
        rel = target.relative_to(root_resolved).as_posix()
    except ValueError:
        return None
    parts_lower = [part.lower() for part in Path(rel).parts]
    if (
        rel.lower() in PROTECTED_FILES_LOWER
        or Path(rel).name.lower() == "charter.md"
        or ".loom" in parts_lower
    ):
        return rel
    if Path(rel).name.lower() == "loom.toml":
        try:
            if (target.parent / "CHARTER.md").is_file():
                return rel
        except OSError:
            pass
    return None


_HOOKS_MOD = None


def _load_hooks_module():
    """Lazily load sibling `hooks.py` (single source of truth for shell guards)."""
    global _HOOKS_MOD
    if _HOOKS_MOD is None:
        _HOOKS_MOD = _load_sibling("hooks", required_attr="check_shell_command")
    return _HOOKS_MOD


def _safe_stepback_scratch(root_resolved: Path, env: dict[str, str]) -> Path | None:
    """Return resolved scratch dir strictly inside `root_resolved` without symlink/.. traversal."""
    scratch_env = (env.get("LOOM_SCRATCH") or "").strip()
    raw_scratch = (
        (Path(scratch_env).expanduser()
         if Path(scratch_env).expanduser().is_absolute()
         else root_resolved / Path(scratch_env).expanduser())
        if scratch_env else (root_resolved / "scratch")
    )
    try:
        scratch_dir = raw_scratch.resolve()
        if raw_scratch.is_symlink() or not scratch_dir.is_relative_to(root_resolved) \
                or scratch_dir == root_resolved:
            return None
        cur_check = Path(raw_scratch.anchor) if raw_scratch.is_absolute() else Path(".")
        walk_parts = raw_scratch.parts[1:] if raw_scratch.is_absolute() else raw_scratch.parts
        under_root = False
        for part in walk_parts:
            cur_check = cur_check / part
            if not under_root:
                try:
                    if cur_check.resolve() == root_resolved:
                        under_root = True
                except OSError:
                    pass
            elif part == ".." or cur_check.is_symlink():
                return None
        return scratch_dir if under_root else None
    except OSError:
        return None


def _has_shebang_bytes(data: bytes) -> bool:
    while data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    return data.startswith(b"#!")


def _open_regular_read(target: Path, rel: str):
    """Open an existing regular file non-blockingly and verify S_ISREG via fstat."""
    open_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(target), open_flags)
    except FileNotFoundError:
        return None, None, f"error: file not found: {rel}"
    except IsADirectoryError:
        return None, None, f"error: not a regular file: {rel}"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            return None, None, f"error: not a regular file: {rel}"
        os.set_inheritable(fd, False)
        return os.fdopen(fd, "rb"), st, None
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _validate_write_target(
    cwd: Path,
    raw_path: str,
    new_text: str,
    env: dict[str, str],
) -> tuple[Path | None, str, str | None]:
    """Validate a target file path and new content against Loom's write and stepback guards."""
    root_resolved = cwd.resolve()
    target = _safe_path(cwd, raw_path)
    cand = Path(raw_path)
    lex_base = Path(os.path.normpath(str(cwd)))
    lex = Path(os.path.normpath(str(cand if cand.is_absolute() else root_resolved / cand)))
    lex_checks: list[tuple[Path, Path]] = [(lex, root_resolved), (lex, lex_base)]
    try:
        lex_checks.append((lex.parent.resolve() / lex.name, root_resolved))
    except (OSError, RuntimeError):
        pass
    for probe, base in lex_checks:
        if probe.is_relative_to(base) and (lex_prot := _is_protected_rel(probe, base)) is not None:
            return None, lex_prot, f"error: {lex_prot} is protected by Loom and cannot be edited directly."
    rel = target.relative_to(root_resolved).as_posix()
    if _is_protected_rel(target, root_resolved) is not None:
        return None, rel, f"error: {rel} is protected by Loom and cannot be edited directly."
    if target.exists():
        matched = _same_inode_as_protected(target, root_resolved)
        if matched is not None:
            return None, rel, f"error: {rel} points to protected {matched} and cannot be edited directly."
    if target == root_resolved or target.is_dir():
        return None, rel, f"error: cannot overwrite directory: {rel}"
    if target.exists() and not target.is_file():
        return None, rel, f"error: cannot write to non-regular file: {rel}"
    if env.get("LOOM_CYCLE_MODE") == "stepback" and rel.lower() != "state.md":
        scratch_dir = _safe_stepback_scratch(root_resolved, env)
        in_scratch = scratch_dir is not None and target.is_relative_to(scratch_dir)
        existing_shebang = False
        if target.is_file() and not target.is_symlink():
            try:
                with target.open("rb") as fh:
                    existing_shebang = _has_shebang_bytes(fh.read(64))
            except OSError:
                pass
        is_plain_prose = (
            Path(rel).name.lower() != "cmakelists.txt"
            and Path(rel).suffix.lower() in PROSE_EXTENSIONS
            and not new_text.lstrip("\ufeff").startswith("#!")
            and not existing_shebang
        )
        if not in_scratch and not is_plain_prose:
            return (
                None,
                rel,
                f"error: this cycle is a step back; no code edits allowed ({rel}); "
                "update STATE.md and close with `loom done stepback`.",
            )
    return target, rel, None


def _exec_tool(name: str, args: dict, cwd: Path, env: dict[str, str],
               cmd_timeout: float, *, track_pgids: list[int] | None = None) -> str:
    try:
        if not isinstance(args, dict):
            return "error: tool arguments must be a JSON object"
        if name == "read_file":
            start_line, end_line = args.get("start_line"), args.get("end_line")
            for arg_name, val in (("start_line", start_line), ("end_line", end_line)):
                if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val <= 0):
                    return f"error: {arg_name} must be a positive integer"
            if start_line is not None and end_line is not None and end_line < start_line:
                return "error: end_line must be >= start_line"
            target = _safe_path(cwd, args.get("path", ""))
            rel = target.relative_to(cwd.resolve()).as_posix()
            fh, st, open_err = _open_regular_read(target, rel)
            if open_err is not None:
                return open_err
            assert fh is not None and st is not None
            total_bytes = st.st_size
            with fh:
                if start_line is None and end_line is None:
                    chunk = fh.read(MAX_FILE_BYTES + 1)
                    if b"\x00" in chunk:
                        return f"error: binary file ({max(total_bytes, len(chunk))} bytes)"
                    text = chunk[:MAX_FILE_BYTES].decode("utf-8", errors="replace")
                    if len(chunk) > MAX_FILE_BYTES or total_bytes > MAX_FILE_BYTES:
                        text += f"\n...[truncated, {max(total_bytes, len(chunk))} bytes total]"
                    return text
                head = fh.read(4096)
                if b"\x00" in head:
                    return f"error: binary file ({total_bytes} bytes)"
                fh.seek(0)
                s = 1 if start_line is None else start_line
                collected: list[bytes] = []
                collected_bytes = 0
                truncated_slice = False
                total = 0
                for idx, raw_line in enumerate(fh, 1):
                    if b"\x00" in raw_line:
                        return f"error: binary file ({total_bytes} bytes)"
                    total = idx
                    if idx < s:
                        continue
                    if not truncated_slice:
                        if collected_bytes + len(raw_line) > MAX_FILE_BYTES + 256:
                            take = max(0, MAX_FILE_BYTES + 256 - collected_bytes)
                            if take:
                                collected.append(raw_line[:take])
                                collected_bytes += take
                            truncated_slice = True
                        else:
                            collected.append(raw_line)
                            collected_bytes += len(raw_line)
                    if (end_line is not None and idx >= end_line) or truncated_slice:
                        rem_bytes = 0
                        rem_newlines = 0
                        last_byte = b""
                        while True:
                            buf = fh.read(65536)
                            if not buf:
                                break
                            if b"\x00" in buf:
                                return f"error: binary file ({total_bytes} bytes)"
                            rem_bytes += len(buf)
                            rem_newlines += buf.count(b"\n")
                            last_byte = buf[-1:]
                        if rem_bytes > 0:
                            total += rem_newlines + (0 if last_byte == b"\n" else 1)
                        break
            if s > total:
                return f"# {rel}: empty slice (file has {total} lines)"
            e = total if end_line is None else min(end_line, total)
            header = f"# {rel}: lines {s}-{e} of {total}\n"
            body = b"".join(collected).decode("utf-8", errors="replace")
            out = header + body
            out_bytes = out.encode("utf-8")
            if truncated_slice or len(out_bytes) > MAX_FILE_BYTES:
                suffix = f"\n...[truncated, slice exceeded {MAX_FILE_BYTES} bytes]"
                limit = max(0, MAX_FILE_BYTES - len(suffix.encode("utf-8")))
                clipped = out_bytes[:limit].decode("utf-8", errors="ignore")
                return clipped + suffix
            return out
        if name == "write_file":
            content = args.get("content")
            if not isinstance(content, str):
                return "error: content must be a string"
            target, rel, err = _validate_write_target(cwd, args.get("path", ""), content, env)
            if err is not None:
                return err
            assert target is not None
            _atomic_write_bytes(target, content.encode("utf-8"))
            return f"wrote {rel} ({len(content)} chars)"
        if name == "edit_file":
            old_string = args.get("old_string")
            new_string = args.get("new_string")
            if not isinstance(old_string, str) or not old_string:
                return "error: old_string must be a non-empty string"
            if not isinstance(new_string, str):
                return "error: new_string must be a string"
            if old_string == new_string:
                return "error: new_string must differ from old_string"
            if "\x00" in new_string:
                return "error: new_string must not contain NUL bytes"
            target, rel, err = _validate_write_target(cwd, args.get("path", ""), "", env)
            if err is not None:
                return err
            assert target is not None
            fh, st, open_err = _open_regular_read(target, rel)
            if open_err is not None:
                return open_err
            assert fh is not None and st is not None
            existing_mode = stat.S_IMODE(st.st_mode)
            with fh:
                if st.st_size > MAX_EDIT_BYTES:
                    return f"error: {rel} is too large to edit ({st.st_size} bytes; max {MAX_EDIT_BYTES} bytes)"
                blob = fh.read(MAX_EDIT_BYTES + 1)
            if len(blob) > MAX_EDIT_BYTES:
                return f"error: {rel} is too large to edit ({len(blob)} bytes; max {MAX_EDIT_BYTES} bytes)"
            if b"\x00" in blob:
                return f"error: binary file ({len(blob)} bytes)"
            try:
                original = blob.decode("utf-8")
            except UnicodeDecodeError:
                return f"error: {rel} is not valid UTF-8 text"
            count = original.count(old_string)
            if count == 0:
                return f"error: old_string not found in {rel}"
            if count > 1:
                return (
                    f"error: old_string appears {count} times in {rel}; "
                    "provide more surrounding context so it matches once"
                )
            updated = original.replace(old_string, new_string, 1)
            target, rel, err = _validate_write_target(cwd, args.get("path", ""), updated, env)
            if err is not None:
                return err
            assert target is not None
            _atomic_write_bytes(target, updated.encode("utf-8"), mode=existing_mode)
            return f"edited {rel} (replaced 1 occurrence; {len(updated)} chars)"
        if name == "run_shell":
            command = args.get("command", "")
            if not isinstance(command, str) or not command.strip():
                return "error: command must be a non-empty string"
            if "\x00" in command:
                return "error: command contains NUL byte"
            root_resolved = cwd.resolve()
            stepback = env.get("LOOM_CYCLE_MODE") == "stepback"
            scratch_dir = _safe_stepback_scratch(root_resolved, env)
            guard_err = _load_hooks_module().check_shell_command(
                command,
                root_resolved,
                cwd=root_resolved,
                env=env,
                stepback=stepback,
                scratch_dir=scratch_dir,
            )
            if guard_err is not None:
                return f"error: {guard_err}"
            rc, output, timed_out = _run_subprocess(
                [_posix_shell(), "-c", command],
                cwd, env, timeout=cmd_timeout, capture=True, devnull_stdin=True,
                track_pgids=track_pgids,
            )
            if len(output) > MAX_OUTPUT_CHARS:
                output = output[:MAX_OUTPUT_CHARS] + "\n...[output truncated]"
            if timed_out:
                return f"error: command timed out after {int(cmd_timeout)}s\n{output}"
            return f"exit_code={rc}\n{output}"
        return f"error: unknown tool {name!r}"
    except Exception as exc:
        return f"error: {exc}"


def _validate_http_url(url: str) -> str:
    cleaned = str(url or "").strip()
    if not cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise AgentError(f"invalid API URL {cleaned!r}: must use http:// or https:// with a host")
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except ValueError as exc:
        raise AgentError(f"invalid API URL {cleaned!r}: {exc}") from exc
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise AgentError(f"invalid API URL {cleaned!r}: must use http:// or https:// with a host")
    return cleaned


def _is_local_url(url: str) -> bool:
    try:
        cleaned = _validate_http_url(url)
    except AgentError:
        return False
    host = (urllib.parse.urlparse(cleaned).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1")


def _retry_backoff(attempt: int) -> float:
    raw = os.environ.get("LOOM_API_RETRY_DELAY", "").strip()
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val) and val >= 0:
                return val
        except ValueError:
            pass
    return DEFAULT_API_RETRY_BACKOFFS[min(attempt, len(DEFAULT_API_RETRY_BACKOFFS) - 1)]


def _nonneg_int(val) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, float) and math.isfinite(val) and val >= 0 and val.is_integer():
        return int(val)
    return None


def _accumulate_usage(
    usage,
    in_keys: str | tuple[str, ...],
    out_key: str,
    totals: list[int | None],
) -> None:
    if not isinstance(usage, dict):
        return
    keys = (in_keys,) if isinstance(in_keys, str) else in_keys
    for key in keys:
        tin = _nonneg_int(usage.get(key))
        if tin is not None:
            totals[0] = (totals[0] or 0) + tin
    tout = _nonneg_int(usage.get(out_key))
    if tout is not None:
        totals[1] = (totals[1] or 0) + tout


def _http_post_json(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    url = _validate_http_url(url)
    data = json.dumps(payload).encode("utf-8")
    # Never route loopback requests (Ollama, vLLM, local mocks) through HTTP_PROXY.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) \
        if _is_local_url(url) else urllib.request.build_opener()
    budget = max(0.05, float(timeout))
    deadline = time.monotonic() + budget
    max_retries = len(DEFAULT_API_RETRY_BACKOFFS)

    def _wait_retry(attempt: int) -> bool:
        if attempt >= max_retries:
            return False
        rem_after = deadline - time.monotonic()
        delay = _retry_backoff(attempt)
        min_after_sleep = 0.5 if delay > 0 else 0.05
        if rem_after > delay + min_after_sleep:
            if delay > 0:
                time.sleep(delay)
            return (deadline - time.monotonic()) > 0.05
        return False

    for attempt in range(max_retries + 1):
        req_timeout = budget if attempt == 0 else max(0.05, deadline - time.monotonic())
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with opener.open(req, timeout=req_timeout) as resp:
                try:
                    raw_body = resp.read(MAX_API_RESPONSE_BYTES + 1)
                except TypeError:
                    raw_body = resp.read()
                if len(raw_body) > MAX_API_RESPONSE_BYTES:
                    raise AgentError(
                        f"API response exceeded {MAX_API_RESPONSE_BYTES // (1024 * 1024)} MiB limit"
                    )
                parsed = json.loads(raw_body.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise AgentError(
                    f"invalid API response: expected JSON object, got {type(parsed).__name__}"
                )
            return parsed
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                try:
                    raw_err = exc.read(4096)
                except TypeError:
                    raw_err = exc.read()
                body = raw_err.decode("utf-8", errors="replace").strip()[:240]
            except (OSError, AttributeError, http.client.HTTPException):
                pass
            finally:
                try:
                    exc.close()
                except (OSError, AttributeError):
                    pass
            msg = f"HTTP {exc.code}: {body or exc.reason}"
            if exc.code in (429, 503, 529) or is_rate_limit_error(msg):
                retry_header = exc.headers.get("Retry-After") if exc.headers else None
                raise RateLimitError(msg, retry_after=parse_retry_after(retry_header)) from exc
            if exc.code in TRANSIENT_HTTP_CODES and _wait_retry(attempt):
                continue
            raise AgentError(msg) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
            if _wait_retry(attempt):
                continue
            raise AgentError(f"request failed: {exc}") from exc
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AgentError(f"request failed: {exc}") from exc
    raise AgentError("request failed: exhausted retries")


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
        return max(0.05, deadline - time.monotonic())

    spawned_pgids: list[int] = []
    try:
        if spec.api_style == "anthropic":
            return _loop_anthropic(
                spec, api_key, prompt, cwd, env, deadline, remaining, cycle_closed, spawned_pgids,
            )
        return _loop_openai(
            spec, api_key, prompt, cwd, env, deadline, remaining, cycle_closed, spawned_pgids,
        )
    finally:
        for pgid in dict.fromkeys(spawned_pgids):
            _reap_process_group(pgid, grace=1.0)


OPENAI_COMPLETION_TOKENS_MODEL_RE = re.compile(r"^(?:o[134](?:$|[-.])|gpt-5(?:$|[-.]))")


def _uses_max_completion_tokens(spec: AgentSpec) -> bool:
    """Return True when an OpenAI reasoning/new-gen model requires max_completion_tokens."""
    model = (spec.api_model or "").strip().lower()
    if not model:
        return False
    explicit_openai_prefix = model.startswith("openai/")
    if explicit_openai_prefix:
        model = model[len("openai/"):]
    host = (urllib.parse.urlparse(spec.api_base).hostname or "").lower()
    is_openai_target = (
        spec.provider == "openai"
        or host == "api.openai.com"
        or host.endswith(".openai.com")
        or host.endswith(".openai.azure.com")
        or explicit_openai_prefix
    )
    if not is_openai_target:
        return False
    return bool(OPENAI_COMPLETION_TOKENS_MODEL_RE.match(model))


def _parse_env_nonneg_int(raw: str | None) -> int | None:
    if not isinstance(raw, str):
        return None
    val = raw.strip()
    return int(val) if val and val.isascii() and val.isdigit() else None


def _init_api_tool_env(env: dict[str, str]) -> tuple[dict[str, str], list[int | None]]:
    prior: list[int | None] = [
        _parse_env_nonneg_int(env.get("LOOM_CYCLE_TOKENS_IN")),
        _parse_env_nonneg_int(env.get("LOOM_CYCLE_TOKENS_OUT")),
    ]
    tool_env = dict(env)
    tool_env.pop("LOOM_CYCLE_TOKENS_IN", None)
    tool_env.pop("LOOM_CYCLE_TOKENS_OUT", None)
    _sync_token_env(tool_env, [None, None], prior)
    return tool_env, prior


def _sync_token_env(
    tool_env: dict[str, str],
    totals: list[int | None],
    prior: list[int | None] | None = None,
) -> None:
    off_in = prior[0] if prior else None
    off_out = prior[1] if prior else None
    if totals[0] is not None or off_in is not None:
        tool_env["LOOM_CYCLE_TOKENS_IN"] = str((off_in or 0) + (totals[0] or 0))
    if totals[1] is not None or off_out is not None:
        tool_env["LOOM_CYCLE_TOKENS_OUT"] = str((off_out or 0) + (totals[1] or 0))


def _post_api_dict(
    url: str,
    payload: dict,
    headers: dict[str, str],
    timeout: float,
    in_keys: str | tuple[str, ...],
    out_key: str,
    totals: list[int | None],
) -> dict:
    data = _http_post_json(url, payload, headers, timeout)
    if not isinstance(data, dict):
        raise AgentError(f"invalid API response: expected JSON object, got {type(data).__name__}")
    if data.get("error"):
        raise AgentError(str(data["error"])[:240])
    _accumulate_usage(data.get("usage"), in_keys, out_key, totals)
    return data


def _api_error_result(spec: AgentSpec, exc: Exception, totals: list[int | None]) -> RunResult:
    if isinstance(exc, RateLimitError):
        return RunResult(
            ok=False, reason=f"{spec.label}: {exc}",
            rate_limited=True, retry_after=exc.retry_after,
            tokens_in=totals[0], tokens_out=totals[1],
        )
    msg = f"{spec.label}: {exc}"
    return RunResult(
        ok=False, reason=msg, rate_limited=is_rate_limit_error(msg),
        tokens_in=totals[0], tokens_out=totals[1],
    )


def _loop_openai(
    spec: AgentSpec,
    api_key: str,
    prompt: str,
    cwd: Path,
    env: dict[str, str],
    deadline: float | None,
    remaining: Callable[[], float],
    cycle_closed: Callable[[], bool],
    spawned_pgids: list[int],
) -> RunResult:
    url = f"{spec.api_base.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    tools = [{"type": "function", "function": t} for t in TOOL_DEFS]
    messages: list[dict] = [{"role": "user", "content": prompt}]
    totals: list[int | None] = [None, None]
    tool_env, prior_tokens = _init_api_tool_env(env)

    for turn_idx in range(spec.max_turns):
        if deadline is not None and time.monotonic() >= deadline:
            return RunResult(ok=False, reason=f"{spec.label} timed out", tokens_in=totals[0], tokens_out=totals[1])
        try:
            req_payload: dict = {"model": spec.api_model, "messages": messages, "tools": tools}
            if spec.max_tokens is not None:
                tok_key = "max_completion_tokens" if _uses_max_completion_tokens(spec) else "max_tokens"
                req_payload[tok_key] = spec.max_tokens
            data = _post_api_dict(
                url, req_payload, headers, min(180.0, remaining()), "prompt_tokens", "completion_tokens", totals,
            )
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise AgentError("invalid API response: missing choices[0]")
            msg = choices[0].get("message")
            if not isinstance(msg, dict):
                raise AgentError("invalid API response: choices[0].message must be a JSON object")
            raw_tool_calls = msg.get("tool_calls")
            if raw_tool_calls is not None and not isinstance(raw_tool_calls, list):
                raise AgentError("invalid API response: tool_calls must be a list")
            tool_calls = raw_tool_calls or []
            if any(not isinstance(c, dict) for c in tool_calls):
                raise AgentError("invalid API response: tool_calls entries must be JSON objects")
        except (RateLimitError, AgentError, KeyError, IndexError, TypeError) as exc:
            return _api_error_result(spec, exc, totals)

        _sync_token_env(tool_env, totals, prior_tokens)

        raw_content = msg.get("content")
        if isinstance(raw_content, str):
            content_val: str | None = raw_content
        elif raw_content is None:
            content_val = None if tool_calls else ""
        else:
            content_val = str(raw_content)
        assistant_entry: dict = {"role": "assistant", "content": content_val}
        if tool_calls:
            assistant_entry["tool_calls"] = tool_calls
        if msg.get("reasoning_content") is not None:
            assistant_entry["reasoning_content"] = msg["reasoning_content"]
        messages.append(assistant_entry)

        if not tool_calls:
            if msg.get("content"):
                print(str(msg["content"]).strip(), flush=True)
            return RunResult(ok=True, tokens_in=totals[0], tokens_out=totals[1])

        added_tool_msgs = 0
        for call in tool_calls:
            if deadline is not None and time.monotonic() >= deadline:
                return RunResult(ok=False, reason=f"{spec.label} timed out", tokens_in=totals[0], tokens_out=totals[1])
            raw_id = call.get("id")
            call_id = raw_id if isinstance(raw_id, str) else ("" if raw_id is None else str(raw_id))
            fn = call.get("function") if isinstance(call.get("function"), dict) else {}
            raw_name = fn.get("name")
            if not isinstance(raw_name, str) or not raw_name.strip():
                result = "error: invalid tool call: missing tool name"
            else:
                raw_args = fn.get("arguments")
                try:
                    if isinstance(raw_args, dict):
                        parsed: dict = raw_args
                    elif isinstance(raw_args, str):
                        if not raw_args.strip():
                            raise ValueError("tool arguments must be a JSON object")
                        parsed = json.loads(raw_args)
                    else:
                        raise ValueError("tool arguments must be a JSON object")
                    if not isinstance(parsed, dict):
                        raise ValueError("tool arguments must be a JSON object")
                    result = _exec_tool(
                        raw_name, parsed, cwd, tool_env, min(300.0, remaining()), track_pgids=spawned_pgids,
                    )
                except (json.JSONDecodeError, ValueError, TypeError, RecursionError) as exc:
                    result = f"error: invalid tool arguments: {exc}"
            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": result,
            })
            added_tool_msgs += 1
            if cycle_closed():
                return RunResult(ok=True, tokens_in=totals[0], tokens_out=totals[1])
        if added_tool_msgs and spec.max_turns >= 4 and turn_idx == spec.max_turns - 4:
            messages[-1]["content"] += WRAP_UP_WARNING

    return RunResult(
        ok=False, reason=f"{spec.label} reached max turns ({spec.max_turns})",
        tokens_in=totals[0], tokens_out=totals[1],
    )


def _loop_anthropic(
    spec: AgentSpec,
    api_key: str,
    prompt: str,
    cwd: Path,
    env: dict[str, str],
    deadline: float | None,
    remaining: Callable[[], float],
    cycle_closed: Callable[[], bool],
    spawned_pgids: list[int],
) -> RunResult:
    url = f"{spec.api_base.rstrip('/')}/messages"
    headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    if api_key:
        headers["x-api-key"] = api_key
    tools = [
        {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
        for t in TOOL_DEFS
    ]
    messages: list[dict] = [{"role": "user", "content": prompt}]
    max_tokens = spec.max_tokens if spec.max_tokens is not None else DEFAULT_ANTHROPIC_MAX_TOKENS
    totals: list[int | None] = [None, None]
    tool_env, prior_tokens = _init_api_tool_env(env)

    for turn_idx in range(spec.max_turns):
        if deadline is not None and time.monotonic() >= deadline:
            return RunResult(ok=False, reason=f"{spec.label} timed out", tokens_in=totals[0], tokens_out=totals[1])
        try:
            data = _post_api_dict(
                url,
                {"model": spec.api_model, "max_tokens": max_tokens, "messages": messages, "tools": tools},
                headers,
                min(180.0, remaining()),
                ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"),
                "output_tokens",
                totals,
            )
            raw_blocks = data.get("content")
            if raw_blocks is not None and not isinstance(raw_blocks, list):
                raise ValueError("missing content blocks")
            blocks = raw_blocks or []
        except (RateLimitError, AgentError, ValueError, TypeError) as exc:
            return _api_error_result(spec, exc, totals)

        _sync_token_env(tool_env, totals, prior_tokens)

        messages.append({"role": "assistant", "content": blocks})
        uses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
        if not uses:
            texts = [str(b.get("text", "")).strip() for b in blocks
                     if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
            if texts:
                print("\n".join(texts), flush=True)
            return RunResult(ok=True, tokens_in=totals[0], tokens_out=totals[1])

        results = []
        for block in uses:
            if deadline is not None and time.monotonic() >= deadline:
                return RunResult(ok=False, reason=f"{spec.label} timed out", tokens_in=totals[0], tokens_out=totals[1])
            raw_id = block.get("id")
            tool_use_id = raw_id if isinstance(raw_id, str) else ("" if raw_id is None else str(raw_id))
            raw_name = block.get("name")
            raw_input = block.get("input")
            if not isinstance(raw_name, str) or not raw_name.strip():
                output = "error: invalid tool call: missing tool name"
            elif not isinstance(raw_input, dict):
                output = "error: invalid tool arguments: tool input must be a JSON object"
            else:
                output = _exec_tool(
                    raw_name, raw_input, cwd, tool_env,
                    min(300.0, remaining()), track_pgids=spawned_pgids,
                )
            results.append({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": output,
            })
            if cycle_closed():
                return RunResult(ok=True, tokens_in=totals[0], tokens_out=totals[1])
        if results and spec.max_turns >= 4 and turn_idx == spec.max_turns - 4:
            results[-1]["content"] += WRAP_UP_WARNING
        messages.append({"role": "user", "content": results})

    return RunResult(
        ok=False, reason=f"{spec.label} reached max turns ({spec.max_turns})",
        tokens_in=totals[0], tokens_out=totals[1],
    )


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
