#!/usr/bin/env bash
# Install the Loom skill for one or more coding agents.
#
#   ./install.sh claude              Claude Code
#   ./install.sh claude --hooks      Claude Code + install user-level PreToolUse/Stop hooks
#   ./install.sh codex               Codex
#   ./install.sh codex --hooks       Codex + install user-level PreToolUse/Stop/SessionStart hooks
#   ./install.sh antigravity         Antigravity
#   ./install.sh antigravity --hooks Antigravity + install user-level PreToolUse/Stop hooks
#   ./install.sh grok                Grok Build
#   ./install.sh all                 all four
#   ./install.sh all --hooks         all four + install Claude Code, Codex & Antigravity hooks
#   ./install.sh /path/to/skills     any custom skills directory (e.g. DeepSeek Harness)
#
# The skill is copied into each agent's user-level skills folder, so it is
# available in every project. Run it again to update.
set -euo pipefail

usage() {
  echo "usage: ./install.sh claude|codex|antigravity|grok|all|/path/to/skills [...] [--hooks]"
}

src="$(cd -- "$(dirname -- "$0")" && pwd -P)/skills/loom"
if [ ! -d "$src" ] || [ ! -f "$src/scripts/loom.py" ]; then
  echo "error: Loom skill source directory not found: $src" >&2
  exit 1
fi
src_real="$(cd -- "$src" && pwd -P)"

require_home() {
  if [ -z "${HOME:-}" ] || [ "$HOME" = "/" ]; then
    echo "error: HOME must be set to a valid user directory" >&2
    return 2
  fi
}

skills_dir() {
  case "$1" in
    claude)      require_home || return $?; printf '%s\n' "$HOME/.claude/skills" ;;
    codex)       require_home || return $?; printf '%s\n' "$HOME/.agents/skills" ;;
    antigravity) require_home || return $?; printf '%s\n' "$HOME/.gemini/config/skills" ;;
    grok)        require_home || return $?; printf '%s\n' "$HOME/.grok/skills" ;;
    '~/'*)       require_home || return $?; printf '%s\n' "$HOME/${1#"~/"}" ;;
    '~')         require_home || return $?; printf '%s\n' "$HOME" ;;
    */*)         printf '%s\n' "$1" ;;
    *)           return 1 ;;
  esac
}

install_hooks=0
end_opts=0
raw_agents=()
for arg in "$@"; do
  if [ "$end_opts" -eq 0 ]; then
    case "$arg" in
      -h|--help)
        usage
        exit 0
        ;;
      --hooks)
        install_hooks=1
        continue
        ;;
      --)
        end_opts=1
        continue
        ;;
      -*)
        echo "error: unknown option: $arg" >&2
        usage >&2
        exit 1
        ;;
    esac
  fi
  raw_agents+=("$arg")
done

if [ ${#raw_agents[@]} -eq 0 ]; then
  usage >&2
  exit 1
fi

agents=()
for item in "${raw_agents[@]}"; do
  if [ "$item" = "all" ]; then
    expanded=(claude codex antigravity grok)
  else
    expanded=("$item")
  fi
  for a in "${expanded[@]}"; do
    seen=0
    for existing in "${agents[@]+"${agents[@]}"}"; do
      [ "$existing" = "$a" ] && seen=1 && break
    done
    [ "$seen" -eq 0 ] && agents+=("$a")
  done
done

# Pre-validate every requested target and runtime requirement before mutating disk.
dirs=()
needs_hook_python=0
for agent in "${agents[@]}"; do
  rc=0
  dir="$(skills_dir "$agent")" || rc=$?
  if [ "$rc" -eq 2 ]; then
    exit 1
  elif [ "$rc" -ne 0 ]; then
    echo "unknown agent: $agent (expected claude, codex, antigravity, grok, all, or a path)" >&2
    exit 1
  fi
  if [ -z "$dir" ] || [ -z "${dir//\//}" ]; then
    echo "error: refusing unsafe install directory: $dir" >&2
    exit 1
  fi
  if [ -L "$dir" ] && [ ! -e "$dir" ]; then
    echo "error: refusing dangling symlink install directory: $dir" >&2
    exit 1
  fi
  if [ -e "$dir" ] && [ ! -d "$dir" ]; then
    echo "error: install path is not a directory: $dir" >&2
    exit 1
  fi
  dirs+=("$dir")
  case "$agent" in
    claude|codex|antigravity) needs_hook_python=1 ;;
  esac
done

if [ "$install_hooks" -eq 1 ] && [ "$needs_hook_python" -eq 1 ]; then
  if ! command -v python3 >/dev/null 2>&1; then
    echo "error: python3 not found in PATH (required for --hooks)" >&2
    exit 1
  fi
fi

home_real=""
if [ -n "${HOME:-}" ] && [ -d "$HOME" ]; then
  home_real="$(cd -- "$HOME" && pwd -P)"
fi

stage_dir=""
cleanup_stage() {
  if [ -n "$stage_dir" ] && [ -e "$stage_dir" ]; then
    rm -rf -- "$stage_dir"
  fi
}
trap cleanup_stage EXIT

claude_installed=""
codex_installed=""
antigravity_installed=""
last_target=""
for i in "${!agents[@]}"; do
  agent="${agents[$i]}"
  dir="${dirs[$i]}"
  mkdir -p -- "$dir"
  dir_real="$(cd -- "$dir" && pwd -P)"
  if [ "$dir_real" = "/" ]; then
    echo "error: refusing to install directly under /" >&2
    exit 1
  fi
  target="$dir_real/loom"
  if [ "$target" = "${HOME:-}" ] || { [ -n "$home_real" ] && [ "$target" = "$home_real" ]; } || [ "$target" = "$src_real" ]; then
    echo "error: refusing unsafe install target: $target" >&2
    exit 1
  fi
  case "$src_real/" in
    "$target/"*)
      echo "error: refusing to overwrite ancestor of source directory: $target" >&2
      exit 1
      ;;
  esac
  case "$dir_real/" in
    "$src_real/"*)
      echo "error: refusing to install inside source directory: $dir_real" >&2
      exit 1
      ;;
  esac
  if [ -L "$target" ]; then
    echo "error: refusing to overwrite symlink install target: $target" >&2
    exit 1
  fi
  if [ -e "$target" ] && [ ! -d "$target" ]; then
    echo "error: refusing to overwrite non-directory install target: $target" >&2
    exit 1
  fi
  stage_dir="$(mktemp -d "$dir_real/.loom.install.XXXXXX")"
  chmod 755 "$stage_dir"
  cp -R "$src_real/." "$stage_dir/"
  find "$stage_dir" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
  find "$stage_dir" -name '*.pyc' -type f -delete 2>/dev/null || true
  rm -rf -- "$target"
  mv -- "$stage_dir" "$target"
  stage_dir=""
  last_target="$target"
  echo "Loom installed for $agent: $target"
  if [ "$agent" = "claude" ]; then
    claude_installed="$target"
  elif [ "$agent" = "codex" ]; then
    codex_installed="$target"
  elif [ "$agent" = "antigravity" ]; then
    antigravity_installed="$target"
  fi
done

hooks_target_installed=0
if [ -n "$claude_installed" ]; then
  hooks_target_installed=1
  if [ "$install_hooks" -eq 1 ]; then
    python3 -B "$claude_installed/scripts/loom.py" hooks install --client claude --scope user
  else
    echo
    echo "Optional: enforce Loom guards in interactive Claude Code sessions:"
    echo "  python3 \"$claude_installed/scripts/loom.py\" hooks install --scope user"
  fi
fi

if [ -n "$codex_installed" ]; then
  hooks_target_installed=1
  if [ "$install_hooks" -eq 1 ]; then
    python3 -B "$codex_installed/scripts/loom.py" hooks install --client codex --scope user
  else
    echo
    echo "Optional: enforce Loom guards in interactive Codex sessions:"
    echo "  python3 \"$codex_installed/scripts/loom.py\" hooks install --client codex --scope user"
  fi
fi

if [ -n "$antigravity_installed" ]; then
  hooks_target_installed=1
  if [ "$install_hooks" -eq 1 ]; then
    python3 -B "$antigravity_installed/scripts/loom.py" hooks install --client antigravity --scope user
  else
    echo
    echo "Optional: enforce Loom guards in interactive Antigravity sessions:"
    echo "  python3 \"$antigravity_installed/scripts/loom.py\" hooks install --client antigravity --scope user"
  fi
fi

if [ "$hooks_target_installed" -eq 0 ] && [ "$install_hooks" -eq 1 ]; then
  echo
  echo "Note: --hooks installs Claude Code, Codex, or Antigravity hooks; run \`./install.sh claude --hooks\`, \`./install.sh codex --hooks\`, \`./install.sh antigravity --hooks\`, or \`./install.sh all --hooks\`." >&2
fi

echo
echo "To use the tool yourself, give it a short name:"
echo "  alias loom=\"python3 '$last_target/scripts/loom.py'\""
