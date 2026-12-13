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

src="$(cd "$(dirname "$0")" && pwd)/skills/loom"

skills_dir() {
  case "$1" in
    claude)      echo "$HOME/.claude/skills" ;;
    codex)       echo "$HOME/.agents/skills" ;;
    antigravity) echo "$HOME/.gemini/config/skills" ;;
    grok)        echo "$HOME/.grok/skills" ;;
    '~/'*)       echo "$HOME/${1#"~/"}" ;;
    '~')         echo "$HOME" ;;
    */*)         echo "$1" ;;
    *)           return 1 ;;
  esac
}

install_hooks=0
raw_agents=()
for arg in "$@"; do
  if [ "$arg" = "--hooks" ]; then
    install_hooks=1
  else
    raw_agents+=("$arg")
  fi
done

if [ ${#raw_agents[@]} -eq 0 ]; then
  echo "usage: ./install.sh claude|codex|antigravity|grok|all|/path/to/skills [...] [--hooks]" >&2
  exit 1
fi

agents=("${raw_agents[@]}")
[ "${raw_agents[0]}" = "all" ] && agents=(claude codex antigravity grok)

claude_installed=""
codex_installed=""
antigravity_installed=""
for agent in "${agents[@]}"; do
  if ! dir="$(skills_dir "$agent")"; then
    echo "unknown agent: $agent (expected claude, codex, antigravity, grok, all, or a path)" >&2
    exit 1
  fi
  mkdir -p "$dir"
  rm -rf "$dir/loom"
  cp -R "$src" "$dir/loom"
  find "$dir/loom" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
  echo "Loom installed for $agent: $dir/loom"
  if [ "$agent" = "claude" ]; then
    claude_installed="$dir/loom"
  elif [ "$agent" = "codex" ]; then
    codex_installed="$dir/loom"
  elif [ "$agent" = "antigravity" ]; then
    antigravity_installed="$dir/loom"
  fi
done

hooks_target_installed=0
if [ -n "$claude_installed" ]; then
  hooks_target_installed=1
  if [ "$install_hooks" -eq 1 ]; then
    python3 "$claude_installed/scripts/loom.py" hooks install --client claude --scope user
  else
    echo
    echo "Optional: enforce Loom guards in interactive Claude Code sessions:"
    echo "  python3 \"$claude_installed/scripts/loom.py\" hooks install --scope user"
  fi
fi

if [ -n "$codex_installed" ]; then
  hooks_target_installed=1
  if [ "$install_hooks" -eq 1 ]; then
    python3 "$codex_installed/scripts/loom.py" hooks install --client codex --scope user
  else
    echo
    echo "Optional: enforce Loom guards in interactive Codex sessions:"
    echo "  python3 \"$codex_installed/scripts/loom.py\" hooks install --client codex --scope user"
  fi
fi

if [ -n "$antigravity_installed" ]; then
  hooks_target_installed=1
  if [ "$install_hooks" -eq 1 ]; then
    python3 "$antigravity_installed/scripts/loom.py" hooks install --client antigravity --scope user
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
echo "  alias loom=\"python3 $dir/loom/scripts/loom.py\""
