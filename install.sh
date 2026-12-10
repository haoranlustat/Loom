#!/usr/bin/env bash
# Install the Loom skill for one or more coding agents.
#
#   ./install.sh claude            Claude Code
#   ./install.sh codex             Codex
#   ./install.sh antigravity       Antigravity
#   ./install.sh grok              Grok Build
#   ./install.sh all               all four
#   ./install.sh /path/to/skills   any custom skills directory (e.g. DeepSeek Harness)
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

if [ $# -eq 0 ]; then
  echo "usage: ./install.sh claude|codex|antigravity|grok|all|/path/to/skills [...]" >&2
  exit 1
fi

agents=("$@")
[ "$1" = "all" ] && agents=(claude codex antigravity grok)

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
done

echo
echo "To use the tool yourself, give it a short name:"
echo "  alias loom=\"python3 $dir/loom/scripts/loom.py\""
