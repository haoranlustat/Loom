"""Manifest and documentation invariant tests for Loom v1.0.0 (Track 3).

Standard library only (Python 3.11+):
    python3 -W default -m unittest tests/test_v10_ops.py -v
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestV10ManifestAndDocs(unittest.TestCase):
    def test_plugin_manifest_is_1_0_0(self):
        plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        semver = tuple(int(p) for p in plugin["version"].split("."))
        self.assertGreaterEqual(semver, (1, 0, 0))

    def test_readme_exact_title_all_six_figures_and_v10_highlights(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("# Loom: One Researcher, Ten Agent Research Threads\n", readme)
        for fig in (
            "assets/loom-hero.png",
            "assets/fig-problem.png",
            "assets/fig-goal.png",
            "assets/fig-budget.png",
            "assets/fig-resources.png",
            "assets/fig-loop.png",
        ):
            self.assertIn(fig, readme)
            self.assertTrue((REPO_ROOT / fig).is_file(), f"missing figure asset: {fig}")
        self.assertIn("strictly validated", readme)
        self.assertIn("max_completion_tokens", readme)
        self.assertIn("Linux or macOS", readme)

    def test_architecture_and_skill_sync_v10(self):
        arch = (REPO_ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
        self.assertIn("typo", arch)
        self.assertIn("max_completion_tokens", arch)
        self.assertIn("reset --hard", arch)

        skill = (REPO_ROOT / "skills" / "loom" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("typos", skill)
        self.assertIn("max_completion_tokens", skill)
        self.assertIn("destructive `git`", skill)


if __name__ == "__main__":
    unittest.main()
