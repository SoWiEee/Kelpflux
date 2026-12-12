import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.inventory_agent_text import classify, files, inventory


class InventoryTest(unittest.TestCase):
    def test_inventory_is_deterministic_and_does_not_recurse_into_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            for relative in ("AGENTS.md", ".claude/skills/example/SKILL.md",
                             ".cursor/rules/example.mdc", "runs/result.md",
                             ".venv/lib/package.md", "docs/context-audit/result.md"):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# Heading\n\nDo not mutate live GPUs.\n", encoding="utf-8")
            (root / "linked.md").symlink_to(root / "AGENTS.md")
            manifest, claims = inventory(root)
            self.assertEqual(len(manifest), 4)
            self.assertEqual(len(claims), 3)
            self.assertEqual(inventory(root), (manifest, claims))
            for record in manifest:
                raw = (root / record["path"]).read_bytes()
                self.assertEqual(record["bytes"], len(raw))
                self.assertEqual(record["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertNotIn(root / "linked.md", files(root))

    def test_unknown_text_is_not_silently_classified_or_deleted(self):
        category, _ = classify("docs/paper.md", "A GPU serves workloads.")
        self.assertEqual(category, "pending_review")
        category, _ = classify("AGENTS.md", "Do not change live GPU state unless the user explicitly requests it.")
        self.assertEqual(category, "irreducible_judgment")


if __name__ == "__main__":
    unittest.main()
