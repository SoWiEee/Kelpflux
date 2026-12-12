"""Inventory text conservatively: automatic triage is not a deletion verdict."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

SKIP = {".git", "node_modules", "__pycache__", ".cache"}
REPORT = "docs/context-audit/"
GUIDES = {"AGENTS.md", "CLAUDE.md", "docs/agents/operations.md",
          "docs/agents/research.md", "docs/agents/testing.md"}


def files(root: Path) -> list[Path]:
    found = []
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith(".venv")]
        for name in names:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink() or relative.startswith(REPORT):
                continue
            if path.suffix.lower() in {".md", ".mdc"} or name in {".cursorrules", ".clinerules"}:
                found.append(path)
    return sorted(found)


def classify(path: str, text: str) -> tuple[str, str]:
    if path == "CLAUDE.md" and "AGENTS.md" in text:
        return "restates_code_or_types", "manual: duplicate routing; compatibility entrypoint not yet evaluated"
    if path in GUIDES:
        if "explicit" in text and ("authorization" in text or "requests it" in text):
            return "irreducible_judgment", "manual: retain consent until an external tool boundary enforces it"
        if "checkpoint" in text or "historical experiment" in text:
            return "mechanically_enforceable", "manual: shape tests and artifact provenance; not fully enforced"
        if chr(96) * 3 in text or "CI lint:" in text or "型別檢查" in text:
            return "mechanically_enforceable", "candidate: executable check; review before deleting setup documentation"
        if "code lives" in text or "There is no Node" in text:
            return "restates_code_or_types", "manual: source/package layout"
        if "Keep training" in text or "long experiment recipes" in text:
            return "irreducible_judgment", "manual: information placement"
    return "pending_review", "not classified automatically; reference facts are not automatically instructions"


def inventory(root: Path) -> tuple[list[dict], list[dict]]:
    tracked = set(subprocess.check_output(
        ["git", "-C", str(root), "ls-files"], text=True).splitlines())
    manifest, claims = [], []
    for file in files(root):
        path = file.relative_to(root).as_posix()
        raw = file.read_bytes()
        rule = path in GUIDES or path.startswith((".claude/", ".cursor/", ".agents/", ".codex/"))
        generated = path.startswith(("runs/", "eval/results/", ".codegraph/"))
        manifest.append({"path": path, "bytes": len(raw),
                         "sha256": hashlib.sha256(raw).hexdigest(),
                         "tracked": path in tracked,
                         "kind": "generated_reference" if generated else "agent_policy" if rule else "reference"})
        if generated:
            continue
        paragraph, start = [], 0
        lines = raw.decode("utf-8", errors="replace").splitlines()
        for number, line in enumerate([*lines, ""], 1):
            if line.strip():
                if not paragraph:
                    start = number
                paragraph.append(line)
            elif paragraph:
                text = "\n".join(paragraph)
                if not all(item.startswith("#") for item in paragraph):
                    category, rationale = classify(path, text)
                    claims.append({"path": path, "start": start, "end": number - 1,
                                   "text": text, "category": category, "rationale": rationale})
                paragraph = []
    return manifest, claims


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("docs/context-audit"))
    args = parser.parse_args()
    manifest, claims = inventory(args.root.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in (("inventory", manifest), ("claims", claims)):
        (args.output / f"{name}.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(manifest)} files; {len(claims)} paragraph units (not atomic claims).")
    print(f"{sum(c['category'] == 'pending_review' for c in claims)} units require manual classification.")


if __name__ == "__main__":
    main()
