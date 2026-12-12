# Agent Text Audit

This directory contains preparation, not a completed ablation result.

Run the inventory from the repository root:

    python3 scripts/inventory_agent_text.py

inventory.json lists paths, byte sizes, hashes, tracking status and scope.
claims.json extracts paragraph-sized review units and conservative triage.
These are not atomic claims. Entries marked pending_review have NOT been
classified; no mass deletion should be inferred from this output.
Classification rationales distinguish manual triage from automatic candidates.
Review compound paragraphs individually before any enforcement/deletion step.

The three intended dispositions are code/type restatement, mechanically
enforceable rule, and irreducible judgment. Source-of-truth scientific references
must first be separated from behavioral instructions; a trial about two coding
tasks does not establish that a paper, result table or architecture history is
worthless. Generated run Markdown is listed but excluded from the claim ledger.

Existing enforcement includes Ruff, ty, Helm tests, score parity, simulator,
operator and service tests. Commands documenting how to run them are not proof
that the surrounding prose is redundant or that they ran in a specific trial.
Live-operation consent remains necessary until an external tool boundary can
enforce it; a repository lint cannot constrain arbitrary shell tool calls.

See protocol.md for the proposed 18-run pilot and its pre-registered prune rule.
Its current status is blocked preparation, NOT empirical evidence. Current
session instructions and home/plugin skills are outside the editable repository
and can confound trials unless the future runner proves they are absent.
