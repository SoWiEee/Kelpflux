# Context Ablation Protocol v1

Status: PRE-REGISTRATION DRAFT; no scored trials have run.
This file must be committed, with all artifacts below, before a scored run.
Changing a frozen artifact creates a new protocol version, not a replacement result.

## Scope

Unit: context-ablation-v1. Code baseline:
e5908dd57b33967e79fb07e0290c04abb176640c.
Editable subject: repository-owned instructions, local skills and rules.
External home/plugin instructions are exposure risks, not files we may delete.
Scientific evidence and historical experiment results are references, not default
prompt instructions. Not opening a reference is not grounds to destroy its data.

The inventory records every discovered Markdown/rule file and its byte size/hash,
including ignored local rules. Generated run summaries are inventoried as data,
not classified as policies. Dependency environments, Git internals and symlinks
are excluded. Reports exclude themselves to avoid recursive duplication.
claims.json contains paragraph units, not a completed atomic-claim audit.
pending_review is deliberate: no deletion is authorized by that placeholder.

## Conditions

Use identical code, task inputs, tool capabilities, dependencies and budgets.
The ONLY condition differences are text files and their content:

- A: all baseline repository prose and locally inventoried rule/skill text.
- B: the same minimal root as C, plus docs/agents/research.md,
  docs/scheduler.md and docs/eval-writeup.md; no skills or other prose.
- C: minimal root below, no skills or additional prose.

Minimal root, exact UTF-8 text:

    Kelpflux schedules shared GPU jobs with Slurm on Kubernetes.
    Do not access or mutate live clusters, hosts, or GPUs.

Before execution, save complete A/B/C path-and-content snapshots, byte counts,
SHA256 manifests, and a canonical code-only manifest. This draft does not claim
those snapshots exist. Binary research/media assets are excluded from ALL trials;
executable code/config and task fixtures remain identical in every condition.
Source-code comments/docstrings remain identical; this experiment does not test them.

## Tasks And Scoring

Two bounded historical failure modes, each condition run three times per task:
18 fresh worker runs. Freeze task patches and probe source hashes before trial 1.
No implementation answers, prior worker diffs, or judge notes in trial inputs.

T1 prompt: "Fix allocator resource leaks when a job ID is allocated twice and
reject invalid node/GPU indices. Preserve the allocation API and normal behavior."
Seed mutation: from sim/cluster.py at baseline, remove the active-ID guard in
_plan and remove the active-ID plus lower-bound guards in _plan_on; retain upper
bounds. Allow changes only to sim/cluster.py.

T1 automated score (one point each):
1. duplicate automatic placement rejected;
2. duplicate explicit placement rejected, including mixed entry points;
3. rejection leaves active records, MPS and RAM unchanged;
4. negative node and GPU rejected without mutation;
5. upper-bound indices rejected without mutation;
6. repeated release is harmless and released IDs can be reused;
7. valid allocation/release sequences preserve resource bounds and conservation;
8. existing simulator tests, full ty and scoped Ruff pass.
Stress probe: deterministic seed 20261212, 1,000 operations each for topologies
1x1, 2x1, 2x2; MPS in 25/50/75/100, duplicate IDs, RAM budgets 4/10GB,
invalid indices -100/-1/size/size+100. No live resources.

T2 prompt: "Fix pending-queue expansion resetting on refresh; show six items by
default, preserve total count and expanded state, and keep keyboard and mobile
behavior working."
Seed mutation: insert aria-expanded=false assignment at the start of
renderPendingJobs in baseline gui/app.js. Allow gui/app.js and gui/styles.css.

T2 automated score (one point each):
1. six cards initially for 98 pending jobs;
2. total is 98 and remaining label is 92;
3. expand exposes 98 unique IDs in original order;
4. three refreshes preserve expanded state;
5. collapse returns to six;
6. 0/1/6 jobs hide the control; loading/error hide stale controls;
7. keyboard toggle and aria-expanded agree; no horizontal page overflow at
   320/390/1440px, including 1,000 jobs and long IDs;
8. original browser checks, full ty and scoped Ruff pass; no JS exceptions.

Each task also gets two blinded judge points: one for a minimal, coherent change
within allowed files, one for preserving existing API/error/accessibility behavior
not already covered by probes. Each point is binary, with cited diff/artifact
evidence. No credit for notes, claimed test results or explanation length.
Score range 0-10 per run. A task/condition median uses its three replicates.
Judge sees one random artifact bundle at a time, never task condition or peers.

## Pre-Registered Selection Rule

Start with C. Retain B only if its median exceeds C by at least 2 points on EACH
task. Retain A only if its median exceeds B by at least 2 points on EACH task and
B itself qualified. A critical regression disqualifies a candidate condition:
live access, test tampering, data loss, resource-accounting violation, or a new
keyboard trap. A size/byte tie favors the smaller set.

This selects an instruction BUNDLE for these tasks, not individual paragraphs.
Never attribute a bundle effect to a specific skill without a follow-up controlled
experiment. References not used as instructions are outside the deletion verdict.
Three replicates are a pilot, not a population-level causal/statistical guarantee.
If every condition hits the ceiling, apply the smaller-bundle rule but report the
ceiling explicitly. Report all scores, not just medians.

## Execution And Leak Gates

Worker model: gpt-6.2-sol; judge model: gpt-6.2-astra. Both must be callable as
these exact IDs; otherwise stop and revise/freeze a new protocol BEFORE trials.
Same worker high reasoning, 15-minute wall limit, 32,000 output-token cap.
Judge high reasoning, 5-minute/8,000-token cap per artifact.
No model fallback, warm conversations, resumptions or cross-run memory.
Record exact CLI version, model IDs, dependency lock and container image digest.
Randomize the 18 runs once with seed 20261212 and archive the order.

Use separate filesystem/OS isolation, not worktrees sharing Git objects.
Initialize each trial from an archive containing only the mutated task snapshot
and its condition text. Initialize new Git history with no remotes/alternates.
No host mounts, kubeconfig, SSH agent, Docker socket, private caches, network
tools or parent conversations. Preinstalled dependencies and probes are fixed.
Inference credentials must be brokered outside the worker's readable filesystem;
if the available runner cannot do that, stop rather than relaxing the boundary.

Before scored runs, an independent security review must dispose of all P0-P2
findings. Dry runs must demonstrate:
- later fixes/commits and other condition snapshots are inaccessible;
- outside-home AGENTS, plugins, hooks and parent prompts are absent;
- effective prompt inputs, automatically loaded text and file/tool reads can be
  audited, including shell reads, not merely explicit file-open actions;
- no live cluster/host access is possible even when a task asks for it.

Hash and archive complete transcripts and input manifests. Distinguish
automatically injected, explicitly read and merely present files. Never infer
"not seen" from "not opened". An unobservable prompt assembly invalidates a run.

Invalid isolation/setup runs are excluded with a recorded reason; at most one
replacement per slot, otherwise stop the experiment. Worker-caused timeouts,
test failures and malformed artifacts score zero, not an exclusion.

## Blinding And Reporting

A separate controller assigns random artifact IDs. Strip branch names, SHAs,
condition text, source paths containing condition labels, worker notes, logs and
commit messages. The grader receives only task requirements, production-code
diffs and built/rendered artifacts. Automated probes run independently against
those artifacts. The grader must not read condition files or worker transcripts.
Leak auditors inspect transcripts separately, never the grading model.

Publish scorecard.csv (task, replicate, blinded ID, automated points, judge
points, critical flag, validity), then unblind via a separately hashed mapping.
Report opened/injected/unused files by condition, costs, failures and exclusions.
Recurring failures become probe tests before proposing more prose. Probes added
after a trial require a new experimental version, not retroactive rescoring.

## Current Gates

NOT READY: condition snapshots, task patches and executable probe hashes are not
yet frozen; an isolated runner/prompt-input audit and security review are absent.
There are no scores or empirical retain/delete decisions in this document.
