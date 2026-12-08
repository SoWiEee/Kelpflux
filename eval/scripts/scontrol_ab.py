#!/usr/bin/env python3
"""Ordering-actuated A/B (paper §5.8) — does giving the RL agent control of the
dispatch ORDER (not just node) beat Slurm's own Backfill/FCFS ordering?

FINAL method = ordering-only, native Priority actuation. The served policy is
rolled forward over a deterministic, arrival-aware two-node drain (in-memory,
repeated ``/act`` calls; jobs enter the pending set only after their arrival, and
the policy sees the same rolling top-16 window as the live select interface) to
read its full dispatch ORDER. Each job is then submitted UNHELD at its arrival
time and immediately given a fixed administrator ``scontrol update Priority=N``
(``direct_set_prio`` — sticks only on unheld jobs; setting it while held gets
recomputed by multifactor). Slurm's OWN in-process backfill scheduler then
actuates by that priority at native speed and PLACES jobs freely (no ``-w`` pin)
— RL owns ORDER, Slurm owns PLACEMENT + TIMING.

Why this shape (two confounds removed): (i) an out-of-process hold/poll-release
loop injects ~30-100 s/cycle of idle actuation latency that collapses every
policy onto Backfill (~+35%); (ii) pinning RL's node with ``sbatch -w`` under
poisson arrival serializes the cluster (a high-prio job pinned to a busy node
can't be backfilled elsewhere → ~1 concurrent). Order-only actuation avoids both
and — since §5.2/table 6b showed RL *placement* has no robust benefit — isolates
the pure *ordering* effect.

Arms (``--arm``): ``priority`` (RL ORDER via fixed Priority — §5.8 static, decision-
faithful but reacts to a modeled drain), ``reorder`` (Option B — the deployable
non-blocking periodic re-prioritization, run_reorder_arm), ``backfill`` and ``fcfs``
(Slurm-native controls, no RL).
Workload ``--real-workload`` = real CUDA AiMix (BERT/ResNet/Qwen/cuBLAS); default
= ``sleep <rt>`` holding ``mps:<req>`` (wait-dominated proxy). Arrival ``--arrival-mode
poisson`` (mean gap = mean(runtime)/oversub) or ``burst``. Compares JCT / wait
tail from sacct.

Usage (driven by run_step3_prio.sh across an oversub load sweep):
  python -m eval.scripts.scontrol_ab --arm priority --n-jobs 150 --seed 42 \
      --real-workload --arrival-mode poisson --oversub 6 --out-json out.json
"""
from __future__ import annotations
import argparse, csv, json, os, subprocess, sys, threading, time, urllib.request
import shlex
import numpy as np
from sim.loader import generate_by_family
from services.rl_scheduler.placement_controller import (
    SlurmJob, SlurmNode, build_act_payload, post_act)
from eval.scripts.live_ab_heavytail import (
    LiveJob, AiMixWorkloadSpec, LlmWorkloadSpec, gen_workload)
from eval.scripts.tail_metrics import summarize_gpu_samples, summarize_live_records

NS = "slurm"; CTL = "slurm-controller-0"
LOGIN = "slurm-login-7f8cfbc48-c875f"
NODES = ["slurm-worker-gpu-rtx4070-0", "slurm-worker-gpu-rtx3080-0"]
MPS_PER_GPU = 100
SERVE = "http://localhost:8003"
REAL_WORKLOAD = None  # set by main() from --real-workload; None → sleep+MPS
GPU_QUERY = ("nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,"
             "memory.total,power.draw --format=csv,noheader,nounits")
ACTIVE_STATES = frozenset({"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED"})


def _to_livejob(j: dict) -> LiveJob:
    """Adapt a gen_jobs() dict to the LiveJob shape AiMixWorkloadSpec.wrap()/
    time_min() expect. true_runtime_s drives the real work; reported (σ-noisy from
    gen_workload) drives --time via time_min()."""
    return LiveJob(job_id=j["jid"], arrival_offset_s=float(j.get("arrival", 0.0)),
                   true_runtime_s=float(j["rt"]),
                   reported_runtime_s=float(j.get("reported", j["rt"])),
                   mps_req=int(j["mps"]), job_class=j.get("cls", "batch"),
                   gpu_type=j.get("gtype", "rtx4070"))


def wrap_and_time(j: dict) -> tuple[str, int]:
    """(--wrap payload, --time minutes) for one job — real AiMix workload when
    REAL_WORKLOAD is set (module-level, from --real-workload), else sleep+MPS."""
    if REAL_WORKLOAD is None:
        return f"sleep {int(round(j['rt']))}", 5
    lj = _to_livejob(j)
    return REAL_WORKLOAD.wrap(lj), REAL_WORKLOAD.time_min(lj)


def submission_command(job: dict) -> str:
    wrap, minutes = wrap_and_time(job)
    command = shlex.join(["sbatch", "-p", "gpu", f"--gres=mps:{job['mps']}",
                          f"--time={minutes}", "-J", f"sc{job['jid'].split('-')[-1]}",
                          "--wrap", wrap])
    job["submit_command"] = command
    job["workload_command"] = wrap
    return command


def submit_stream(jobs, submit_one):
    """Submit jobs at their poisson ``arrival`` offsets (real-time paced) — the
    queue builds up over time exactly as in run_heavy150 (arrival_mode=poisson),
    instead of a single 150-job burst. submit_one(job) does the per-job sbatch
    (+priority for the priority arm). Burst streams (arrival≈0) submit near-instantly."""
    t0 = time.time()
    for j in sorted(jobs, key=lambda x: x.get("arrival", 0.0)):
        dt = j.get("arrival", 0.0) - (time.time() - t0)
        if dt > 0:
            time.sleep(dt)
        submit_one(j)


def _exec(pod, script, timeout=60):
    if pod.startswith("slurm-login-"):
        resolved = subprocess.run(
            ["kubectl", "get", "pods", "-n", NS, "-l", "app=slurm-login",
             "-o", "jsonpath={.items[0].metadata.name}"],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip()
        if resolved:
            pod = resolved
    r = subprocess.run(["kubectl", "exec", "-n", NS, pod, "--", "bash", "-lc", script],
                       capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip()


def _active_job_ids():
    """Return only jobs Slurm still considers active; MinJobAge keeps old rows in squeue."""
    out = _exec(CTL, "squeue -h -o '%i|%T' 2>/dev/null")
    active = set()
    for line in out.splitlines():
        parts = line.split("|", 1)
        if len(parts) == 2 and parts[1] in ACTIVE_STATES:
            active.add(parts[0])
    return active


def _float_or_none(value):
    try:
        return float(value.strip())
    except (AttributeError, TypeError, ValueError):
        return None


def _gpu_sample(node):
    """Read one node's GPUs through its worker pod; failures are non-fatal."""
    out = _exec(node, GPU_QUERY, timeout=15)
    samples = []
    for index, row in enumerate(csv.reader(out.splitlines(), skipinitialspace=True)):
        if len(row) < 5:
            continue
        gpu_util, memory_util = _float_or_none(row[0]), _float_or_none(row[1])
        memory_used, memory_total = _float_or_none(row[2]), _float_or_none(row[3])
        pressure = (memory_used / memory_total * 100.0
                    if memory_used is not None and memory_total and memory_total > 0 else None)
        samples.append({
            "node": node,
            "gpu_index": index,
            "gpu_util_pct": gpu_util,
            "memory_util_pct": memory_util,
            "memory_used_mib": memory_used,
            "memory_total_mib": memory_total,
            "memory_pressure_pct": pressure,
            "power_w": _float_or_none(row[4]),
            "sample_ts": time.time(),
        })
    return samples


def start_gpu_telemetry(interval=1.0):
    """Start best-effort per-node nvidia-smi sampling for one evaluation run."""
    samples = []
    stop = threading.Event()
    warned = set()

    def sample_once():
        for node in NODES:
            try:
                samples.extend(_gpu_sample(node))
            except Exception as exc:  # telemetry must never block scheduling
                if node not in warned:
                    print(f"[telemetry] {node} unavailable: {exc}", flush=True)
                    warned.add(node)

    def loop():
        sample_once()
        while not stop.wait(interval):
            sample_once()

    thread = threading.Thread(target=loop, name="gpu-telemetry", daemon=True)
    thread.start()
    return stop, thread, samples


def reload_serve(ckpt_path, serve=SERVE, timeout=30):
    """Hot-swap the served checkpoint (serve.py /reload). Absolute path so the
    serve process — running from an arbitrary cwd — always resolves it."""
    import os
    ckpt = os.path.abspath(ckpt_path)
    data = json.dumps({"checkpoint": ckpt}).encode()
    req = urllib.request.Request(serve.rstrip("/") + "/reload", data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read().decode() or "{}")
    print(f"[reload] {out.get('variant')} obs={out.get('obs_dim')} "
          f"act={out.get('n_actions')} ← {ckpt}", flush=True)
    return out


def gen_jobs(n, seed, target_max, arrival_mode="poisson", oversub=2.0, sigma=1.0):
    """Same job stream as run_heavy150_aimix_5arm.sh: delegate to gen_workload
    (the canonical LiveJob generator) so arrival times, runtime compression, σ-noise
    and per-class MPS all match the prior campaign exactly. arrival_mode='poisson'
    gives spread-out arrivals (mean gap = mean(true)/oversub) — jobs arrive faster
    than served, so a queue BUILDS but is never the whole 150-job burst at once."""
    live = gen_workload("aimix", n_jobs=n, seed=seed, sigma=sigma,
                        target_max_s=target_max, mps_oversub=oversub,
                        arrival_mode=arrival_mode)
    out = []
    for j in live:
        out.append({"jid": j.job_id, "cls": j.job_class, "mps": int(j.mps_req),
                    "rt": j.true_runtime_s, "reported": j.reported_runtime_s,
                    "gtype": j.gpu_type, "arrival": j.arrival_offset_s,
                    "submit": j.arrival_offset_s})
    return out


def squeue_snapshot():
    """Return (held_pending list of SlurmJob, node free_mps dict) from squeue."""
    out = _exec(CTL, "squeue -h -o '%i|%T|%r|%b|%N|%V|%j' 2>/dev/null")
    running_mps = {n: 0 for n in NODES}
    held = []
    for line in out.splitlines():
        p = line.split("|")
        if len(p) < 7:
            continue
        jid, state, reason, tres, node, subt, name = p
        mps = 0
        for tok in tres.replace("gres:", "").split(","):
            if "mps" in tok:
                try: mps = int(tok.split(":")[-1])
                except: pass
        if state == "RUNNING" and node in running_mps:
            running_mps[node] += mps
        elif state == "PENDING" and "JobHeld" in reason:
            held.append((jid, name, mps))
    # per-node capacity = MPS_PER_GPU (each node has 1 GPU × mps:100, CfgTRES
    # gres/mps=100, OverSubscribe=NO). NOT ×2 — that stale 2-GPU/node assumption
    # (a) made RL over-release so the overflow queued in Slurm PRIORITY order,
    # overriding RL's ordering, and (b) fed the model free_mps/mps_per_gpu ratios
    # up to 2.0 it never saw in training (mps:100 → max 1.0) — out-of-distribution.
    nodes = [SlurmNode(name=n, free_mps=max(0, MPS_PER_GPU - running_mps[n]),
                       running_jobs=0, gpu_type="rtx4070" if "4070" in n else "rtx3080")
             for n in NODES]
    return held, nodes


def precompute_schedule(jobs, serve=SERVE):
    """Roll the SERVED policy forward against a deterministic, ARRIVAL-AWARE drain
    to read off the dispatch order+node it would impose, then hand that order to
    Slurm as fixed priorities (see run_priority_arm). Returns {jid: rank}, {jid: node}.

    Arrival-aware so it matches the real system under poisson arrival: a job only
    becomes eligible after its ``arrival`` offset, and the policy sees a ROLLING
    TOP-16 window of the currently-arrived-and-waiting queue (build_act_payload
    already truncates to TOP_K=16, sorted by submit_ts=arrival → oldest-waiting
    first) — exactly the top-16 select+place interface the live policy uses. The
    sim clock advances to the next event = min(next arrival, next completion).
    Reactive→static conversion (cf. sim FixedPriorityScheduler)."""
    all_jobs = {j["jid"]: dict(j) for j in jobs}
    arrivals = sorted(all_jobs.values(), key=lambda j: j.get("arrival", 0.0))
    ai = 0                              # index into arrivals not yet released
    free = {n: MPS_PER_GPU for n in NODES}
    running = []                       # (end_time, node, mps)
    t = 0.0
    pending = {}                       # jid -> job (arrived, not dispatched)
    rank, node_of, counter = {}, {}, 0

    def release_arrivals():
        nonlocal ai
        while ai < len(arrivals) and arrivals[ai].get("arrival", 0.0) <= t + 1e-9:
            pending[arrivals[ai]["jid"]] = arrivals[ai]; ai += 1

    release_arrivals()
    while pending or ai < len(arrivals) or running:
        progressed = False
        while pending:
            # submit_ts = arrival → build_act_payload's top-16 window = oldest-waiting 16.
            sjobs = [SlurmJob(job_id=jid, name="x", state="PENDING", reason="JobHeld",
                              mps_req=j["mps"], gpu_count=1, gpu_type=j["gtype"],
                              runtime=j["rt"], submit_ts=j.get("arrival", 0.0))
                     for jid, j in pending.items()]
            fnodes = [SlurmNode(name=n, free_mps=int(free[n]), running_jobs=0,
                                gpu_type="rtx4070" if "4070" in n else "rtx3080") for n in NODES]
            try:
                act = post_act(build_act_payload(sjobs, fnodes, mps_per_gpu=MPS_PER_GPU),
                               scheduler_url=serve, timeout=10)
            except Exception:
                act = {}
            sel = act.get("selected_job_id"); node_j = act.get("node_j")
            node = need = None
            if sel in pending and node_j is not None and 0 <= int(node_j) < len(NODES):
                sel_node = NODES[int(node_j)]
                if free[sel_node] >= pending[sel]["mps"]:
                    jid, node, need = sel, sel_node, pending[sel]["mps"]
                else:
                    sel = None  # RL pick doesn't fit its node → first-fit
            else:
                sel = None
            if sel is None:  # RL abstained / no-fit → first-fit oldest-waiting
                pick = None
                for cand in sorted(pending, key=lambda s: pending[s].get("arrival", 0.0)):
                    for n in NODES:
                        if free[n] >= pending[cand]["mps"]:
                            pick = (cand, n, pending[cand]["mps"]); break
                    if pick:
                        break
                if not pick:
                    break  # nothing fits current free_mps → advance time
                jid, node, need = pick
            assert node is not None and need is not None
            rank[jid] = counter; node_of[jid] = node; counter += 1
            free[node] -= need
            running.append((t + pending[jid]["rt"], node, need))
            pending.pop(jid); progressed = True
        # advance the clock to the next event (arrival or completion)
        next_arr = arrivals[ai].get("arrival", 0.0) if ai < len(arrivals) else None
        next_end = min((e for e, _, _ in running), default=None)
        cands = [x for x in (next_arr, next_end) if x is not None]
        if not cands:
            break
        t = max(t, min(cands))
        # free any jobs that finished at/before t
        still = []
        for e, node, mps in running:
            if e <= t + 1e-9:
                free[node] += mps
            else:
                still.append((e, node, mps))
        running = still
        release_arrivals()
        if not progressed and not pending and ai >= len(arrivals) and not running:
            break
    # any never-dispatched (shouldn't happen) → append in arrival order
    for j in arrivals:
        if j["jid"] not in rank:
            rank[j["jid"]] = counter; node_of[j["jid"]] = NODES[0]; counter += 1
    return rank, node_of


RELEASE_BASE, RELEASE_SPACING = 5_000_000, 10_000  # rank 0 → highest Slurm Priority


def run_priority_arm(jobs):
    """Actuate RL's ORDERING natively: precompute the policy's dispatch order
    (arrival-aware, rolling top-16), then submit each job at its poisson arrival,
    UNHELD, and right after submit set its Slurm ``Priority`` from the precomputed
    rank via ``scontrol update`` (direct_set_prio — sticks on an unheld job; a
    priority set while held is recomputed away). Slurm's own in-process backfill
    scheduler then orders the queued jobs by that fixed priority AND places them
    freely — RL owns ORDER, Slurm owns PLACEMENT+TIMING.

    NB: we deliberately DO NOT ``-w`` pin the RL-chosen node. Pinning killed
    concurrency under poisson (a high-priority job pinned to a busy node blocks
    while the other node idles — Slurm can't backfill a pinned job elsewhere;
    under burst every node always had a ready pinned job so it didn't bite). Since
    RL PLACEMENT showed no benefit anyway (§5.2/table 6b), isolating RL ORDERING
    (priority only, Slurm places) is both the cleaner test of the §5.8 thesis and
    removes the serialization confound — placement is then identical to the
    Backfill/FCFS controls, so the comparison is purely about ordering."""
    rank, _node_of = precompute_schedule(jobs)
    sid_rank = {}

    def submit_one(j):
        jid = j["jid"]; r = rank.get(jid, len(jobs))
        sid = _exec(LOGIN, submission_command(j) + " 2>&1 | grep -oE '[0-9]+'").strip()
        if sid:
            _exec(CTL, f"scontrol update jobid={sid} Priority={RELEASE_BASE - r * RELEASE_SPACING} 2>&1")
            sid_rank[sid] = r

    submit_stream(jobs, submit_one)
    print(f"[priority] {len(sid_rank)} jobs submitted+prioritized (order-only, Slurm places) "
          f"over {'poisson' if any(j.get('arrival',0)>3 for j in jobs) else 'burst'} arrivals",
          flush=True)
    return list(sid_rank)


def run_reorder_arm(jobs):
    """Option B — periodic re-prioritization (the DEPLOYABLE production form). Jobs are
    submitted UNHELD at their poisson arrival (NON-BLOCKING; Slurm runs them normally), and
    a background loop every ``REORDER_INTERVAL`` s re-ranks the CURRENT pending queue by the
    RL policy and writes those ranks as fixed ``Priority`` (direct_set_prio — sticks on
    unheld). Slurm's own backfill then actuates by the current priority at native speed.

    Unlike §5.8 static (precompute the WHOLE order once), B re-evaluates against the LIVE
    pending set each cycle → it reacts to real completions/arrivals without
    the held-job actuation-latency confound (it only nudges priorities on already-queued jobs,
    never holds them). Unlike C it is FAIL-SAFE: if the loop dies, jobs keep running under
    Slurm's own priority — nothing is stuck. Placement is left to Slurm (§5.2: RL placement no
    robust benefit; -w serializes). See services/rl_scheduler/reorder_daemon.py for the pure
    loop reused here."""
    import threading
    from services.rl_scheduler.reorder_daemon import reorder_loop, RELEASE_BASE as RB, RELEASE_SPACING as RS
    interval = float(os.environ.get("REORDER_INTERVAL", "3"))
    meta = {}; lock = threading.Lock(); submitted = {"done": False}

    def submit_one(j):
        sid = _exec(LOGIN, submission_command(j) + " 2>&1 | grep -oE '[0-9]+'").strip()
        if sid:
            with lock:
                meta[sid] = dict(j)

    def submitter():
        submit_stream(jobs, submit_one); submitted["done"] = True

    def get_state():
        _held, snodes = squeue_snapshot()
        free = {n.name: n.free_mps for n in snodes}
        out = _exec(CTL, "squeue -h -o '%i|%T|%j' 2>/dev/null")
        pend = []
        with lock:
            for line in out.splitlines():
                p = line.split("|")
                if len(p) < 3:
                    continue
                jid, state, _name = p
                if state == "PENDING" and jid in meta:
                    pend.append((jid, meta[jid]["mps"], meta[jid].get("arrival", 0.0)))
        return pend, free

    def set_priorities(prio):
        if prio:
            _exec(CTL, "; ".join(f"scontrol update jobid={s} Priority={p} 2>&1"
                                 for s, p in prio.items()), timeout=120)

    def is_done():
        with lock:
            if not (submitted["done"] and len(meta) >= len(jobs)):
                return False
        live = _active_job_ids()
        with lock:
            return not (live & set(meta))

    th = threading.Thread(target=submitter, daemon=True); th.start()
    reorder_loop(get_state, set_priorities, is_done, interval=interval,
                 mps_per_gpu=MPS_PER_GPU, nodes=NODES, serve=SERVE,
                 on_error=lambda e: print(f"[reorder] cycle err (fail-safe): {e}", flush=True))
    with lock:
        ids = list(meta.keys())
    print(f"[reorder] Option B: {len(ids)} jobs re-prioritized live "
          f"(interval={interval}s, non-blocking, Slurm places)", flush=True)
    return ids


def run_backfill_arm(jobs):
    """Baseline: submit every job UNHELD (no -w, no priority) at its poisson arrival
    time — Slurm's own scheduler picks both order AND node. Used for BOTH the Backfill
    control (SchedulerType=sched/backfill) and FCFS (sched/builtin + priority/basic);
    submission is identical, only the orchestrator's cluster config differs."""
    ids = []

    def submit_one(j):
        sid = _exec(LOGIN, submission_command(j) + " 2>&1 | grep -oE '[0-9]+'").strip()
        if sid: ids.append(sid)

    submit_stream(jobs, submit_one)
    print(f"[backfill] submitted {len(ids)} jobs over poisson arrivals (Slurm schedules)", flush=True)
    return ids


def wait_done(ids, timeout=1800):
    deadline = time.time() + timeout
    while time.time() < deadline:
        live = _active_job_ids() & set(ids)
        if not live:
            return
        time.sleep(10)


def _dt(s):
    from datetime import datetime
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S").timestamp()
    except Exception:
        return None


def collect_job_records(ids, jobs):
    """Return completed per-job timing records from Slurm accounting."""
    if not ids:
        return []
    name2job = {f"sc{j['jid'].split('-')[-1]}": j for j in jobs}
    idcsv = ",".join(ids)
    out = _exec(CTL, f"sacct -X -P -n -j {idcsv} "
                       "-o JobID,JobName,Submit,Start,End,State,NodeList 2>/dev/null")
    records = []
    for line in out.splitlines():
        p = line.split("|")
        if len(p) < 7 or not p[5].startswith("COMPLETED"):
            continue
        job = name2job.get(p[1])
        sub, sta, end = _dt(p[2]), _dt(p[3]), _dt(p[4])
        if job is None or sub is None or end is None:
            continue
        records.append({
            "jid": job["jid"], "cls": job.get("cls", "batch"),
            "mps": int(job.get("mps", 0)), "runtime": float(job.get("rt", 0.0)),
            "arrival": float(job.get("arrival", 0.0)), "node": p[6],
            "submit_ts": sub, "start_ts": sta, "end_ts": end,
            "jct": end - sub, "wait": (sta - sub if sta is not None else None),
            "slurm_job_id": p[0],
            "submit_command": job.get("submit_command", ""),
            "workload_command": job.get("workload_command", ""),
        })
    return records


def collect_jct(ids, jobs=None):
    """Backward-compatible JCT/wait arrays used by the existing console output."""
    if jobs is None:
        idcsv = ",".join(ids)
        out = _exec(CTL, f"sacct -X -P -n -j {idcsv} -o JobID,Submit,Start,End,State 2>/dev/null")
        records = []
        for line in out.splitlines():
            p = line.split("|")
            if len(p) < 5 or not p[4].startswith("COMPLETED"):
                continue
            sub, sta, end = _dt(p[1]), _dt(p[2]), _dt(p[3])
            if sub is not None and end is not None:
                records.append({"jct": end - sub,
                                "wait": (sta - sub if sta is not None else None)})
    else:
        records = collect_job_records(ids, jobs)
    jcts = np.asarray([r["jct"] for r in records], dtype=float)
    waits = np.asarray([r["wait"] for r in records if r["wait"] is not None], dtype=float)
    return jcts, waits


def collect_order_log(ids, jobs, path, records=None):
    """Per-job REALIZED dispatch record for the §5.8 B-vs-static ordering-mechanism analysis.
    Joins sacct Submit/Start/End (by JobName = sc<jid-suffix>) with each job's KNOWN runtime
    and arrival (from the deterministic gen_jobs stream), so a downstream analyzer can rank by
    the ACTUAL start time and correlate that realized order with runtime (SJF-ness) / arrival
    (FCFS-ness) and measure long-job tail protection — under whichever actuation (reorder/B vs
    priority/static) produced it. Writes one JSON object per COMPLETED job to ``path``."""
    records = records if records is not None else collect_job_records(ids, jobs)
    recs = []
    for r in records:
        if r.get("start_ts") is None:
            continue
        recs.append({"jid": r["jid"], "cls": r.get("cls", "?"), "rt": r["runtime"],
                     "arrival": r.get("arrival", 0.0), "mps": r.get("mps", 0),
                     "submit": r["submit_ts"], "start": r["start_ts"], "end": r["end_ts"],
                     "node": r.get("node", "")})
    with open(path, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    print(f"[order-log] wrote {path} (n={len(recs)})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["reorder", "backfill", "priority", "fcfs"], required=True)
    ap.add_argument("--n-jobs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-max", type=float, default=20.0)
    ap.add_argument("--reload-ckpt", default="",
                    help="POST /reload this checkpoint into serve before the run; empty = no reload")
    ap.add_argument("--out-json", default="",
                    help="write legacy jct/wait arrays plus metrics and per-job records here")
    ap.add_argument("--order-log", default="",
                    help="write per-job realized dispatch records (jid,cls,rt,arrival,"
                         "submit,start,end) as JSONL here — for the §5.8 B-vs-static "
                         "ordering-mechanism analysis (analyze_order_realized.py)")
    ap.add_argument("--real-workload", action="store_true",
                    help="run real AiMix GPU jobs (BERT/ResNet/Qwen/cuBLAS, §5.2/6b) "
                         "instead of sleep+MPS (§5.8's wait-dominated proxy)")
    ap.add_argument("--llm-model", default="/shared/models/qwen05b",
                    help="Qwen model path for --real-workload's llm class")
    ap.add_argument("--arrival-mode", choices=["poisson", "burst"], default="poisson",
                    help="poisson (default; spread arrivals, matches run_heavy150) "
                         "or burst (all ~t0). poisson builds a queue over time.")
    ap.add_argument("--oversub", type=float, default=2.0,
                    help="MPS oversubscription factor → poisson mean gap = mean(rt)/oversub")
    ap.add_argument("--sigma", type=float, default=1.0,
                    help="lognormal σ on the REPORTED runtime estimate (drives --time)")
    ap.add_argument("--gpu-telemetry-interval", type=float,
                    default=float(os.environ.get("GPU_TELEMETRY_INTERVAL", "1")),
                    help="nvidia-smi sampling interval in seconds (0 disables telemetry)")
    a = ap.parse_args()
    if a.real_workload:
        global REAL_WORKLOAD
        REAL_WORKLOAD = AiMixWorkloadSpec(llm=LlmWorkloadSpec(model=a.llm_model))
    if a.reload_ckpt:
        reload_serve(a.reload_ckpt)
    jobs = gen_jobs(a.n_jobs, a.seed, a.target_max, arrival_mode=a.arrival_mode,
                    oversub=a.oversub, sigma=a.sigma)
    span = max((j.get("arrival", 0.0) for j in jobs), default=0.0)
    print(f"[{a.arm}] {len(jobs)} aimix jobs seed={a.seed} rt<={a.target_max}s "
          f"arrival={a.arrival_mode} span={span:.0f}s", flush=True)
    telemetry_enabled = a.gpu_telemetry_interval > 0 and os.environ.get("GPU_TELEMETRY", "1") != "0"
    telemetry = start_gpu_telemetry(a.gpu_telemetry_interval) if telemetry_enabled else None
    if a.arm == "reorder":
        ids = run_reorder_arm(jobs)
    elif a.arm == "priority":
        ids = run_priority_arm(jobs)
    elif a.arm in ("backfill", "fcfs"):
        ids = run_backfill_arm(jobs)
    wait_done(ids)
    if telemetry is not None:
        stop, thread, samples = telemetry
        stop.set()
        thread.join(timeout=max(2.0, a.gpu_telemetry_interval * 2))
    else:
        samples = []
    records = collect_job_records(ids, jobs)
    jct = np.asarray([r["jct"] for r in records], dtype=float)
    wait = np.asarray([r["wait"] for r in records if r["wait"] is not None], dtype=float)
    metrics = summarize_live_records(records, a.n_jobs)
    metrics.update(summarize_gpu_samples(samples, NODES))
    if len(jct):
        print(f"\n=== {a.arm}  n={len(jct)}  "
              f"JCT p50={np.percentile(jct,50):.0f} p95={np.percentile(jct,95):.0f} "
              f"p99={np.percentile(jct,99):.0f} max={jct.max():.0f} | "
              f"wait p95={np.percentile(wait,95):.0f} max={wait.max():.0f}")
    else:
        print(f"=== {a.arm}: no completed jobs")
    if a.out_json:
        with open(a.out_json, "w") as fh:
            json.dump({"arm": a.arm, "seed": a.seed, "n_jobs": a.n_jobs,
                       "reload_ckpt": a.reload_ckpt,
                       "jct": jct.tolist(), "wait": wait.tolist(),
                       "metrics": metrics, "jobs": records}, fh)
        print(f"[out] wrote {a.out_json} (n={len(jct)})", flush=True)
    if a.order_log:
        collect_order_log(ids, jobs, a.order_log, records=records)


if __name__ == "__main__":
    sys.exit(main())
