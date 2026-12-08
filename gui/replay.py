"""Replay recorded evaluation jobs without querying the cluster."""

from __future__ import annotations

import argparse
import json
import shlex
import time
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from gui.server import Handler, LiveCollectionError


def replay_command(job: dict[str, Any]) -> tuple[str, str]:
    recorded = job.get("submit_command")
    if recorded:
        return str(recorded), "recorded"
    # Old files lack wrap/time parameters; never turn this template into an original command.
    template = shlex.join([
        "sbatch", "-p", "gpu", f"--gres=mps:{job['mps']}",
        "-J", f"sc{str(job['jid']).split('-')[-1]}",
        "--time=<未記錄>", "--wrap=<未記錄>",
    ])
    return template, "reconstructed"


class Replay:
    def __init__(self, payload: dict[str, Any], seconds: float = 300):
        self.jobs = payload["jobs"]
        if not self.jobs or seconds <= 0:
            raise ValueError("Replay requires jobs and a positive duration")
        self.begin = min(float(j["submit_ts"]) for j in self.jobs)
        self.end = max(float(j["end_ts"]) for j in self.jobs)
        for job in self.jobs:
            if not job["submit_ts"] <= job["start_ts"] <= job["end_ts"]:
                raise ValueError("Invalid recorded job timestamps")
        self.speed = (self.end - self.begin) / seconds
        self.started = time.monotonic()

    def snapshot(self, elapsed: float) -> dict[str, Any]:
        now = min(self.end, self.begin + max(0, elapsed) * self.speed)
        active, history = [], []
        for raw in self.jobs:
            if raw["submit_ts"] > now:
                continue
            complete = raw["end_ts"] <= now
            running = raw["start_ts"] <= now
            command, provenance = replay_command(raw)
            row = {
                "job_id": str(raw["jid"]), "job_name": str(raw.get("cls", "")),
                "state": "COMPLETED" if complete else "RUNNING" if running else "PENDING",
                "node": raw.get("node", "") if running else "",
                "gpu": {"count": 1 if running else 0, "index": 0},
                "mps": {"requested": raw["mps"], "allocated": None},
                "submit_ts": raw["submit_ts"],
                "start_ts": raw["start_ts"] if running else None,
                "end_ts": raw["end_ts"] if complete else None,
                "jct_seconds": raw["end_ts"] - raw["submit_ts"] if complete else None,
                "wait_seconds": raw["start_ts"] - raw["submit_ts"] if running else None,
                "runtime_seconds": raw["end_ts"] - raw["start_ts"] if complete else None,
                "submit_command": command, "command_source": provenance,
                "partition": "gpu",
                "workload_command": str(raw.get("workload_command") or ""),
            }
            (history if complete else active).append(row)
        nodes = [{"name": name, "mps_capacity": 100, "mps_allocated": None,
                  "state": "實驗節點"} for name in sorted({j["node"] for j in self.jobs if j.get("node")})]
        return {
            "source": "experiment-replay",
            "updated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
            "jobs": active, "history": sorted(history, key=lambda j: j["end_ts"], reverse=True),
            "nodes": nodes, "gpu_metrics": [], "scheduler": {},
        }

    def collect(self) -> dict[str, Any]:
        return self.snapshot(time.monotonic() - self.started)

    def trace(self, trace_id: str) -> dict[str, object]:
        raise LiveCollectionError("實驗紀錄未保存 trace")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--seconds", type=float, default=300)
    args = parser.parse_args()
    replay = Replay(json.loads(args.record.read_text()), args.seconds)

    class ReplayHandler(Handler):
        payload_provider = replay.collect
        trace_provider = replay.trace

    print(f"Replay: http://127.0.0.1:{args.port}/ (no cluster access)", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), ReplayHandler)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
