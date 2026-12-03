from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import JsonLogger, OperatorApp, _otel  # noqa: E402
from collector import ClusterStateCollector  # noqa: E402
from slurm import SlurmRestClient  # noqa: E402


def test_operator_reconnects_rest_after_startup_fallback(monkeypatch):
    rest = SlurmRestClient("http://slurm.invalid")
    state = SimpleNamespace(available=False, calls=0)

    def ping(*, retries=3):
        assert retries == 1
        assert rest.timeout == 2
        state.calls += 1
        return state.available

    monkeypatch.setattr(rest, "ping", ping)
    events = []
    app = OperatorApp.__new__(OperatorApp)
    app.rest = None
    app._configured_rest = rest
    app._rest_retry_at = 0
    app.collector = Mock(spec=ClusterStateCollector, _rest=None)
    app.logger = Mock(spec=JsonLogger)
    app.logger.emit.side_effect = lambda *args, **kwargs: events.append((args, kwargs))

    app._restore_rest_if_available()
    assert app.rest is None
    assert state.calls == 1

    state.available = True
    app._rest_retry_at = 0
    app._restore_rest_if_available()
    assert app.rest is rest
    assert rest.timeout == 10
    assert app.collector._rest is rest
    assert events == [(('slurm_rest_recovered',), {'query_mode': 'rest'})]

    app._restore_rest_if_available()
    assert state.calls == 2


def test_job_spans_follow_one_snapshot_across_partitions(monkeypatch):
    app = OperatorApp.__new__(OperatorApp)
    app._job_spans = {}
    app.rest = SlurmRestClient("http://slurm.invalid")
    app.logger = Mock(spec=JsonLogger)
    cpu = {"job_id": 1, "partition": "cpu", "job_state": "PENDING", "admin_comment": "otel=cpu"}
    gpu = {"job_id": 2, "partition": "gpu", "job_state": "RUNNING", "admin_comment": "otel=gpu"}
    jobs = [cpu, gpu]
    queries = []
    events = []

    def get_jobs(path):
        queries.append(path)
        return {"jobs": jobs}

    def start_span(name, *, context, attributes):
        job_id = attributes["job_id"]
        events.append(("start", job_id, name, context))
        return SimpleNamespace(end=lambda: events.append(("end", job_id, name, context)))

    monkeypatch.setattr(app.rest, "_get", get_jobs)
    monkeypatch.setattr(_otel, "get_tracer", lambda: SimpleNamespace(start_span=start_span))
    monkeypatch.setattr(_otel, "extract_context", lambda traceparent: traceparent)
    app._update_job_traces()
    app._update_job_traces()
    assert events == [("start", "1", "queue_wait", "cpu"), ("start", "2", "job_running", "gpu")]

    cpu["job_state"] = "RUNNING"
    jobs.remove(gpu)
    app._update_job_traces()
    assert events[2:] == [
        ("end", "2", "job_running", "gpu"),
        ("end", "1", "queue_wait", "cpu"),
        ("start", "1", "job_running", "cpu"),
    ]
    assert queries == ["/slurm/v0.0.39/jobs"] * 3
