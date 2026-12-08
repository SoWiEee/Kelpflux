import shlex

from eval.scripts import scontrol_ab as harness


def test_submission_records_exact_shell_safe_command(monkeypatch):
    wrap = "python train.py --name 'a b' | tee run.log"
    monkeypatch.setattr(harness, "wrap_and_time", lambda job: (wrap, 5))
    job = {"jid": "aimix-00001", "mps": 75}
    command = harness.submission_command(job)
    tokens = shlex.split(command)
    assert tokens[:4] == ["sbatch", "-p", "gpu", "--gres=mps:75"]
    assert tokens[-2:] == ["--wrap", wrap]
    assert job["submit_command"] == command
    assert job["workload_command"] == wrap


def test_accounting_records_preserve_commands(monkeypatch):
    job = {"jid": "aimix-00001", "mps": 75, "rt": 10,
           "submit_command": "sbatch --wrap='python train.py'",
           "workload_command": "python train.py"}
    monkeypatch.setattr(harness, "_exec", lambda *args: (
        "123|sc00001|2026-09-17T09:31:14|2026-09-17T09:31:15|"
        "2026-09-17T09:31:25|COMPLETED|slurm-worker-gpu-rtx3080-0|"))
    record = harness.collect_job_records(["123"], [job])[0]
    assert record["slurm_job_id"] == "123"
    assert record["submit_command"] == job["submit_command"]
    assert record["workload_command"] == job["workload_command"]
