import shlex
import unittest

from gui.replay import Replay, replay_command
from gui.server import _normalise_live_job


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.job = {"jid": "aimix-00001", "cls": "llm", "mps": 75,
                    "node": "slurm-worker-gpu-rtx3080-0",
                    "submit_ts": 100, "start_ts": 110, "end_ts": 130}

    def test_old_commands_are_explicit_templates(self):
        command, source = replay_command(self.job)
        self.assertEqual(source, "reconstructed")
        self.assertEqual(shlex.split(command)[:4], ["sbatch", "-p", "gpu", "--gres=mps:75"])
        self.assertIn("<未記錄>", command)
        self.assertNotIn("--nodelist", command)

    def test_recorded_commands_are_preserved(self):
        self.job["submit_command"] = "sbatch --wrap='echo <script>'"
        self.assertEqual(replay_command(self.job), (self.job["submit_command"], "recorded"))

    def test_lifecycle_does_not_expose_future_placement(self):
        replay = Replay({"jobs": [self.job]}, seconds=30)
        self.assertEqual(replay.snapshot(0)["jobs"][0]["node"], "")
        running = replay.snapshot(11)["jobs"][0]
        self.assertEqual(running["node"], self.job["node"])
        self.assertIsNone(running["mps"]["allocated"])
        final = replay.snapshot(30)
        self.assertEqual(final["jobs"], [])
        self.assertEqual(final["history"][0]["jct_seconds"], 30)
        self.assertEqual(final["history"][0]["runtime_seconds"], 20)
        self.assertEqual(final["gpu_metrics"], [])

    def test_live_command_fields_do_not_hide_submission(self):
        row = _normalise_live_job({"job_id": 1, "command": "/tmp/job.sh",
                                   "submit_line": "sbatch --gres=mps:25 /tmp/job.sh"})
        self.assertEqual(row["submit_command"], "sbatch --gres=mps:25 /tmp/job.sh")
        self.assertEqual(row["workload_command"], "/tmp/job.sh")


if __name__ == "__main__":
    unittest.main()
