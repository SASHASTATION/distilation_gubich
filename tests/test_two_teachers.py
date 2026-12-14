"""Exercise real process isolation, local decision clocks, and recorded replay data."""

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from traffic_distillation.config import REPOSITORY_ROOT


class TwoTeacherExperimentTests(unittest.TestCase):
    def test_two_processes_control_only_their_assigned_light(self):
        with TemporaryDirectory() as directory:
            temporary = Path(directory)
            scenario = temporary / "scenario"
            shutil.copytree(REPOSITORY_ROOT / "experiments/two_intersections_unitsa", scenario)
            config = scenario / "experiment.toml"
            results = temporary / "results"
            config.write_text(config.read_text().replace(
                'results = "../../results/two_intersections_unitsa"',
                "results = " + json.dumps(str(results)),
            ))
            environment = dict(os.environ, MPLCONFIGDIR=str(temporary / "matplotlib"))
            completed = subprocess.run(
                [sys.executable, str(REPOSITORY_ROOT / "scripts/run_two_teachers.py"),
                 "--experiment", str(config), "--seconds", "17"],
                cwd=temporary, env=environment, capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            runs = list((results / "runs").glob("teacher-*"))
            self.assertEqual(len(runs), 1)
            source = runs[0]
            summary = json.loads((source / "run_summary.json").read_text())
            self.assertEqual(summary["simulated_seconds"], 17)
            owners = summary["models"]
            self.assertEqual(set(owners), {"A0", "B0"})
            self.assertEqual(len({summary["coordinator_pid"], owners["A0"]["pid"], owners["B0"]["pid"]}), 3)
            with (source / "decisions.csv").open() as stream:
                decisions = list(csv.DictReader(stream))
            for tls in ("A0", "B0"):
                local = [row for row in decisions if row["tls_id"] == tls]
                self.assertEqual(len(local), summary["decisions"][tls])
                self.assertEqual(float(local[0]["time_before_s"]), 0)
                for index, row in enumerate(local):
                    self.assertEqual(int(row["worker_pid"]), owners[tls]["pid"])
                    start, scheduled = float(row["time_before_s"]), float(row["scheduled_next_decision_s"])
                    self.assertEqual(scheduled - start, 8 if row["action"] == "0" else 5)
                    self.assertEqual(float(row["time_after_s"]), min(scheduled, 17))
                    if index + 1 < len(local):
                        self.assertEqual(float(local[index + 1]["time_before_s"]), scheduled)
                signals = ET.parse(source / f"tls_states_{tls}.xml").getroot()
                self.assertEqual({row.get("id") for row in signals}, {tls})
                self.assertEqual([float(row.get("time")) for row in signals], list(range(17)))
            frames = ET.parse(source / "trajectories.xml").getroot()
            self.assertEqual([float(frame.get("time")) for frame in frames], list(range(17)))


if __name__ == "__main__":
    unittest.main()
