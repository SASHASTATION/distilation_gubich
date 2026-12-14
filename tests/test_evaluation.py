"""Guard completion bias, time coverage, sample deviation, and physical-trace comparisons."""

import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from traffic_distillation.evaluation.compare import POLICIES, aggregate
from traffic_distillation.evaluation.metrics import physical_trace_hash, read_metrics


class EvaluationTests(unittest.TestCase):
    def test_metrics_exclude_unfinished_trips_but_count_all_stopped_vehicles(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps({"seconds": 2, "seed": 42, "controller": "test"}))
            (path / "summary.xml").write_text('''<summary>
<step time="0" halting="2" inserted="2" arrived="0" running="2" waiting="0" collisions="0" teleports="0"/>
<step time="1" halting="0" inserted="2" arrived="1" running="1" waiting="0" collisions="0" teleports="0"/>
</summary>''')
            (path / "tripinfo.xml").write_text('''<tripinfos>
<tripinfo id="finished" arrival="1" duration="1" waitingTime="0.5" timeLoss="0.2" vaporized=""/>
<tripinfo id="unfinished" arrival="-1" duration="999" waitingTime="999" timeLoss="999"/>
</tripinfos>''')
            metrics = read_metrics(path)
            self.assertEqual(metrics["arrived"], 1)
            self.assertEqual(metrics["remaining"], 1)
            self.assertEqual(metrics["mean_waiting_time_s"], 0.5)
            self.assertEqual(metrics["mean_trip_duration_s"], 1)
            self.assertEqual(metrics["mean_halting"], 1)
            self.assertEqual(metrics["halting_vehicle_seconds"], 2)
            (path / "config.json").write_text(json.dumps({"seconds": 3, "seed": 42, "controller": "test"}))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                read_metrics(path)

    def test_sample_standard_deviation_and_missing_trip_metrics(self):
        rows = []
        keys = ("mean_waiting_time_s", "mean_trip_duration_s", "mean_halting", "arrived", "remaining",
                "mean_time_loss_s", "max_halting", "halting_vehicle_seconds", "waiting_for_insertion")
        for policy in POLICIES:
            for value in (1, 3):
                rows.append({"policy": policy, **{key: value for key in keys}, "mean_time_loss_s": None})
        stats = aggregate(rows)
        for policy in POLICIES:
            self.assertEqual(stats[policy]["mean_waiting_time_s"]["mean"], 2)
            self.assertAlmostEqual(stats[policy]["mean_waiting_time_s"]["std"], sqrt(2))
            self.assertIsNone(stats[policy]["mean_time_loss_s"]["mean"])
            self.assertEqual(stats[policy]["mean_time_loss_s"]["n"], 0)

    def test_trace_equality_ignores_comments_but_detects_physical_changes(self):
        with TemporaryDirectory() as directory:
            source = Path(directory)
            (source / "first.xml").write_text('<!-- generated at time A --><fcd-export><timestep time="0"/></fcd-export>')
            (source / "second.xml").write_text('<!-- generated at time B --><fcd-export><timestep time="0"/></fcd-export>')
            self.assertEqual(physical_trace_hash(source, "first.xml"), physical_trace_hash(source, "second.xml"))
            (source / "second.xml").write_text('<fcd-export><timestep time="1"/></fcd-export>')
            self.assertNotEqual(physical_trace_hash(source, "first.xml"), physical_trace_hash(source, "second.xml"))


if __name__ == "__main__":
    unittest.main()
