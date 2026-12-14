"""Check the generated scenario's routing, sensors, and reproducibility."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from traffic_distillation.config import REPOSITORY_ROOT
from traffic_distillation.simulation.prepare_unitsa import generate_scenario


SCENARIO = REPOSITORY_ROOT / "experiments/two_intersections_unitsa"


class CompatibleScenarioTests(unittest.TestCase):
    def test_routes_use_valid_connections_and_boundary_demand(self):
        root = ET.parse(SCENARIO / "network.net.xml").getroot()
        edges = {edge.get("id"): edge for edge in root.findall("edge") if edge.get("function") != "internal"}
        connections = {(c.get("from"), c.get("to")): c for c in root.findall("connection")}
        self.assertFalse(any(c.get("dir") == "t" for c in connections.values()))
        vehicles = ET.parse(SCENARIO / "routes.rou.xml").getroot().findall("vehicle")
        self.assertEqual(len(vehicles), 1800)
        origins = Counter()
        both = 0
        for index, vehicle in enumerate(vehicles):
            self.assertEqual(float(vehicle.get("depart")), index * 2)
            route = vehicle.find("route").get("edges").split()
            self.assertNotIn(edges[route[0]].get("from"), {"A0", "B0"})
            self.assertNotIn(edges[route[-1]].get("to"), {"A0", "B0"})
            visited = set()
            for pair in zip(route, route[1:]):
                self.assertIn(pair, connections)
                visited.add(connections[pair].get("tl"))
            self.assertTrue(visited & {"A0", "B0"})
            both += {"A0", "B0"} <= visited
            origins[route[0]] += 1
        self.assertEqual(len(origins), 6)
        self.assertEqual(set(origins.values()), {300})
        self.assertGreater(both, 0)

    def test_every_incoming_lane_has_a_detector_with_correct_labels(self):
        root = ET.parse(SCENARIO / "network.net.xml").getroot()
        expected = defaultdict(set)
        movements = defaultdict(set)
        lengths = {lane.get("id"): float(lane.get("length")) for lane in root.findall("edge/lane")}
        for connection in root.findall("connection"):
            if connection.get("tl") in {"A0", "B0"}:
                lane = f"{connection.get('from')}_{connection.get('fromLane')}"
                expected[(connection.get("tl"), connection.get("from"), lane)].add(connection.get("dir"))
                movements[connection.get("tl")].add((connection.get("from"), connection.get("dir")))
        detectors = ET.parse(SCENARIO / "detectors.add.xml").getroot().findall("laneAreaDetector")
        self.assertEqual(len(detectors), 16)
        actual = set()
        for detector in detectors:
            prefix, tls, edge, lane, directions = detector.get("id").split("--")
            self.assertEqual(prefix, "e2det")
            self.assertEqual(set(directions), expected[(tls, edge, lane)])
            self.assertEqual(detector.get("lane"), lane)
            self.assertGreater(float(detector.get("length")), 0)
            self.assertLessEqual(float(detector.get("pos")) + float(detector.get("length")), lengths[lane] + 0.001)
            actual.add((tls, edge, lane))
        self.assertEqual(actual, set(expected))
        self.assertEqual({tls: len(items) for tls, items in movements.items()}, {"A0": 12, "B0": 12})

    def test_same_seed_reproduces_network_routes_and_detectors(self):
        with TemporaryDirectory() as directory:
            first, second = Path(directory) / "first", Path(directory) / "second"
            generate_scenario(first, vehicles=24)
            generate_scenario(second, vehicles=24)
            for name in ("network.net.xml", "trips.trips.xml", "routes.rou.xml", "detectors.add.xml"):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)

    def test_tidal_profile_changes_axis_and_forms_real_platoons(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "tidal"
            manifest = generate_scenario(output, vehicles=1200, period=0.8, profile="tidal_peak")
            trips = ET.parse(output / "trips.trips.xml").getroot().findall("trip")
            times = [float(trip.get("depart")) for trip in trips]
            self.assertEqual(len(trips), 1200)
            self.assertEqual(times, sorted(set(times)))
            shares = [sum(t.get("from") in {"left0A0", "right0B0"} for t in trips[i:i+300]) / 300
                      for i in range(0, 1200, 300)]
            self.assertGreater(shares[1], 0.8)
            self.assertLess(shares[2], 0.2)
            self.assertGreater(shares[3], 0.8)
            self.assertTrue(all((timestamp - 720) % 60 < 30 for timestamp in times[900:]))
            self.assertEqual(manifest["demand_end_seconds"], 960)
            self.assertEqual(manifest["simulation_seconds"], 1080)
            self.assertEqual(manifest["drain_seconds_after_demand_horizon"], 120)
            self.assertIn('name = "two_intersections_tidal"', (output / "experiment.toml").read_text())
            before = (output / "manifest.json").read_bytes()
            with self.assertRaisesRegex(ValueError, "separate"):
                generate_scenario(output, profile="balanced")
            self.assertEqual((output / "manifest.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
