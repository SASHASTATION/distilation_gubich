"""Проверки сценария без запуска SUMO и открытия TCP-порта."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import sumolib

from traffic_distillation.config import REPOSITORY_ROOT, load_experiment


class TwoIntersectionsTests(unittest.TestCase):
    def test_routes_reference_existing_edges(self):
        config = load_experiment()
        network = sumolib.net.readNet(str(config["network"]))
        self.assertEqual(
            len(network.getTrafficLights()),
            config["simulation"]["expected_traffic_lights"],
        )
        edges = {edge.getID() for edge in network.getEdges()}
        routes = ET.parse(config["routes"]).findall(".//route")
        self.assertTrue(routes, "Сценарий должен содержать маршруты")
        for route in routes:
            self.assertTrue(set(route.attrib["edges"].split()) <= edges)

    def test_command_works_outside_repository(self):
        with TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(REPOSITORY_ROOT / "scripts/inspect_network.py")],
                cwd=Path(directory), capture_output=True, text=True, timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Светофоров: 2", result.stdout)


if __name__ == "__main__":
    unittest.main()
