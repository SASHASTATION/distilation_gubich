"""Prepare network, demand, and E2 detectors for the two-intersection experiment."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from traffic_distillation.config import REPOSITORY_ROOT


DEFAULT_OUTPUT = REPOSITORY_ROOT / "experiments/two_intersections_unitsa"
GENERATOR = "traffic_distillation.simulation.prepare_unitsa"


def write_xml(path, root):
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def check_routes(network_root, routes_root):
    """Reject invalid adjacent edges and routes that bypass both traffic lights."""
    connections = {(c.attrib["from"], c.attrib["to"]): c for c in network_root.findall("connection")}
    both = 0
    for vehicle in routes_root.findall("vehicle"):
        edges = vehicle.find("route").attrib["edges"].split()
        visited = set()
        for pair in zip(edges, edges[1:]):
            if pair not in connections or connections[pair].get("dir") == "t":
                raise ValueError(f"Invalid route for vehicle {vehicle.attrib['id']}: {pair}")
            if connections[pair].get("tl"):
                visited.add(connections[pair].attrib["tl"])
        if not visited:
            raise ValueError(f"Vehicle {vehicle.attrib['id']} bypasses both intersections")
        both += visited == {"A0", "B0"}
    return both


def generate_scenario(output, seed=42, vehicles=1800, period=2.0, detector_length=200.0, profile="balanced"):
    import sumo  # noqa: F401 — sets SUMO_HOME for installed command-line tools
    import sumolib

    output = Path(output).resolve()
    if profile not in {"balanced", "tidal_peak"}:
        raise ValueError(f"Unknown demand profile: {profile}")
    scenario_name = "two_intersections_unitsa" if profile == "balanced" else "two_intersections_tidal"
    if output.exists() and any(output.iterdir()):
        manifest = output / "manifest.json"
        if not manifest.is_file() or json.loads(manifest.read_text()).get("generator") != GENERATOR:
            raise ValueError(f"Choose an empty --output-dir; {output} contains unrelated files")
        if json.loads(manifest.read_text()).get("demand_profile", "balanced") != profile:
            raise ValueError("Use a separate --output-dir for a different demand profile")
    with TemporaryDirectory(prefix="unitsa-scenario-") as temporary:
        staging = Path(temporary)
        netgenerate = sumolib.checkBinary("netgenerate")
        network_args = [
            "--grid", "--grid.x-number", "2", "--grid.y-number", "1",
            "--grid.length", "300", "--grid.attach-length", "200",
            "--default.lanenumber", "2", "--tls.guess", "--no-turnarounds",
            "--seed", str(seed),
        ]
        subprocess.run([netgenerate, *network_args, "--output-file", str(staging / "network.net.xml")],
                       check=True, capture_output=True, text=True)
        network = ET.parse(staging / "network.net.xml").getroot()
        tls_ids = sorted(tls.attrib["id"] for tls in network.findall("tlLogic"))
        if tls_ids != ["A0", "B0"]:
            raise ValueError(f"Unexpected traffic lights: {tls_ids}")
        edges = {edge.attrib["id"]: edge for edge in network.findall("edge") if edge.get("function") != "internal"}
        sources = sorted(key for key, edge in edges.items() if edge.get("from") not in tls_ids and edge.get("to") in tls_ids)
        sinks = sorted(key for key, edge in edges.items() if edge.get("from") in tls_ids and edge.get("to") not in tls_ids)
        rng = random.Random(seed)
        origins = (sources * ((vehicles + len(sources) - 1) // len(sources)))[:vehicles]
        rng.shuffle(origins)
        trips = ET.Element("routes")
        straight_destinations = {"left0A0": "B0right0", "right0B0": "A0left0",
                                 "bottom0A0": "A0top0", "top0A0": "A0bottom0",
                                 "bottom1B0": "B0top1", "top1B0": "B0bottom1"}
        horizon = vehicles * period
        for index, origin in enumerate(origins):
            depart = index * period
            if profile == "tidal_peak":
                phase = min(3, index * 4 // vehicles)
                ew_share = (1 / 3, 0.9, 0.1, 0.9)[phase]
                weights = [ew_share / 2 if edge in {"left0A0", "right0B0"} else (1 - ew_share) / 4 for edge in sources]
                origin = rng.choices(sources, weights=weights, k=1)[0]
                if phase == 3:
                    # Compress each minute's departures into its first 30 seconds.
                    elapsed = depart - horizon * 0.75
                    depart = horizon * 0.75 + math.floor(elapsed / 60) * 60 + (elapsed % 60) / 2
            # Excluding the entry boundary avoids trips requiring a U-turn.
            destinations = [sink for sink in sinks if edges[sink].get("to") != edges[origin].get("from")]
            if profile == "tidal_peak":
                destination = (straight_destinations[origin] if rng.random() < 0.8 else
                               rng.choice([edge for edge in destinations if edge != straight_destinations[origin]]))
            else:
                destination = rng.choice(destinations)
            ET.SubElement(trips, "trip", id=str(index), depart=f"{depart:.2f}",
                          **{"from": origin, "to": destination})
        write_xml(staging / "trips.trips.xml", trips)
        subprocess.run([
            sumolib.checkBinary("duarouter"), "--net-file", str(staging / "network.net.xml"),
            "--route-files", str(staging / "trips.trips.xml"), "--output-file", str(staging / "routes.rou.xml"),
            "--alternatives-output", os.devnull, "--routing-threads", "1", "--seed", str(seed), "--no-step-log",
        ], check=True, capture_output=True, text=True)
        routes = ET.parse(staging / "routes.rou.xml").getroot()
        if len(routes.findall("vehicle")) != vehicles:
            raise ValueError("Routing dropped vehicles")
        both = check_routes(network, routes)
        # Remove generated comments containing timestamps and temporary paths.
        write_xml(staging / "network.net.xml", network)
        write_xml(staging / "routes.rou.xml", routes)

        lane_directions = defaultdict(set)
        movements = defaultdict(set)
        for connection in network.findall("connection"):
            if connection.get("tl") not in tls_ids:
                continue
            tls, edge, direction = connection.get("tl"), connection.get("from"), connection.get("dir")
            if direction not in {"l", "r", "s"}:
                raise ValueError(f"Unsupported movement: {connection.attrib}")
            lane_directions[(tls, edge, connection.get("fromLane"))].add(direction)
            movements[tls].add(f"{edge}--{direction}")
        detectors = ET.Element("additional")
        for (tls, edge, lane_index), directions in sorted(lane_directions.items()):
            lane = next(lane for lane in edges[edge].findall("lane") if lane.get("index") == lane_index)
            length = min(detector_length, float(lane.get("length")))
            direction_flags = "".join(sorted(directions))
            ET.SubElement(detectors, "laneAreaDetector", {
                "id": f"e2det--{tls}--{edge}--{lane.get('id')}--{direction_flags}",
                "lane": lane.get("id"), "pos": f"{float(lane.get('length')) - length:.2f}",
                "length": f"{length:.2f}", "freq": "60", "file": "e2.output.xml", "friendlyPos": "true",
            })
        if any(len(movements[tls]) != 12 for tls in tls_ids):
            raise ValueError("Expected exactly 12 movements per intersection")
        write_xml(staging / "detectors.add.xml", detectors)
        sumocfg = ET.Element("configuration")
        inputs = ET.SubElement(sumocfg, "input")
        for key, filename in (("net-file", "network.net.xml"), ("route-files", "routes.rou.xml"),
                              ("additional-files", "detectors.add.xml")):
            ET.SubElement(inputs, key, value=filename)
        write_xml(staging / "scenario.sumocfg", sumocfg)
        results_path = Path(os.path.relpath(REPOSITORY_ROOT / "results" / scenario_name, output)).as_posix()
        simulation_seconds = 600 if profile == "balanced" else math.ceil(horizon) + 120
        (staging / "experiment.toml").write_text(f'''name = "{scenario_name}"
network = "network.net.xml"
routes = "routes.rou.xml"
trips = "trips.trips.xml"
additional = ["detectors.add.xml"]
sumocfg = "scenario.sumocfg"
reference = "{results_path}/reference"
results = "{results_path}"

[simulation]
steps = {simulation_seconds}
seed = {seed}
expected_traffic_lights = 2

[teacher]
tls_ids = ["A0", "B0"]
observation_shape = [5, 12, 7]
''')
        manifest = {
            "generator": GENERATOR, "seed": seed, "vehicle_count": vehicles,
            "departure_period_seconds": period, "demand_end_seconds": vehicles * period,
            "sumo_version": subprocess.check_output([netgenerate, "--version"], text=True).splitlines()[0],
            "network_arguments": network_args, "tls_ids": tls_ids,
            "movement_ids": {tls: sorted(movements[tls]) for tls in tls_ids},
            "detector_count": len(detectors), "max_detector_length_m": detector_length,
            "routes_crossing_both_intersections": both,
            "demand_policy": "Balanced boundary origins; random distinct exit boundary; no U-turns",
            "demand_profile": profile,
        }
        if profile == "tidal_peak":
            manifest["demand_policy"] = "Time-varying axis dominance; 80% probability of straight-through trips; 30s-on/30s-off final-quarter platoons"
            manifest["simulation_seconds"] = simulation_seconds
            manifest["drain_seconds_after_demand_horizon"] = 120
            manifest["demand_phases"] = [
                {"start": horizon * i / 4, "end": horizon * (i + 1) / 4, "pattern": pattern,
                 "ew_origin_probability": share}
                for i, (pattern, share) in enumerate(zip(
                    ("balanced", "east_west_peak", "north_south_peak", "east_west_platoons"), (1 / 3, 0.9, 0.1, 0.9)))
            ]
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        output.mkdir(parents=True, exist_ok=True)
        for file in staging.iterdir():
            shutil.copy2(file, output / file.name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--profile", choices=("balanced", "tidal_peak"), default="balanced")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vehicles", type=int, default=1800)
    parser.add_argument("--period", type=float, default=2.0)
    parser.add_argument("--detector-length", type=float, default=200.0)
    args = parser.parse_args()
    output = args.output_dir or (DEFAULT_OUTPUT if args.profile == "balanced" else REPOSITORY_ROOT / "experiments/two_intersections_tidal")
    if args.vehicles <= 0 or args.period <= 0 or args.detector_length <= 0:
        parser.error("Vehicle count, departure period, and detector length must be positive")
    try:
        manifest = generate_scenario(output, args.seed, args.vehicles, args.period, args.detector_length, profile=args.profile)
    except subprocess.CalledProcessError as error:
        parser.error(error.stderr or str(error))
    except ValueError as error:
        parser.error(str(error))
    print("Prepared:", output.resolve())
    print(f"Vehicles: {manifest['vehicle_count']}; cross both lights: {manifest['routes_crossing_both_intersections']}")
    print(f"Movements per light: 12; E2 detectors: {manifest['detector_count']}")
