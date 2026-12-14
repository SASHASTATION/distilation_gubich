"""Прогон SUMO со штатной программой светофоров, без GUI."""

import argparse
from pathlib import Path
import shutil
from tempfile import mkdtemp
import xml.etree.ElementTree as ET

import sumolib
import traci

from traffic_distillation.config import DEFAULT_EXPERIMENT, load_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    args = parser.parse_args()
    config = load_experiment(args.experiment)
    simulation = config["simulation"]
    runs = config["results"] / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="run-", dir=runs))
    shutil.copy2(args.experiment, output / "experiment.toml")
    additional_files = []
    for path in config["additional"]:
        tree = ET.parse(path)
        # Детекторы читаются из копии и записывают результаты в каталог прогона.
        for detector in tree.getroot().findall("laneAreaDetector"):
            detector.set("file", str(output / Path(detector.attrib["file"]).name))
        destination = output / path.name
        tree.write(destination, encoding="utf-8", xml_declaration=True)
        additional_files.append(str(destination))
    additional_args = ["-a", ",".join(additional_files)] if additional_files else []
    traci.start([
        sumolib.checkBinary("sumo"),
        "-n", str(config["network"]),
        "-r", str(config["routes"]),
        *additional_args,
        "--seed", str(simulation["seed"]),
        "--end", str(simulation["steps"]),
        "--summary-output", str(output / "summary.xml"),
        "--tripinfo-output", str(output / "tripinfo.xml"),
        "--fcd-output", str(output / "trajectories.xml"),
    ])
    try:
        tls_ids = traci.trafficlight.getIDList()
        print("Светофоры:", tls_ids)
        expected = simulation["expected_traffic_lights"]
        if len(tls_ids) != expected:
            raise RuntimeError(f"Ожидалось {expected} светофоров, получено {len(tls_ids)}")
        for _ in range(simulation["steps"]):
            traci.simulationStep()
        print(f"Выполнено шагов: {simulation['steps']}")
    finally:
        traci.close()
    print("Результаты:", output)
