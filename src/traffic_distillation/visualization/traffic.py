"""График числа машин по сохранённому summary.xml."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
import matplotlib.pyplot as plt

from traffic_distillation.config import DEFAULT_EXPERIMENT, load_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--input-dir", type=Path, help="Папка прогона; по умолчанию reference")
    parser.add_argument("--show", action="store_true", help="Открыть окно графика")
    args = parser.parse_args()
    config = load_experiment(args.experiment)
    source = (args.input_dir or config["reference"]).resolve()
    root = ET.parse(source / "summary.xml").getroot()
    data = pd.DataFrame([step.attrib for step in root.findall("step")]).astype(float)
    ax = data.plot(x="time", y=["running", "halting"], figsize=(12, 5), title="Traffic dynamics")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Number of vehicles")
    ax.grid(True)
    # Свой каталог для графиков каждого прогона, чтобы не смешивать результаты.
    output = config["results"] / "figures" / source.name / "traffic.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(output, dpi=200)
    print(output)
    if args.show:
        plt.show()
    plt.close(ax.figure)
