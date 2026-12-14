"""Изображение дорожной сети средствами Python."""

import argparse
import sumolib
import matplotlib.pyplot as plt

from traffic_distillation.config import DEFAULT_EXPERIMENT, load_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--show", action="store_true", help="Открыть окно графика")
    args = parser.parse_args()
    config = load_experiment(args.experiment)
    net = sumolib.net.readNet(str(config["network"]))
    fig, ax = plt.subplots(figsize=(12, 6))
    for edge in net.getEdges():
        for lane in edge.getLanes():
            x, y = zip(*lane.getShape())
            ax.plot(x, y, color="gray", linewidth=1)
    for node in net.getNodes():
        x, y = node.getCoord()
        is_tls = node.getType().startswith("traffic_light")
        ax.scatter(x, y, color="red" if is_tls else "black")
        ax.text(x + 5, y + 5, node.getID())
    ax.set_aspect("equal")
    ax.set_title("SUMO Road Network")
    ax.grid(True)
    output = config["results"] / "figures/network.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    print(output)
    if args.show:
        plt.show()
    plt.close(fig)
