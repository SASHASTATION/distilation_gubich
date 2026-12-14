"""Чтение дорожной сети без запуска симулятора."""

import argparse
import sumolib

from traffic_distillation.config import DEFAULT_EXPERIMENT, load_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    config = load_experiment(parser.parse_args().experiment)
    net = sumolib.net.readNet(str(config["network"]))
    print("Узлов:", len(net.getNodes()))
    print("Дорог:", len(net.getEdges()))
    print("Светофоров:", len(net.getTrafficLights()))
    for light in net.getTrafficLights():
        print("Светофор:", light.getID())
