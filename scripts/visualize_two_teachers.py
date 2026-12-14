"""Replay the latest completed two-model experiment without rerunning SUMO."""

import _bootstrap  # noqa: F401
from traffic_distillation.visualization.two_teachers import main

if __name__ == "__main__":
    main()
