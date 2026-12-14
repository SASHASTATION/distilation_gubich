"""Запустить SUMO без GUI и записать результаты."""

import _bootstrap  # noqa: F401
from traffic_distillation.simulation.run import main

if __name__ == "__main__":
    main()
