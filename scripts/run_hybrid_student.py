"""Compare local students with ESP(A0) plus Mac(B0) in one shared SUMO simulation."""

import _bootstrap  # noqa: F401
from traffic_distillation.deployment.hybrid import main
from traffic_distillation.deployment.serial_cli import run_serial_cli

if __name__ == '__main__':
    run_serial_cli(main)
