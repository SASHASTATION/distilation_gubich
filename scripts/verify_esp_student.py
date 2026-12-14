"""Send saved test observations to ESP32 and compare actual replies with best.pt."""

import _bootstrap  # noqa: F401
from traffic_distillation.deployment.verify_esp import main
from traffic_distillation.deployment.serial_cli import run_serial_cli

if __name__ == '__main__':
    run_serial_cli(main)
