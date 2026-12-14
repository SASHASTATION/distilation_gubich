"""Export best.pt to the ESP32 Arduino sketch's float32 header."""

import _bootstrap  # noqa: F401
from traffic_distillation.deployment.export_cpp import main

if __name__ == '__main__':
    main()
