"""Compare exported C++ inference with PyTorch on synthetic and saved test states."""

import _bootstrap  # noqa: F401
from traffic_distillation.deployment.verify_cpp import main

if __name__ == '__main__':
    main()
