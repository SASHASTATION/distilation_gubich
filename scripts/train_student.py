"""Prepare, train or resume student distillation from the frozen scratch teacher."""

import _bootstrap  # noqa: F401
from traffic_distillation.distillation.train import main


if __name__ == '__main__':
    main()
