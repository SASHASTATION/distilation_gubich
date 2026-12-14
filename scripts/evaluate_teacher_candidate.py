"""Isolated validation process: no test seeds, no training updates."""

import _bootstrap  # noqa: F401
from traffic_distillation.teacher.finetune import candidate_main

if __name__ == "__main__":
    candidate_main()
