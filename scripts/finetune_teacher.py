"""Audit inputs, fine-tune PPO, select on validation, then run held-out comparisons."""

import _bootstrap  # noqa: F401
from traffic_distillation.teacher.finetune import main

if __name__ == "__main__":
    main()
