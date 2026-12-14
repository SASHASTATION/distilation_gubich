"""Один прогон готового UniTSA на сценарии авторов без GUI."""

import _bootstrap  # noqa: F401
from traffic_distillation.teacher.rollout import main

if __name__ == "__main__":
    main()
