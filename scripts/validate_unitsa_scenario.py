"""Check both local observations against the original UniTSA encoder and checkpoint."""

import _bootstrap  # noqa: F401
from traffic_distillation.teacher.validate_scenario import main

if __name__ == "__main__":
    main()
