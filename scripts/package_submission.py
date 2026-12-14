"""Package source, models and all saved results; exclude local environments/caches."""

import _bootstrap  # noqa: F401
from traffic_distillation.submission import main


if __name__ == '__main__':
    main()
