"""Пути в конфигурации эксперимента считаются относительно TOML-файла."""

from pathlib import Path
import tomllib


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENT = REPOSITORY_ROOT / "experiments/two_intersections/experiment.toml"


def resolve_saved_path(path):
    """Use this checkout's copy of an artifact referenced by an old absolute path.

    Historical reports remain unchanged. Only execution entry points remap paths.
    Existing files in the local archive take precedence over the author's checkout.
    """
    path = Path(path)
    if not path.is_absolute():
        return REPOSITORY_ROOT / path
    parts = path.parts
    for index in reversed(range(len(parts))):
        if parts[index] == 'traffic-distillation':
            candidate = REPOSITORY_ROOT.joinpath(*parts[index + 1:])
            if candidate.exists():
                return candidate
    return path


def load_experiment(path=DEFAULT_EXPERIMENT):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    for key in ("network", "routes", "trips", "reference", "results"):
        config[key] = (path.parent / config[key]).resolve()
    config["additional"] = [(path.parent / item).resolve() for item in config.get("additional", [])]
    if "sumocfg" in config:
        config["sumocfg"] = (path.parent / config["sumocfg"]).resolve()
    return config
