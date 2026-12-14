"""Resume missing held-out comparisons without retraining or selecting a checkpoint."""

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from traffic_distillation.teacher.finetune import final_evaluation, write_final_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.run_dir.resolve()
    selection = json.loads((output / "best_selection.json").read_text())
    best = Path(selection["best_checkpoint"])
    stats = final_evaluation(output, json.loads((output / "splits.json").read_text()), best)
    write_final_report(output, json.loads((output / "config.json").read_text()), best.parent,
                       json.loads((output / "reference.json").read_text()),
                       json.loads((output / "feature_audit.json").read_text()),
                       json.loads((output / "training_history.json").read_text()), stats)
    print(output / "report.md")


if __name__ == "__main__":
    main()
