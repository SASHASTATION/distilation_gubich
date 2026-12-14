"""Checkpoint identity, immutable reference copies, and feature contracts."""

import hashlib
import json
from pathlib import Path
import shutil

from traffic_distillation.config import REPOSITORY_ROOT


UPSTREAM = REPOSITORY_ROOT / "third_party/Universal-Light"
ORIGINAL = UPSTREAM / "save_models/last_rl_model.zip"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_checkpoint(checkpoint=None, feature_version="auto"):
    checkpoint = Path(checkpoint).resolve() if checkpoint else ORIGINAL
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if feature_version == "auto":
        sidecar = checkpoint.with_suffix(".json")
        feature_version = json.loads(sidecar.read_text()).get("feature_version", "legacy") if sidecar.exists() else "legacy"
    if feature_version not in {"legacy", "next_phase_v2"}:
        raise ValueError(f"Unknown feature version: {feature_version}")
    return checkpoint, feature_version


def freeze_original():
    digest = sha256(ORIGINAL)
    folder = REPOSITORY_ROOT / "checkpoints/teacher_reference"
    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / f"unitsa-{digest[:12]}.zip"
    if not copy.exists():
        shutil.copy2(ORIGINAL, copy)
        copy.chmod(0o444)
    if sha256(copy) != digest:
        raise ValueError("Reference checkpoint hash mismatch")
    manifest = {"source": str(ORIGINAL), "copy": str(copy), "sha256": digest,
                "feature_version": "legacy", "source_repository": "https://github.com/wmn7/Universal-Light"}
    (folder / "reference.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
