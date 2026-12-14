"""Validate scenario inputs without implementing the two-light teacher rollout."""

import argparse
from collections import deque
import json
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp

from traffic_distillation.config import REPOSITORY_ROOT, load_experiment
from traffic_distillation.teacher.observations import FEATURE_NAMES, encode_frame


DEFAULT_CONFIG = REPOSITORY_ROOT / "experiments/two_intersections_unitsa/experiment.toml"


def validate_scenario(experiment=DEFAULT_CONFIG, seconds=60):
    import sumo  # noqa: F401 — sets SUMO_HOME before importing tshub
    import numpy as np
    from loguru import logger
    from stable_baselines3 import PPO

    upstream = REPOSITORY_ROOT / "third_party/Universal-Light"
    sys.path.insert(0, str(upstream))
    from sumo_env.tsc_env import TSCEnvironment
    from sumo_env.base_wrapper import base_wrapper

    config = load_experiment(experiment)
    tls_ids = config["teacher"]["tls_ids"]
    np.random.seed(config["simulation"]["seed"])
    logger.remove()
    model = PPO.load(upstream / "save_models/last_rl_model.zip", device="cpu",
                     custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    runs = config["results"] / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="validation-", dir=runs))
    scenario = output / "scenario"
    shutil.copytree(Path(experiment).resolve().parent, scenario,
                    ignore=shutil.ignore_patterns("*.output.xml", "__pycache__"))
    environment = TSCEnvironment(
        sumo_cfg=str(scenario / config["sumocfg"].name),
        num_seconds=seconds, tls_ids=tls_ids, tls_action_type="next_or_not", use_gui=False,
    )
    simulation = environment.tsc_env
    simulation._net = str(scenario / config["network"].name)
    simulation._route = str(scenario / config["routes"].name)
    simulation.sumo_seed = config["simulation"]["seed"]
    simulation.tripinfo_output_unfinished = False  # Enables --seed in the pinned tshub version.
    simulation.summary = str(output / "summary.xml")
    simulation.fcd_output = str(output / "trajectories.xml")
    # Use the original encoder as a reference without its single-junction reset/step.
    reference = base_wrapper(environment, root_folder=str(scenario), env_dict={})
    histories = {tls: deque(maxlen=5) for tls in tls_ids}
    observations = {tls: [] for tls in tls_ids}
    maximum_occupancy = {tls: 0.0 for tls in tls_ids}
    try:
        state = environment.reset()
        if sorted(state["tls"]) != sorted(tls_ids):
            raise ValueError("Simulation did not return both traffic lights")
        for index in range(seconds + 1):
            for tls in tls_ids:
                local = state["tls"][tls]
                frame = encode_frame(local)
                reference.movement_ids = local["movement_ids"]
                expected = np.asarray(reference._process_obs(local), dtype=np.float32)
                np.testing.assert_array_equal(frame, expected)
                if not histories[tls]:
                    histories[tls].extend([frame] * 5)
                else:
                    histories[tls].append(frame)
                observation = np.stack(histories[tls])
                if not model.observation_space.contains(observation):
                    raise ValueError(f"Invalid observation for {tls}: {observation.shape}")
                observations[tls].append(observation)
                maximum_occupancy[tls] = max(maximum_occupancy[tls], float(frame[:, 0].max()))
            if index < seconds:
                # Input validation only: keep both phases, do not apply teacher predictions.
                state, _, _, _, _ = environment.step({tls: 1 for tls in tls_ids})
        batch = np.stack([observations[tls][-1] for tls in tls_ids])
        predicted, _ = model.predict(batch, deterministic=True)
        individual = [int(model.predict(observations[tls][-1], deterministic=True)[0].item()) for tls in tls_ids]
        np.testing.assert_array_equal(predicted, individual)
        if seconds >= 60 and any(value <= 0 for value in maximum_occupancy.values()):
            raise ValueError("A traffic light received no nonzero occupancy readings")
        report = {
            "validation_seconds": seconds, "seed": config["simulation"]["seed"],
            "controller": "scripted_keep_for_input_validation", "tls_ids": tls_ids,
            "feature_names": FEATURE_NAMES, "upstream_encoder_parity": True,
            "observation_shapes": {tls: list(observations[tls][-1].shape) for tls in tls_ids},
            "movement_ids": {tls: state["tls"][tls]["movement_ids"] for tls in tls_ids},
            "maximum_normalized_occupancy": maximum_occupancy,
            "checkpoint_batch_shape": list(batch.shape), "checkpoint_test_actions_not_applied": individual,
            "samples_per_intersection": seconds + 1,
        }
    finally:
        environment.close()
    np.savez_compressed(output / "sample_observations.npz", time_seconds=np.arange(seconds + 1),
                        **{tls: np.stack(observations[tls]) for tls in tls_ids})
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Validated observations:", report["observation_shapes"])
    print("Maximum occupancy:", maximum_occupancy)
    print("Checkpoint accepts both inputs; encoding matches original UniTSA exactly.")
    print("Validation results:", output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seconds", type=int, default=60)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    validate_scenario(args.experiment, args.seconds)
