"""Two independent policy processes, local histories, and one shared SUMO clock."""

import argparse
from collections import Counter, deque
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp
import traceback
import xml.etree.ElementTree as ET

from traffic_distillation.config import REPOSITORY_ROOT, load_experiment
from traffic_distillation.teacher.observations import encode_local_frame
from traffic_distillation.teacher.checkpoints import resolve_checkpoint


DEFAULT_EXPERIMENT = REPOSITORY_ROOT / "experiments/two_intersections_unitsa/experiment.toml"
ACTION_NAMES = {0: "switch", 1: "keep"}
CONTROLLERS = {"unitsa": "two_independent_unitsa_processes", "always_switch": "always_switch",
               "fixed_time": "native_fixed_time"}


def policy_worker(tls_id, upstream, connection, checkpoint=None):
    """Own one private model copy; receive observations of one intersection only."""
    try:
        import numpy as np
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)
        sys.path.insert(0, str(upstream))
        model = PPO.load(
            checkpoint or Path(upstream) / "save_models/last_rl_model.zip", device="cpu",
            custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0},
        )
        connection.send({"tls_id": tls_id, "pid": os.getpid(),
                         "parameter_count": sum(p.numel() for p in model.policy.parameters())})
        while True:
            observation = connection.recv()
            if observation is None:
                break
            if not model.observation_space.contains(observation):
                raise ValueError(f"Invalid local observation for {tls_id}")
            action, _ = model.predict(observation, deterministic=True)
            action = int(np.asarray(action).item())
            if action not in ACTION_NAMES:
                raise ValueError(f"Unexpected action: {action}")
            connection.send({"tls_id": tls_id, "pid": os.getpid(), "action": action})
    except Exception:
        connection.send({"error": traceback.format_exc(), "tls_id": tls_id})
    finally:
        connection.close()


def receive(connection, worker, timeout=60):
    if not connection.poll(timeout):
        raise RuntimeError(f"UniTSA worker {worker.name} timed out (exit={worker.exitcode})")
    message = connection.recv()
    if "error" in message:
        raise RuntimeError(message["error"])
    return message


def run_experiment(experiment=DEFAULT_EXPERIMENT, seconds=None, controller="unitsa", runs_dir=None,
                   checkpoint=None, feature_version="auto"):
    import sumo  # noqa: F401 — initializes SUMO_HOME before importing tshub
    import numpy as np
    from loguru import logger

    upstream = REPOSITORY_ROOT / "third_party/Universal-Light"
    sys.path.insert(0, str(upstream))
    from sumo_env.tsc_env import TSCEnvironment

    config = load_experiment(experiment)
    if controller not in CONTROLLERS:
        raise ValueError(f"Unknown controller: {controller}")
    tls_ids = config["teacher"]["tls_ids"]
    if len(tls_ids) != 2 or len(set(tls_ids)) != 2:
        raise ValueError("This experiment requires two distinct traffic-light IDs")
    seconds = config["simulation"]["steps"] if seconds is None else seconds
    if seconds <= 0:
        raise ValueError("Duration must be positive")
    seed = config["simulation"]["seed"]
    np.random.seed(seed)
    logger.remove()
    runs = Path(runs_dir) if runs_dir is not None else config["results"] / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="teacher-" if controller == "unitsa" else controller + "-", dir=runs))
    scenario = output / "scenario"
    shutil.copytree(Path(experiment).resolve().parent, scenario,
                    ignore=shutil.ignore_patterns("*.output.xml", "__pycache__"))
    # Record actual signal states for each junction, in separate XML files.
    signals = ET.Element("additional")
    for tls in tls_ids:
        ET.SubElement(signals, "timedEvent", type="SaveTLSStates", source=tls,
                      dest=str(output / f"tls_states_{tls}.xml"))
    ET.ElementTree(signals).write(scenario / "tls_recording.add.xml", encoding="utf-8", xml_declaration=True)
    sumocfg = scenario / config["sumocfg"].name
    tree = ET.parse(sumocfg)
    additional = tree.getroot().find("input/additional-files")
    additional.set("value", additional.get("value") + ",tls_recording.add.xml")
    tree.write(sumocfg, encoding="utf-8", xml_declaration=True)
    checkpoint, feature_version = resolve_checkpoint(checkpoint, feature_version)
    metadata = {"name": config["name"], "controller": CONTROLLERS[controller],
                "tls_ids": tls_ids, "seed": seed, "seconds": seconds,
                "network": config["network"].name, "route": config["routes"].name,
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    metadata.update(checkpoint_path=str(checkpoint), observation_features=feature_version)
    metadata["input_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [config["network"], config["routes"], *config["additional"]]
    }
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")

    context = mp.get_context("spawn")
    workers, connections, owners = {}, {}, {}
    environment = None
    counts = {tls: Counter() for tls in tls_ids}
    histories = {tls: deque(maxlen=5) for tls in tls_ids}
    actions = {tls: 1 for tls in tls_ids}
    try:
        for tls in tls_ids if controller == "unitsa" else []:
            parent, child = context.Pipe()
            worker = context.Process(target=policy_worker, args=(tls, upstream, child, checkpoint), name=f"UniTSA-{tls}")
            worker.start()
            child.close()
            workers[tls], connections[tls] = worker, parent
        for tls in tls_ids if controller == "unitsa" else []:
            owners[tls] = receive(connections[tls], workers[tls])
            if owners[tls]["tls_id"] != tls:
                raise RuntimeError("Wrong model-to-intersection assignment")
            print(f"Model {tls}: PID {owners[tls]['pid']}, {owners[tls]['parameter_count']} private parameters", flush=True)
        if controller == "unitsa" and len({owner["pid"] for owner in owners.values()} | {os.getpid()}) != 3:
            raise RuntimeError("Expected two separate policy processes and one coordinator")
        environment = TSCEnvironment(str(sumocfg), seconds, tls_ids, "next_or_not", use_gui=False)
        simulation = environment.tsc_env
        # Native baseline keeps the SUMO network's original signal program.
        # The two other policies share tshub's exact next_or_not controller.
        simulation.is_traffic_light_builder_initialized = controller != "fixed_time"
        simulation._net = str(scenario / config["network"].name)
        simulation._route = str(scenario / config["routes"].name)
        simulation.sumo_seed = seed
        simulation.tripinfo_output_unfinished = False  # Required for --seed in pinned tshub.
        simulation.summary = str(output / "summary.xml")
        simulation.trip_info = str(output / "tripinfo.xml")
        simulation.fcd_output = str(output / "trajectories.xml")
        state = environment.reset()
        if controller != "fixed_time" and set(state["tls"]) != set(tls_ids):
            raise RuntimeError("The scenario did not return both controlled intersections")
        metadata["traffic_settings"] = {
            "seed": simulation.sumo_seed, "time_to_teleport": simulation.time_to_teleport,
            "max_depart_delay": simulation.max_depart_delay,
            "tripinfo_output_unfinished": simulation.tripinfo_output_unfinished,
            "sumo_version": list(simulation.sumo.getVersion()),
        }
        (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for tls in tls_ids if controller == "unitsa" else []:
            histories[tls].extend([encode_local_frame(simulation, tls, state["tls"][tls], feature_version)] * 5)
        print(f"Shared simulation: {seconds} seconds, seed {seed}; controller={controller}", flush=True)
        with (output / "decisions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["tls_id", "worker_pid", "decision", "time_before_s",
                                    "time_after_s", "scheduled_next_decision_s", "action", "meaning"])
            writer.writeheader()
            while simulation.sim_step < seconds:
                timestamp = float(simulation.sim_step)
                ready = [] if controller == "fixed_time" else [
                    tls for tls in tls_ids if state["tls"][tls]["can_perform_action"]]
                # Send first, then receive: the two independent models may infer concurrently.
                for tls in ready if controller == "unitsa" else []:
                    connections[tls].send(np.stack(histories[tls]))
                for tls in ready:
                    if controller == "always_switch":
                        actions[tls] = 0
                    else:
                        reply = receive(connections[tls], workers[tls])
                        if reply["tls_id"] != tls or reply["pid"] != owners[tls]["pid"]:
                            raise RuntimeError("A prediction came from the wrong worker")
                        actions[tls] = reply["action"]
                # A single shared step applies actions to both lights and advances SUMO once.
                state, _, _, _, _ = environment.step({} if controller == "fixed_time" else actions)
                for tls in ready:
                    counts[tls][ACTION_NAMES[actions[tls]]] += 1
                    tls_controller = simulation.scene_objects["tls"].traffic_lights[tls].tls_action
                    next_decision = float(tls_controller.next_action_time)
                    writer.writerow({"tls_id": tls, "worker_pid": owners.get(tls, {}).get("pid", ""),
                                     "decision": sum(counts[tls].values()), "time_before_s": timestamp,
                                     "time_after_s": min(next_decision, seconds),
                                     "scheduled_next_decision_s": next_decision,
                                     "action": actions[tls], "meaning": ACTION_NAMES[actions[tls]]})
                for tls in tls_ids if controller == "unitsa" else []:
                    histories[tls].append(encode_local_frame(simulation, tls, state["tls"][tls], feature_version))
                if int(simulation.sim_step) % 100 == 0:
                    print(f"t={simulation.sim_step:.0f}s  " + "  ".join(f"{tls}: {dict(counts[tls])}" for tls in tls_ids), flush=True)
            actual_seconds = float(simulation.sim_step)
    finally:
        if environment is not None:
            environment.close()
        for tls, connection in connections.items():
            try:
                if workers[tls].is_alive():
                    connection.send(None)
            except (BrokenPipeError, OSError):
                pass
            connection.close()
        for worker in workers.values():
            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)

    trips = ET.parse(output / "tripinfo.xml").getroot().findall("tripinfo")
    summary = {"controller": metadata["controller"], "coordinator_pid": os.getpid(), "seed": seed,
               "simulated_seconds": actual_seconds, "models": owners,
               "decisions": {tls: sum(counts[tls].values()) for tls in tls_ids},
               "actions": {tls: dict(counts[tls]) for tls in tls_ids},
               "completed_trips": len(trips), "metrics_population": "completed_trips_only",
               "mean_trip_duration_s": float(np.mean([float(t.get("duration")) for t in trips])) if trips else None,
               "mean_waiting_time_s": float(np.mean([float(t.get("waitingTime")) for t in trips])) if trips else None}
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Finished. Decisions:", summary["decisions"], flush=True)
    print("Results:", output, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--seconds", type=int, help="Override experiment duration")
    parser.add_argument("--checkpoint", type=Path, help="Custom original or fine-tuned PPO checkpoint")
    parser.add_argument("--features", choices=("auto", "legacy", "next_phase_v2"), default="auto")
    parser.add_argument("--visualize", action="store_true", help="Render a video and local HTML player after the run")
    parser.add_argument("--open", action="store_true", help="Render the replay and open it in your browser")
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")
    source = run_experiment(args.experiment, args.seconds, checkpoint=args.checkpoint, feature_version=args.features)
    if args.visualize or args.open:
        from traffic_distillation.visualization.two_teachers import render_run
        player = render_run(source)
        if args.open:
            import webbrowser
            webbrowser.open(player.as_uri())
