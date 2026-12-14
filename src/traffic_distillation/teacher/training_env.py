"""Parameter-shared PPO: alternate the learner junction; its peer uses the same policy."""

from collections import deque
from bisect import bisect_left
import os
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np

from traffic_distillation.config import load_experiment
from traffic_distillation.teacher.checkpoints import UPSTREAM
from traffic_distillation.teacher.observations import encode_local_frame


class TrafficSession:
    """One libsumo world. Call close before creating another in the same process."""

    def __init__(self, experiment, workspace, feature_version="next_phase_v2", reward=None, unfinished_penalty=60):
        import sumo  # noqa: F401
        from loguru import logger
        sys.path.insert(0, str(UPSTREAM))
        from sumo_env.tsc_env import TSCEnvironment

        logger.remove()
        self.config = load_experiment(experiment)
        self.tls_ids = self.config["teacher"]["tls_ids"]
        self.feature_version = feature_version
        self.reward_settings = {"stopped_weight": 1.0, "pending_insertion_weight": 1.0, "running_weight": 0.1,
                                "cost_scale": 50.0, "arrival_rate_bonus": 0.2, "terminal_backlog_scale": 50.0,
                                **(reward or {})}
        self.unfinished_penalty = unfinished_penalty
        self.seconds = self.config["simulation"]["steps"]
        workspace = Path(workspace)
        workspace.mkdir(parents=True, exist_ok=True)
        scenario = workspace / "scenario"
        if not scenario.exists():
            shutil.copytree(Path(experiment).resolve().parent, scenario,
                            ignore=shutil.ignore_patterns("*.output.xml", "__pycache__"))
        # Detectors are queried online; their disk output is not needed for training.
        for path in self.config["additional"]:
            destination = scenario / path.name
            tree = ET.parse(destination)
            for detector in tree.getroot().findall("laneAreaDetector"):
                detector.set("file", os.devnull)
            tree.write(destination, encoding="utf-8", xml_declaration=True)
        self.environment = TSCEnvironment(str(scenario / self.config["sumocfg"].name), self.seconds,
                                           self.tls_ids, "next_or_not", use_gui=False)
        self.simulation = self.environment.tsc_env
        self.simulation._net = str(scenario / self.config["network"].name)
        self.simulation._route = str(scenario / self.config["routes"].name)
        self.departures = sorted(float(v.get("depart")) for v in ET.parse(self.simulation._route).getroot().findall("vehicle"))
        self.simulation.sumo_seed = self.config["simulation"]["seed"]
        self.simulation.tripinfo_output_unfinished = False
        # Same SUMO output-device settings as evaluation, without large disk files.
        self.simulation.trip_info = self.simulation.summary = self.simulation.fcd_output = os.devnull
        self.histories = {tls: deque(maxlen=5) for tls in self.tls_ids}
        self.actions = {tls: 1 for tls in self.tls_ids}
        self.cost = self.halting_area = self.pending_area = 0.0
        self.arrived = 0
        try:
            self.state = self.environment.reset()
            for tls in self.tls_ids:
                self.histories[tls].extend([self.frame(tls)] * 5)
        except BaseException:
            self.close()
            raise

    @property
    def time(self):
        return float(self.simulation.sim_step)

    def frame(self, tls):
        return encode_local_frame(self.simulation, tls, self.state["tls"][tls], self.feature_version)

    def observation(self, tls):
        return np.stack(self.histories[tls])

    def ready(self):
        return [tls for tls in self.tls_ids if self.state["tls"][tls]["can_perform_action"]]

    def advance(self, choices):
        for tls, action in choices.items():
            if tls not in self.ready():
                raise RuntimeError(f"Ignored action would be invalid training data: {tls}")
            self.actions[tls] = int(action)
        self.state, _, _, _, _ = self.environment.step(self.actions)
        for tls in self.tls_ids:
            self.histories[tls].append(self.frame(tls))
        halting = sum((vehicle["speed"] if vehicle["speed"] is not None else self.simulation.sumo.vehicle.getSpeed(key)) < 0.1
                      for key, vehicle in self.state["vehicle"].items())
        pending = len(self.simulation.sumo.simulation.getPendingVehicles())
        running = len(self.state["vehicle"])
        arrivals = self.simulation.sumo.simulation.getArrivedNumber()
        weights = self.reward_settings
        step_cost = weights["stopped_weight"] * halting + weights["pending_insertion_weight"] * pending + weights["running_weight"] * running
        self.cost += step_cost
        self.halting_area += halting
        self.pending_area += pending
        self.arrived += arrivals
        return step_cost, arrivals

    def summary(self):
        pending = len(self.simulation.sumo.simulation.getPendingVehicles())
        running = len(self.state["vehicle"])
        due = bisect_left(self.departures, self.time)
        return {"seconds": self.time, "arrived": self.arrived, "remaining": running,
                "waiting_for_insertion": pending, "scheduled_due": due, "system_cost": self.cost,
                "unaccounted_vehicles": due - self.arrived - running - pending,
                "mean_halting": self.halting_area / self.time, "mean_pending": self.pending_area / self.time,
                "selection_score": self.cost / max(due, 1) + self.unfinished_penalty * (running + pending) / max(due, 1)}

    def close(self):
        self.environment.close()


class SharedPolicyEnv(gym.Env):
    """Only actions actually applied to the learner are stored in the PPO rollout."""

    metadata = {"render_modes": []}

    def __init__(self, cases, workspace, training_seed=7, reward=None):
        self.cases = list(cases)
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        np.random.default_rng(training_seed).shuffle(self.cases)
        self.observation_space = gym.spaces.Box(0, 3, shape=(5, 12, 7), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.policy = None
        self.session = None
        self.episode = 0
        self.completed_episodes = []
        self.reward_settings = reward

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        case = self.cases[(self.episode // 2) % len(self.cases)]
        self.session = TrafficSession(case, self.workspace / f"case-{(self.episode // 2) % len(self.cases)}", reward=self.reward_settings)
        self.focus = self.session.tls_ids[self.episode % 2]
        self.episode += 1
        self.episode_return = 0.0
        return self.session.observation(self.focus), {"learner_tls": self.focus, "case": str(case)}

    def step(self, action):
        if self.policy is None:
            raise RuntimeError("Attach the PPO peer policy before training")
        if self.focus not in self.session.ready():
            raise RuntimeError("Learner was asked to decide before its light was ready")
        before, total_cost, arrivals = self.session.time, 0.0, 0
        first = True
        while True:
            choices = {}
            for tls in self.session.ready():
                if tls == self.focus:
                    if not first:
                        raise RuntimeError("Learner decision interval advanced too far")
                    choices[tls] = int(action)
                else:
                    prediction, _ = self.policy.predict(self.session.observation(tls), deterministic=False)
                    choices[tls] = int(prediction.item())
            cost, entered = self.session.advance(choices)
            total_cost += cost
            arrivals += entered
            first = False
            done = self.session.time >= self.session.seconds
            if done or self.focus in self.session.ready():
                break
        elapsed = self.session.time - before
        weights = self.session.reward_settings
        reward = -total_cost / (weights["cost_scale"] * elapsed) + weights["arrival_rate_bonus"] * arrivals / elapsed
        info = {"learner_tls": self.focus, "elapsed_seconds": elapsed}
        if done:
            summary = self.session.summary()
            reward -= (summary["remaining"] + summary["waiting_for_insertion"]) / weights["terminal_backlog_scale"]
            info["traffic"] = summary
        self.episode_return += float(reward)
        if done:
            self.completed_episodes.append({"learner_tls": self.focus, "episode_return": self.episode_return, **summary})
        return self.session.observation(self.focus), float(reward), done, False, info

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None
