"""Local parameter-shared agents, fixed decision intervals, and direct libsumo control.

No UniTSA/TransSimHub imports or checkpoint conventions are used here.
"""

from bisect import bisect_left
from collections import Counter
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from traffic_distillation.config import load_experiment


class ScratchWorld:
    render_mode = None
    interval = 5
    min_green = 10
    max_green = 50
    yellow = 3
    reward_scale = 20.0

    def __init__(self, cases, workspace):
        import sumo  # noqa: F401
        import libsumo
        self.sumo = libsumo
        self.cases = [Path(case).resolve() for case in cases]
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.episode = 0
        self.started = False
        self.completed = []
        self.observation_space = gym.spaces.Box(0, 1, shape=(29,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)

    def reset(self):
        self.close()
        case = self.cases[self.episode % len(self.cases)]
        self.episode += 1
        config = load_experiment(case)
        self.case = str(case)
        self.seed = config['simulation']['seed']
        self.seconds = config['simulation']['steps']
        if self.seconds % self.interval:
            raise ValueError('Episode duration must be a multiple of the decision interval')
        self.tls_ids = config['teacher']['tls_ids']
        if len(self.tls_ids) != 2:
            raise ValueError('The pilot uses exactly two intersections')
        scenario = self.workspace / f'case-{(self.episode - 1) % len(self.cases)}'
        if not scenario.exists():
            shutil.copytree(case.parent, scenario)
            for path in config['additional']:
                tree = ET.parse(scenario / path.name)
                for detector in tree.getroot().findall('laneAreaDetector'):
                    detector.set('file', os.devnull)
                tree.write(scenario / path.name, encoding='utf-8', xml_declaration=True)
        self.sumo.start(['sumo', '-c', str(scenario / config['sumocfg'].name),
                         '--seed', str(self.seed), '--time-to-teleport', '-1',
                         '--max-depart-delay', '100000', '--no-step-log', 'true',
                         '--no-warnings', 'true'])
        self.started = True
        self.time = 0
        self.lights, self.edge_owner = {}, {}
        for tls in self.tls_ids:
            links = self.sumo.trafficlight.getControlledLinks(tls)
            incoming = sorted({link[0] for group in links for link in group})
            outgoing = sorted({link[1] for group in links for link in group})
            if len(incoming) != 8 or len(outgoing) != 8:
                raise ValueError('Pilot observation requires eight incoming and eight outgoing lanes')
            phases = self.sumo.trafficlight.getAllProgramLogics(tls)[0].phases
            indices = [i for i, phase in enumerate(phases) if 'G' in phase.state]
            if len(indices) != 2:
                raise ValueError('Pilot requires two green phases')
            greens = [phases[i].state for i in indices]
            yellows = [phases[(i + 1) % len(phases)].state for i in indices]
            if any('y' not in state for state in yellows):
                raise ValueError('Each green must be followed by its yellow transition')
            light = dict(incoming=incoming, outgoing=outgoing, greens=greens, yellows=yellows,
                         phase_lanes=[sorted({link[0] for color, group in zip(state, links) if color == 'G' for link in group}) for state in greens],
                         phase=0, green_start=0, target=None, yellow_end=None,
                         switches=0, forced=0, rejected=0, requests=Counter(),
                         green_seconds=[0, 0], crossings=Counter(), green_durations=[],
                         cost=0.0, queue_area=0.0, pending_area=0.0)
            self.lights[tls] = light
            self.sumo.trafficlight.setRedYellowGreenState(tls, greens[0])
            for lane in incoming:
                edge = self.sumo.lane.getEdgeID(lane)
                shape = self.sumo.lane.getShape(lane)
                dx, dy = shape[-1][0] - shape[-2][0], shape[-1][1] - shape[-2][1]
                self.edge_owner[edge] = (tls, 'EW' if abs(dx) > abs(dy) else 'NS')
        all_lanes = {lane for light in self.lights.values() for lane in light['incoming'] + light['outgoing']}
        self.capacities = {lane: max(self.sumo.lane.getLength(lane) / 7.5, 1) for lane in all_lanes}
        vehicles = ET.parse(config['routes']).getroot().findall('vehicle')
        self.origins = {v.get('id'): v.find('route').get('edges').split()[0] for v in vehicles}
        self.departures = sorted(float(v.get('depart')) for v in vehicles)
        self.previous_edges = {}
        self.arrived = self.collisions = self.teleports = 0
        self.returns = np.zeros(2)
        return self.observe()

    def pending(self):
        counts = Counter()
        for vehicle in self.sumo.simulation.getPendingVehicles():
            counts[self.edge_owner[self.origins[vehicle]][0]] += 1
        return counts

    def observe(self):
        pending = self.pending()
        observations = []
        for tls in self.tls_ids:
            light = self.lights[tls]
            values = []
            for lane in light['incoming']:
                values += [self.sumo.lane.getLastStepVehicleNumber(lane) / self.capacities[lane],
                           self.sumo.lane.getLastStepHaltingNumber(lane) / self.capacities[lane]]
            values += [self.sumo.lane.getLastStepVehicleNumber(lane) / self.capacities[lane] for lane in light['outgoing']]
            values += [float(light['phase'] == i) for i in range(2)]
            values += [float(light['target'] is not None),
                       min((self.time - light['green_start']) / self.max_green, 1), pending[tls] / 100]
            observations.append(np.clip(values, 0, 1))
        return np.asarray(observations, dtype=np.float32)

    def start_switch(self, light, target, forced=False):
        age = self.time - light['green_start']
        if age < self.min_green:
            raise RuntimeError('Green shorter than minimum')
        tls = next(tls for tls, value in self.lights.items() if value is light)
        self.sumo.trafficlight.setRedYellowGreenState(tls, light['yellows'][light['phase']])
        light['green_durations'].append(age)
        light['target'], light['yellow_end'] = target, self.time + self.yellow
        light['switches'] += 1
        light['forced'] += int(forced)

    def update_lights(self):
        for tls, light in self.lights.items():
            if light['target'] is not None:
                if self.time >= light['yellow_end']:
                    light['phase'] = light['target']
                    light['target'] = light['yellow_end'] = None
                    light['green_start'] = self.time
                    self.sumo.trafficlight.setRedYellowGreenState(tls, light['greens'][light['phase']])
            elif self.time - light['green_start'] >= self.max_green:
                self.start_switch(light, 1 - light['phase'], forced=True)

    def advance(self, actions):
        if self.time >= self.seconds:
            raise RuntimeError('Reset the finished world before stepping')
        if len(actions) != 2 or any(int(a) not in (0, 1) for a in actions):
            raise ValueError('Expected one requested phase per intersection')
        for tls, action in zip(self.tls_ids, actions):
            light = self.lights[tls]
            action = int(action)
            light['requests'][action] += 1
            if light['target'] is None and action != light['phase']:
                if self.time - light['green_start'] >= self.min_green:
                    self.start_switch(light, action)
                else:
                    light['rejected'] += 1
        costs = np.zeros(2)
        for _ in range(self.interval):
            self.update_lights()
            for light in self.lights.values():
                if light['target'] is None:
                    light['green_seconds'][light['phase']] += 1
            self.sumo.simulationStep()
            self.time += 1
            self.arrived += self.sumo.simulation.getArrivedNumber()
            self.collisions += self.sumo.simulation.getCollidingVehiclesNumber()
            self.teleports += self.sumo.simulation.getStartingTeleportNumber()
            current = {v: self.sumo.vehicle.getRoadID(v) for v in self.sumo.vehicle.getIDList()}
            for vehicle, previous in self.previous_edges.items():
                if previous in self.edge_owner and vehicle in current and current[vehicle] != previous:
                    tls, axis = self.edge_owner[previous]
                    self.lights[tls]['crossings'][axis] += 1
            self.previous_edges = current
            pending = self.pending()
            for i, tls in enumerate(self.tls_ids):
                light = self.lights[tls]
                queue = sum(self.sumo.lane.getLastStepHaltingNumber(lane) for lane in light['incoming'])
                running = sum(self.sumo.lane.getLastStepVehicleNumber(lane) for lane in light['incoming'])
                cost = queue + pending[tls] + 0.1 * running
                costs[i] += cost
                light['cost'] += cost
                light['queue_area'] += queue
                light['pending_area'] += pending[tls]
        self.update_lights()
        rewards = -costs / (self.interval * self.reward_scale)
        self.returns += rewards
        done = self.time >= self.seconds
        info = [{} for _ in self.tls_ids]
        if done:
            summary = self.summary()
            if summary['unaccounted_vehicles']:
                raise RuntimeError(f'Demand accounting mismatch: {summary}')
            self.completed.append(summary)
            info = [dict(episode=dict(r=float(self.returns[i]), l=self.seconds // self.interval), traffic=summary)
                    for i in range(2)]
        return self.observe(), rewards.astype(np.float32), done, info

    def summary(self):
        pending = sum(self.pending().values())
        running = self.sumo.vehicle.getIDCount()
        due = bisect_left(self.departures, self.time)
        lights = {}
        for tls, light in self.lights.items():
            durations = light['green_durations']
            lights[tls] = dict(crossings=dict(light['crossings']), green_seconds=light['green_seconds'],
                               switches=light['switches'], forced_switches=light['forced'],
                               voluntary_switches=light['switches'] - light['forced'],
                               requests=dict(light['requests']), min_green_rejections=light['rejected'],
                               min_completed_green=min(durations) if durations else None,
                               max_completed_green=max(durations) if durations else None,
                               mean_queue=light['queue_area'] / max(self.time, 1),
                               mean_pending=light['pending_area'] / max(self.time, 1))
        return dict(case=self.case, seed=self.seed, seconds=self.time, scheduled_due=due,
                    episode_returns={tls: float(self.returns[i]) for i, tls in enumerate(self.tls_ids)},
                    arrived=self.arrived, remaining=running, waiting_for_insertion=pending,
                    unaccounted_vehicles=due - self.arrived - running - pending,
                    collisions=self.collisions, teleports=self.teleports, lights=lights,
                    cost_per_second=sum(l['cost'] for l in self.lights.values()) / max(self.time, 1),
                    all_axes_served=all(l['crossings']['EW'] > 0 and l['crossings']['NS'] > 0 for l in self.lights.values()))

    def close(self):
        if self.started:
            self.sumo.close()
            self.started = False


class SharedWorldVecEnv(VecEnv):
    """Two correlated agent trajectories from one world, with shared policy weights.

    Each rollout column belongs to one junction. SUMO advances once per joint
    action. Both columns reset together; these are not independent simulations.
    """

    def __init__(self, world):
        self.world = world
        self.actions = None
        super().__init__(2, world.observation_space, world.action_space)

    def reset(self):
        return self.world.reset()

    def step_async(self, actions):
        self.actions = np.asarray(actions).copy()

    def step_wait(self):
        observations, rewards, done, infos = self.world.advance(self.actions)
        if done:
            for i, info in enumerate(infos):
                info.update(terminal_observation=observations[i].copy(), **{'TimeLimit.truncated': True})
            observations = self.reset()
        return observations, rewards, np.array([done, done]), infos

    def close(self):
        self.world.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.world, attr_name) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self.world, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError('Use the explicit shared world interface')

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]
