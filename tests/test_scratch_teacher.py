"""Real SUMO checks for fixed-time steps, safety guards and trainable local PPO."""

from tempfile import TemporaryDirectory
import unittest

import numpy as np

from traffic_distillation.config import REPOSITORY_ROOT
from traffic_distillation.teacher.scratch_env import ScratchWorld, SharedWorldVecEnv


CASE = REPOSITORY_ROOT / 'experiments/two_intersections_unitsa/experiment.toml'


class ScratchTeacherTests(unittest.TestCase):
    def test_constant_request_has_bounded_green_and_serves_both_axes(self):
        with TemporaryDirectory() as folder:
            world = ScratchWorld([CASE], folder)
            try:
                obs = world.reset()
                self.assertEqual(obs.shape, (2, 29))
                self.assertTrue(all(world.observation_space.contains(row) for row in obs))
                _, rewards, done, _ = world.advance([0, 0])
                self.assertEqual(world.time, 5)
                self.assertFalse(done)
                cost = sum(light['cost'] for light in world.lights.values())
                self.assertAlmostEqual(float(rewards.sum()), -cost / 100, places=5)
                while world.time < world.seconds:
                    world.advance([0, 0])
                record = world.summary()
                self.assertEqual(record['unaccounted_vehicles'], 0)
                self.assertEqual(record['collisions'], 0)
                self.assertEqual(record['teleports'], 0)
                self.assertTrue(record['all_axes_served'])
                for light in record['lights'].values():
                    self.assertGreater(light['forced_switches'], 0)
                    self.assertGreaterEqual(light['min_completed_green'], 10)
                    self.assertLessEqual(light['max_completed_green'], 50)
            finally:
                world.close()

    def test_joint_step_and_terminal_observations(self):
        with TemporaryDirectory() as folder:
            env = SharedWorldVecEnv(ScratchWorld([CASE], folder))
            try:
                env.reset()
                env.world.seconds = 10
                _, _, done, _ = env.step(np.array([0, 1]))
                self.assertEqual(env.world.time, 5)  # Two agents, only one SUMO advance.
                self.assertFalse(done.any())
                obs, _, done, infos = env.step(np.array([0, 1]))
                self.assertTrue(done.all())
                self.assertEqual(env.world.time, 0)
                for info in infos:
                    self.assertTrue(info['TimeLimit.truncated'])
                    self.assertEqual(info['terminal_observation'].shape, (29,))
                self.assertEqual(obs.shape, (2, 29))
            finally:
                env.close()

    def test_ppo_updates_randomly_initialized_actor(self):
        import torch
        from stable_baselines3 import PPO
        from traffic_distillation.teacher.scratch import fingerprint
        torch.set_num_threads(1)
        with TemporaryDirectory() as folder:
            env = SharedWorldVecEnv(ScratchWorld([CASE], folder))
            try:
                model = PPO('MlpPolicy', env, seed=17, device='cpu', n_steps=8,
                            batch_size=8, n_epochs=1, policy_kwargs=dict(net_arch=[32, 32]))
                before = fingerprint(model, actor_only=True)
                model.learn(total_timesteps=32)
                self.assertEqual(model.num_timesteps, 32)
                self.assertNotEqual(fingerprint(model, actor_only=True), before)
            finally:
                env.close()


if __name__ == '__main__':
    unittest.main()
