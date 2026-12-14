"""Soft targets, fixed teacher, DAgger, resume and real closed-loop SUMO evaluation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gymnasium as gym
import numpy as np
import torch

from traffic_distillation.student.model import StudentMLP, fingerprint, kd_loss
from traffic_distillation.distillation import train


class DummyEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 1, shape=(29,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        return np.zeros(29, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(29, dtype=np.float32), 0.0, False, False, {}


class DistillationTests(unittest.TestCase):
    def test_loss_respects_soft_probabilities_and_student_parameter_count(self):
        self.assertEqual(sum(p.numel() for p in StudentMLP().parameters()), 1522)
        teacher = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
        _, exact, _ = kd_loss(teacher, teacher)
        _, wrong, _ = kd_loss(-teacher, teacher)
        self.assertLess(abs(float(exact)), 1e-6)
        self.assertGreater(float(wrong), float(exact))
        # Both rows have the same argmax, but their soft targets carry different confidence.
        _, soft_a, _ = kd_loss(torch.tensor([[0.5, 0.0]]), torch.tensor([[1.0, 0.0]]))
        _, soft_b, _ = kd_loss(torch.tensor([[0.5, 0.0]]), torch.tensor([[5.0, 0.0]]))
        self.assertNotEqual(float(soft_a), float(soft_b))

    def test_prepare_pause_resume_dagger_exports_and_test_barrier(self):
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'teacher.zip'
            teacher = PPO('MlpPolicy', DummyEnv(), seed=17, n_steps=8, batch_size=8,
                          policy_kwargs=dict(net_arch=[32, 16]), device='cpu')
            teacher.save(checkpoint)
            train.atomic_json(checkpoint.with_suffix('.json'), dict(feature_version='scratch_lane_v1'))
            checksum = train.sha(checkpoint)
            config = root / 'config.toml'
            config.write_text(f'''teacher_checkpoint = "teacher.zip"
teacher_sha256 = "{checksum}"
training_seed = 2027
torch_threads = 1
train_seeds = [2001]
validation_seeds = [2101]
test_seeds = [2201]
hidden = [8, 4]
rounds = 2
epochs_per_round = 3
validation_interval = 1
min_epochs_per_round = 1
patience = 3
relative_min_delta = 0.002
batch_size = 128
learning_rate = 0.001
weight_decay = 0.00001
temperature = 2.0
soft_weight = 0.8
exploration_epsilon = 0.15
''')
            output, models = root / 'run', root / 'models'
            train.run(config, output, models, prepare_only=True)
            self.assertEqual(train.read(output / 'status.json')['phase'], 'prepared')
            self.assertEqual(torch.load(models / 'last.pt', weights_only=True)['epoch'], 0)
            adapter = train.Teacher(models / 'teacher_reference.zip')
            obs = np.full((2, 29), 0.2, dtype=np.float32)
            with torch.inference_mode():
                expected = teacher.policy.get_distribution(torch.from_numpy(obs)).distribution.probs.numpy()
            np.testing.assert_allclose(np.exp(adapter.logits(obs)), expected, rtol=1e-5)

            class PauseAfterFirstEpoch:
                @property
                def requested(self):
                    return torch.load(models / 'last.pt', weights_only=True)['epoch'] >= 1

            train.run(config, output, models, stop=PauseAfterFirstEpoch())
            self.assertEqual(train.read(output / 'status.json')['phase'], 'paused')
            self.assertFalse((output / 'selection_frozen.json').exists())
            self.assertFalse(list((output / 'samples').glob('test-*.npz')))
            train.run(config, output, models)
            self.assertEqual(train.read(output / 'status.json')['phase'], 'complete')
            state = torch.load(models / 'last.pt', weights_only=True)
            self.assertTrue(state['training_complete'])
            self.assertEqual(state['round'], 2)
            initial = train.load_student(models / 'initial.pt')
            self.assertNotEqual(fingerprint(initial), fingerprint(train.load_student(models / 'last.pt')))
            self.assertTrue(list((output / 'samples').glob('train-r1-student-*.npz')))
            self.assertEqual(len(train.read(output / 'test_results.json')), 16)
            self.assertFalse(train.read(output / 'selection_frozen.json')['test_used_for_selection'])
            self.assertTrue((models / 'exports/student.pt2').exists())
            self.assertTrue((models / 'exports/student_weights.npz').exists())
            self.assertEqual(train.sha(checkpoint), checksum)
            self.assertEqual(train.sha(models / 'teacher_reference.zip'), checksum)
            hashes = {path: train.sha(path) for path in models.glob('*.pt')}
            train.run(config, output, models)
            self.assertEqual(hashes, {path: train.sha(path) for path in models.glob('*.pt')})


if __name__ == '__main__':
    unittest.main()
