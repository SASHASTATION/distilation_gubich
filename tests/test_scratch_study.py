"""Exercise real prepare/pause/resume/report flow with a deliberately tiny budget."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from traffic_distillation.config import REPOSITORY_ROOT
from traffic_distillation.teacher.scratch_env import ScratchWorld, SharedWorldVecEnv
from traffic_distillation.teacher import study


SMOKE = '''training_seeds = [31, 47]
train_seeds = [801]
validation_seeds = [851]
test_seeds = [901]
total_timesteps = 512
checkpoint_interval = 256
save_interval = 128
torch_threads = 1
[ppo]
learning_rate = 0.0003
n_steps = 8
batch_size = 8
n_epochs = 1
gamma = 0.99
ent_coef = 0.02
[architecture]
actor = [16, 16]
critic = [16, 16]
'''


class ScratchStudyTests(unittest.TestCase):
    def test_prepare_pause_resume_and_completed_run_is_idempotent(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / 'smoke.toml'
            config.write_text(SMOKE)
            output, models = root / 'run', root / 'models'
            study.run(config, output, models, prepare_only=True)
            self.assertEqual(study.read(output / 'status.json')['phase'], 'prepared')
            for seed in (31, 47):
                self.assertEqual(study.read(models / f'seed-{seed}/resume.json')['steps'], 0)
                self.assertTrue((models / f'seed-{seed}/initial.zip').exists())
            self.assertFalse((output / 'selection_frozen.json').exists())

            class PauseAfterFirstSave:
                @property
                def requested(self):
                    return study.read(models / 'seed-31/resume.json')['steps'] >= 128

            study.run(config, output, models, stop=PauseAfterFirstSave())
            self.assertEqual(study.read(output / 'status.json')['phase'], 'paused')
            self.assertEqual(study.read(models / 'seed-31/resume.json')['steps'], 128)
            self.assertEqual(study.read(models / 'seed-47/resume.json')['steps'], 0)
            self.assertFalse((output / 'selection_frozen.json').exists())
            study.run(config, output, models)
            self.assertEqual(study.read(output / 'status.json')['phase'], 'complete')
            selection = study.read(output / 'selection_frozen.json')
            self.assertFalse(selection['test_used_for_selection'])
            self.assertEqual(len(study.read(output / 'test_results.json')), 20)
            for seed in (31, 47):
                logs = output / 'seeds' / f'seed-{seed}'
                self.assertTrue(study.read(logs / 'complete.json')['actor_changed'])
                self.assertTrue((logs / 'metrics.csv').exists())
                self.assertTrue((logs / 'loss_curves.png').exists())
                self.assertTrue((logs / 'learning_curves.png').exists())
                self.assertLessEqual(len(list((models / f'seed-{seed}/recovery').glob('step-*'))), 2)
                self.assertTrue((models / f'seed-{seed}/step-0000000256.zip').exists())
                self.assertTrue((models / f'seed-{seed}/step-0000000512.zip').exists())
            before = {path: study.sha(path) for path in models.rglob('*.zip')}
            study.run(config, output, models)
            self.assertEqual(before, {path: study.sha(path) for path in models.rglob('*.zip')})
            self.assertEqual(selection, study.read(output / 'selection_frozen.json'))
            self.assertTrue((output / 'index.html').exists())
            self.assertTrue((output / 'report.md').exists())
            self.assertTrue((output / 'test_comparison.png').exists())

    def test_checkpoint_publish_failure_does_not_replace_recovery_pointer(self):
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            env = SharedWorldVecEnv(ScratchWorld(
                [REPOSITORY_ROOT / 'experiments/two_intersections_unitsa/experiment.toml'], folder / 'world'))
            try:
                model = PPO('MlpPolicy', env, seed=31, device='cpu', n_steps=8,
                            batch_size=8, n_epochs=1, policy_kwargs=dict(net_arch=[16, 16]))
                study.save_recovery(model, env, folder, 0)
                previous = study.read(folder / 'resume.json')
                original = study.atomic_json

                def fail_pointer(path, value):
                    if Path(path).name == 'resume.json':
                        raise OSError('simulated interrupted publication')
                    return original(path, value)

                with patch.object(study, 'atomic_json', side_effect=fail_pointer):
                    with self.assertRaises(OSError):
                        study.save_recovery(model, env, folder, 0)
                self.assertEqual(study.read(folder / 'resume.json'), previous)
                restored, pointer, _ = study.restore(folder, env)
                self.assertEqual(restored.num_timesteps, 0)
                self.assertEqual(pointer['sha256'], previous['sha256'])
                study.save_recovery(restored, env, folder, 0)
                self.assertTrue(Path(study.read(folder / 'resume.json')['checkpoint']).exists())
            finally:
                env.close()

    def test_rejects_leaked_splits_and_incompatible_rollout_budget(self):
        with TemporaryDirectory() as temporary:
            config = Path(temporary) / 'config.toml'
            config.write_text(SMOKE.replace('test_seeds = [901]', 'test_seeds = [801]'))
            with self.assertRaises(ValueError):
                study.config_from(config)
            config.write_text(SMOKE.replace('total_timesteps = 512', 'total_timesteps = 513'))
            with self.assertRaises(ValueError):
                study.config_from(config)


if __name__ == '__main__':
    unittest.main()
