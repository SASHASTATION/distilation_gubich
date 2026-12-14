"""Check feature semantics, immutable source weights, and an actual PPO weight update."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from traffic_distillation.config import REPOSITORY_ROOT
from traffic_distillation.teacher.checkpoints import ORIGINAL, freeze_original, sha256
from traffic_distillation.teacher.observations import encode_frame, encode_local_frame


class FineTuneTests(unittest.TestCase):
    def test_next_phase_repair_is_cyclic_and_preserves_other_features(self):
        raw = {"movement_ids": ["east--s", "north--s"], "movement_directions": {"east--s": "s", "north--s": "s"},
               "movement_lane_numbers": {"east--s": 2, "north--s": 2}, "last_step_occupancy": [10, 20],
               "this_phase": [True, False], "next_phase": [False, False]}
        controller = SimpleNamespace(phase_index=0, num_green_phases=2)
        light = SimpleNamespace(tls_action=controller, phase2movements={0: ["east--s"], 1: ["north--s"]})
        simulation = SimpleNamespace(scene_objects={"tls": SimpleNamespace(traffic_lights={"A0": light})})
        repaired = encode_local_frame(simulation, "A0", raw, "next_phase_v2")
        np.testing.assert_array_equal(repaired[:, :6], encode_frame(raw)[:, :6])
        self.assertEqual(repaired[:2, 6].tolist(), [0, 1])
        controller.phase_index = 1
        self.assertEqual(encode_local_frame(simulation, "A0", raw, "next_phase_v2")[:2, 6].tolist(), [1, 0])
        self.assertEqual(raw["next_phase"], [False, False])

    def test_reference_copy_is_read_only_and_identical(self):
        before = sha256(ORIGINAL)
        reference = freeze_original()
        self.assertEqual(reference["sha256"], before)
        self.assertEqual(sha256(reference["copy"]), before)
        self.assertEqual(Path(reference["copy"]).stat().st_mode & 0o222, 0)
        self.assertEqual(sha256(ORIGINAL), before)

    def test_ppo_really_updates_actor_and_alternates_learner(self):
        from traffic_distillation.teacher.training_env import SharedPolicyEnv
        from traffic_distillation.teacher.finetune import actor_fingerprint, load_policy
        with TemporaryDirectory() as directory:
            env = SharedPolicyEnv([REPOSITORY_ROOT / "experiments/two_intersections_unitsa/experiment.toml"], directory)
            model = load_policy(ORIGINAL, env=env, training=True,
                                parameters={"learning_rate": 0.0001, "n_steps": 8, "batch_size": 4, "n_epochs": 1,
                                            "ent_coef": 0.03})
            env.policy = model
            before = actor_fingerprint(model)
            model.num_timesteps = 0
            model._last_obs = None
            try:
                self.assertGreater(model.lr_schedule(1), 0)
                model.learn(total_timesteps=16, reset_num_timesteps=False)
                self.assertNotEqual(actor_fingerprint(model), before)
                self.assertEqual(env.focus, "A0")
                observation, info = env.reset()
                self.assertEqual(info["learner_tls"], "B0")
                self.assertEqual(observation.shape, (5, 12, 7))
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
