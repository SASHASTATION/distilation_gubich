"""Real shared SUMO worlds with an explicitly mocked ESP transport."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from traffic_distillation.config import REPOSITORY_ROOT
from traffic_distillation.deployment.hybrid import execute, prepare_mac, run_case
from traffic_distillation.deployment.export_cpp import sha256
from traffic_distillation.student.model import StudentMLP
from traffic_distillation.teacher.study import read


CASES = [dict(profile='balanced', seed=42, experiment=str(REPOSITORY_ROOT / 'experiments/two_intersections_unitsa/experiment.toml')),
         dict(profile='tidal_peak', seed=42, experiment=str(REPOSITORY_ROOT / 'experiments/two_intersections_tidal/experiment.toml'))]


class MockDevice:
    def __init__(self, model, checksum, opposite=False, fail=False):
        self.model, self.checksum = model, checksum
        self.opposite, self.fail = opposite, fail
        self.calls = []

    def handshake(self, expected):
        if expected != self.checksum:
            raise ValueError('checksum mismatch')
        return dict(checkpoint_sha256=expected, selftest_max_abs_error=0, info='MOCK: no hardware')

    def infer(self, observation, request_id):
        if self.fail:
            raise TimeoutError('simulated disconnected ESP')
        self.calls.append(request_id)
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(observation[None, :])).numpy()[0]
        return dict(action=int(logits.argmax()) ^ int(self.opposite), logits=logits,
                    inference_us=53, round_trip_ms=0.1)


class HybridStudentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2028)

    def test_paired_worlds_routing_trace_and_completed_case_cache(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = StudentMLP().eval()
            checkpoint = root / 'best.pt'
            torch.save(dict(model=model.state_dict(), hidden=[32, 16], feature_version='scratch_lane_v1'), checkpoint)
            output = root / 'run'
            prepare_mac(CASES, checkpoint, output, hardware_tested=False)
            device = MockDevice(model, sha256(checkpoint))
            result = execute(CASES, checkpoint, output, device, hardware_tested=False)
            self.assertEqual(result['status'], 'PASS')
            self.assertFalse(result['hardware_tested'])
            self.assertEqual(len(device.calls), 600 // 5 + 1080 // 5)
            self.assertEqual(device.calls, list(range(1, len(device.calls) + 1)))
            self.assertTrue(all(pair['sampled_traces_match'] for pair in result['pairs']))
            marker = output / 'cases/balanced-42/esp_mac/complete.json'
            mixed = read(marker)
            with (Path(mixed['attempt']) / 'decisions.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 240)
            self.assertEqual(sorted({int(row['time_s']) for row in rows}), list(range(0, 600, 5)))
            self.assertTrue(all(row['source'] == ('ESP32' if row['tls_id'] == 'A0' else 'Mac') for row in rows))
            self.assertTrue(all(row['action_match'] == 'True' for row in rows))
            again = MockDevice(model, sha256(checkpoint))
            execute(CASES, checkpoint, output, again, hardware_tested=False)
            self.assertEqual(again.calls, [])
            self.assertEqual(read(marker)['attempt'], mixed['attempt'])

    def test_remote_action_used_even_when_mac_shadow_disagrees(self):
        with TemporaryDirectory() as temporary:
            model = StudentMLP().eval()
            device = MockDevice(model, 'mock', opposite=True)
            record = run_case(CASES[0], 'esp_mac', model, Path(temporary), device, hardware_tested=False)
            self.assertEqual(record['action_mismatches'], 120)
            self.assertEqual(record['logit_mismatches'], 0)
            with (Path(record['attempt']) / 'decisions.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            for row in rows:
                expected = int(row['shadow_mac_action']) ^ (row['tls_id'] == 'A0')
                self.assertEqual(int(row['action']), expected)
            with np.load(Path(record['attempt']) / 'observations.npz') as data:
                self.assertEqual(data['actions'].tolist(), [int(r['action']) for r in rows])

    def test_connection_failure_is_not_replaced_by_mac_and_can_resume(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = StudentMLP().eval()
            checkpoint = root / 'best.pt'
            torch.save(dict(model=model.state_dict(), hidden=[32, 16], feature_version='scratch_lane_v1'), checkpoint)
            output = root / 'run'
            with self.assertRaises(TimeoutError):
                execute(CASES[:1], checkpoint, output, MockDevice(model, sha256(checkpoint), fail=True), hardware_tested=False)
            self.assertEqual(read(output / 'status.json')['phase'], 'ERROR')
            self.assertFalse((output / 'cases/balanced-42/esp_mac/complete.json').exists())
            partial = list((output / 'cases/balanced-42/esp_mac').glob('attempt-*/error.json'))
            self.assertEqual(len(partial), 1)
            self.assertEqual(read(partial[0])['completed_decisions'], 0)
            baseline = read(output / 'cases/balanced-42/mac_mac/complete.json')['attempt']
            result = execute(CASES[:1], checkpoint, output, MockDevice(model, sha256(checkpoint)), hardware_tested=False)
            self.assertEqual(result['status'], 'PASS')
            self.assertEqual(read(output / 'cases/balanced-42/mac_mac/complete.json')['attempt'], baseline)


if __name__ == '__main__':
    unittest.main()
