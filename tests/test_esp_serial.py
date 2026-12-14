"""Protocol tests use a mock transport, never an actual serial port."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from traffic_distillation.deployment.export_cpp import sha256
from traffic_distillation.deployment.serial_student import SerialStudent
from traffic_distillation.deployment.verify_esp import check
from traffic_distillation.student.model import StudentMLP


class MockSerial:
    port = 'MOCK'

    def __init__(self, model, checksum, wrong_action=False, wrong_id=False):
        self.model, self.checksum = model, checksum
        self.wrong_action, self.wrong_id = wrong_action, wrong_id
        self.pending = b''

    def write(self, data):
        fields = data.decode().split()
        if fields[0] == 'INFO':
            self.pending += f'READY student_inference v1\nINFO student_mlp float32 29 32 16 2 sha256={self.checksum}\n'.encode()
        elif fields[0] == 'SELFTEST':
            self.pending += b'SELFTEST OK max_abs_error=0.000000119\n'
        else:
            obs = torch.tensor([[float(value) for value in fields[2:]]])
            with torch.inference_mode():
                logits = self.model(obs).numpy()[0]
            action = int(logits.argmax()) ^ int(self.wrong_action)
            number = int(fields[1]) + int(self.wrong_id)
            self.pending += f'RESULT {number} {action} {logits[0]:.9f} {logits[1]:.9f} 42\n'.encode()

    def flush(self):
        pass

    def readline(self):
        if not self.pending:
            return b''
        # Deliberately split lines to exercise buffering and startup messages.
        end = self.pending.find(b'\n') + 1
        size = min(end, 11) if end else min(len(self.pending), 11)
        result, self.pending = self.pending[:size], self.pending[size:]
        return result


class EspSerialTests(unittest.TestCase):
    def test_cli_reports_termios_failure_without_hiding_other_errors(self):
        import termios
        from traffic_distillation.deployment.serial_cli import run_serial_cli
        def bad_driver():
            raise termios.error(22, 'Invalid argument')
        with self.assertRaises(SystemExit) as caught:
            run_serial_cli(bad_driver)
        self.assertIn('115200', str(caught.exception))
        self.assertIn('USB', str(caught.exception))
        def unrelated():
            raise ValueError('bad checkpoint')
        with self.assertRaises(ValueError):
            run_serial_cli(unrelated)

    def test_hash_and_request_id_checked_before_accepting_inference(self):
        model = StudentMLP()
        client = SerialStudent(MockSerial(model, 'abc'), timeout=0.1)
        self.assertEqual(client.handshake('abc')['selftest_max_abs_error'], 1.19e-7)
        with self.assertRaises(ValueError):
            SerialStudent(MockSerial(model, 'wrong'), timeout=0.1).handshake('abc')
        with self.assertRaises(ValueError):
            SerialStudent(MockSerial(model, 'abc', wrong_id=True), timeout=0.1).infer(np.zeros(29), 1)
        with self.assertRaises(ValueError):
            client.infer(np.zeros(28), 1)

    def test_saved_report_fails_for_action_difference_even_when_logits_match(self):
        torch.manual_seed(2028)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = StudentMLP()
            checkpoint = root / 'best.pt'
            torch.save(dict(model=model.state_dict(), hidden=[32, 16], feature_version='scratch_lane_v1'), checkpoint)
            x = np.random.default_rng(2028).random((12, 29), dtype=np.float32)
            metadata = [dict(source='mock', profile='balanced', scenario_seed=1, tls_id='A0', time_s=i * 5) for i in range(len(x))]
            result = check(MockSerial(model, sha256(checkpoint)), x, metadata, checkpoint, root / 'pass', hardware_tested=False)
            self.assertEqual(result['status'], 'PASS')
            self.assertFalse(result['hardware_tested'])
            self.assertEqual(result['inference_us']['median'], 42)
            result = check(MockSerial(model, sha256(checkpoint), wrong_action=True), x, metadata, checkpoint,
                           root / 'fail', hardware_tested=False)
            self.assertEqual(result['status'], 'FAIL')
            self.assertEqual(result['action_mismatches'], 12)
            self.assertEqual(result['logit_mismatches'], 0)
            self.assertTrue((root / 'fail/mismatches.csv').exists())

    def test_silent_port_times_out(self):
        class Silent:
            def write(self, data): pass
            def flush(self): pass
            def readline(self): return b''
        with self.assertRaises(TimeoutError):
            SerialStudent(Silent(), timeout=0.002).handshake('abc')


if __name__ == '__main__':
    unittest.main()
