"""Compile the actor and sketch protocol on host; never open or flash an ESP."""

from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from traffic_distillation.config import REPOSITORY_ROOT
from traffic_distillation.deployment.export_cpp import export, float_literal
from traffic_distillation.deployment.verify_cpp import verify
from traffic_distillation.student.model import StudentMLP


MOCK_ARDUINO = r'''
#pragma once
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
struct TestSerial {
  std::string input;
  std::size_t cursor = 0;
  std::ostringstream output;
  void begin(int) {}
  int available() { return static_cast<int>(input.size() - cursor); }
  int read() { return static_cast<unsigned char>(input[cursor++]); }
  template <class T> void print(T value) { output << value; }
  void print(float value, int digits) { output << std::fixed << std::setprecision(digits) << value; }
  template <class T> void println(T value) { print(value); println(); }
  void println(float value, int digits) { output << std::fixed << std::setprecision(digits) << value << '\n'; }
  void println() { output << '\n'; }
};
extern TestSerial Serial;
inline void delay(unsigned long) {}
inline uint32_t micros() { static uint32_t tick = 0; return ++tick; }
'''


class CppExportTests(unittest.TestCase):
    def test_float_literals_preserve_float32_bits(self):
        values = np.array([0, -0.0, 1, -1, 0.1, 1e-38, 1e38, np.nextafter(np.float32(0), np.float32(1))], dtype=np.float32)
        restored = np.array([np.float32(float_literal(value)[:-1]) for value in values])
        np.testing.assert_array_equal(values.view(np.uint32), restored.view(np.uint32))
        with self.assertRaises(ValueError):
            float_literal(np.nan)

    @unittest.skipUnless(shutil.which('clang++') or shutil.which('g++'), 'C++ compiler required')
    def test_compiled_weights_inference_and_serial_parser(self):
        torch.manual_seed(2028)
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            checkpoint = folder / 'student.pt'
            model = StudentMLP()
            with torch.no_grad():
                model.network[0].weight[0, 0] = -0.0
                model.network[0].weight[0, 1] = float(np.nextafter(np.float32(0), np.float32(1)))
            torch.save(dict(model=model.state_dict(), hidden=[32, 16], feature_version='scratch_lane_v1'), checkpoint)
            export(checkpoint, folder)
            source = REPOSITORY_ROOT / 'firmware/student_inference'
            shutil.copy2(source / 'student_model.h', folder / 'student_model.h')
            shutil.copy2(source / 'student_inference.ino', folder / 'student_inference.ino')
            result = verify(checkpoint, folder, data_dir=None)
            self.assertTrue(result['compiled_parameters_bit_exact'])
            self.assertTrue(result['actions_match'])
            self.assertFalse(result['hardware_tested'])
            (folder / 'Arduino.h').write_text(MOCK_ARDUINO)
            harness = folder / 'harness.cpp'
            harness.write_text('''#include <iostream>
#include <iterator>
#include "Arduino.h"
TestSerial Serial;
#include "student_inference.ino"
int main() {
  setup();
  Serial.output.str("");
  Serial.input.assign(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());
  loop();
  std::cout << Serial.output.str();
}
''')
            compiler = shutil.which('clang++') or shutil.which('g++')
            binary = folder / 'sketch_test'
            compiled = subprocess.run([compiler, '-std=c++11', '-O2', '-Wall', '-Wextra', '-Werror', '-I', str(folder),
                                       str(harness), '-o', str(binary)], capture_output=True, text=True, timeout=60)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            zeros = ' '.join(['0'] * 29)
            request = '\n'.join(['PING 12', 'INFO', 'SELFTEST', f'INFER 7 {zeros}',
                                 f'INFER -1 {zeros}', 'INFER 9 nan ' + ' '.join(['0'] * 28),
                                 f'INFER 10 {zeros} 0', 'INFER 11 0', 'a' * 900, 'PING']) + '\n'
            output = subprocess.run([str(binary)], input=request, capture_output=True, text=True, check=True).stdout.splitlines()
            self.assertEqual(output[0], 'PONG 12')
            self.assertTrue(output[1].startswith('INFO student_mlp float32 29 32 16 2 sha256='))
            self.assertTrue(output[2].startswith('SELFTEST OK'))
            predicted = output[3].split()
            self.assertEqual(predicted[:2], ['RESULT', '7'])
            with torch.inference_mode():
                expected = model(torch.zeros(1, 29)).numpy()[0]
            self.assertEqual(int(predicted[2]), int(expected.argmax()))
            np.testing.assert_allclose([float(predicted[3]), float(predicted[4])], expected, atol=3e-5, rtol=2e-5)
            self.assertEqual(output[4:], ['ERR invalid-request-id', 'ERR invalid-feature', 'ERR extra-features',
                                          'ERR expected-29-features', 'ERR line-too-long', 'PONG'])

    def test_rejects_wrong_architecture_and_source_hash(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            checkpoint = folder / 'student.pt'
            model = StudentMLP([8, 4])
            torch.save(dict(model=model.state_dict(), hidden=[8, 4], feature_version='scratch_lane_v1'), checkpoint)
            with self.assertRaises(ValueError):
                export(checkpoint, folder)
            with self.assertRaises(ValueError):
                export(checkpoint, folder, expected_sha='wrong')


if __name__ == '__main__':
    unittest.main()
