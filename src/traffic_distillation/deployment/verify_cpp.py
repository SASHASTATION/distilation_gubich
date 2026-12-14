"""Compile the portable C++ actor and compare its bits, logits and actions to PyTorch."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from traffic_distillation.config import REPOSITORY_ROOT
from traffic_distillation.deployment.export_cpp import DEFAULT_CHECKPOINT, DEFAULT_OUTPUT, sha256
from traffic_distillation.student.model import load_student


DEFAULT_DATA = REPOSITORY_ROOT / 'results/distillation/runs/student-mlp/samples'


def verify(checkpoint=DEFAULT_CHECKPOINT, sketch_dir=DEFAULT_OUTPUT, data_dir=DEFAULT_DATA, output=None):
    checkpoint, sketch_dir = Path(checkpoint).resolve(), Path(sketch_dir).resolve()
    manifest = json.loads((sketch_dir / 'model_manifest.json').read_text())
    if manifest['checkpoint_sha256'] != sha256(checkpoint) or manifest['header_sha256'] != sha256(sketch_dir / 'student_weights.h'):
        raise ValueError('Checkpoint/header no longer match the export manifest; regenerate the header')
    compiler = shutil.which('clang++') or shutil.which('g++')
    if compiler is None:
        raise RuntimeError('Install a C++ compiler (on macOS: xcode-select --install)')
    model = load_student(checkpoint)
    torch.set_num_threads(1)
    rng = np.random.default_rng(2028)
    inputs = [np.zeros((1, 29), dtype=np.float32), np.ones((1, 29), dtype=np.float32),
              np.linspace(0, 1, 29, dtype=np.float32)[None, :], rng.random((1000, 29), dtype=np.float32)]
    sources = []
    if data_dir is not None:
        for path in sorted(Path(data_dir).glob('test-r0-teacher-*.npz')):
            with np.load(path, allow_pickle=False) as archive:
                values = archive['observations']
                if values.shape[1:] != (29,) or not np.isfinite(values).all():
                    raise ValueError(f'Invalid observations in {path}')
                inputs.append(values.astype(np.float32, copy=False))
                sources.append(path.name)
    observations = np.concatenate(inputs)
    runner_source = REPOSITORY_ROOT / 'firmware/native/student_runner.cpp'
    flags = ['-std=c++11', '-O2', '-Wall', '-Wextra', '-Werror', '-ffp-contract=off']
    with TemporaryDirectory(prefix='student-cpp-') as temporary:
        binary = Path(temporary) / 'student_runner'
        subprocess.run([compiler, *flags, '-I', str(sketch_dir), str(runner_source), '-o', str(binary)],
                       check=True, capture_output=True, text=True, timeout=60)
        dumped = subprocess.run([str(binary), '--dump-weights'], check=True, capture_output=True, text=True, timeout=10)
        actual_bits = np.array([int(value, 16) for value in dumped.stdout.split()], dtype=np.uint32)
        original = np.concatenate([model.state_dict()[key].numpy().ravel() for key in manifest['source_tensor_order']])
        np.testing.assert_array_equal(actual_bits, original.view(np.uint32), err_msg='Compiled weights changed float32 bits')
        self_test = subprocess.run([str(binary), '--self-test'], check=True, capture_output=True, text=True, timeout=10)
        request = '\n'.join(' '.join(format(float(value), '.9g') for value in row) for row in observations) + '\n'
        response = subprocess.run([str(binary)], input=request, check=True, capture_output=True, text=True, timeout=30)
    values = np.asarray([[float(value) for value in row.split()] for row in response.stdout.splitlines()])
    if values.shape != (len(observations), 3):
        raise ValueError('Unexpected number of C++ predictions')
    with torch.inference_mode():
        expected = model(torch.from_numpy(observations)).numpy()
    np.testing.assert_allclose(values[:, :2], expected, atol=3e-5, rtol=2e-5)
    matches = values[:, 2].astype(int) == expected.argmax(axis=-1)
    if not matches.all():
        raise ValueError(f'C++ action differs on {int((~matches).sum())} inputs')
    result = dict(checkpoint_sha256=manifest['checkpoint_sha256'], header_sha256=manifest['header_sha256'],
                  cpp_model_sha256=sha256(sketch_dir / 'student_model.h'), samples=len(observations),
                  synthetic_samples=1003, recorded_samples=len(observations) - 1003, recorded_sources=sources,
                  compiled_parameters_bit_exact=True, actions_match=True, action_agreement=float(matches.mean()),
                  max_abs_logit_error=float(np.abs(values[:, :2] - expected).max()),
                  atol=3e-5, rtol=2e-5, native_self_test=self_test.stdout.strip(),
                  compiler=Path(compiler).name, flags=flags,
                  hardware_tested=False, note='Native C++ comparison on Mac; ESP32 firmware must still be uploaded and checked')
    report = Path(output) if output else sketch_dir / 'verification.json'
    report.write_text(json.dumps(result, indent=2) + '\n')
    print(f'PASS: {len(actual_bits)} weights bit-exact; {len(observations)} inputs; actions match 100%.')
    print(f'Max absolute logit error: {result["max_abs_logit_error"]:.9g}')
    print('Verification:', report)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--sketch-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    verify(args.checkpoint, args.sketch_dir, args.data_dir, args.output)
