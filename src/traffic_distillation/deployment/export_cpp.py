"""Export the selected float32 student without changing its weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from traffic_distillation.config import REPOSITORY_ROOT
from traffic_distillation.student.model import load_student


DEFAULT_CHECKPOINT = REPOSITORY_ROOT / 'checkpoints/student/student-mlp/best.pt'
DEFAULT_OUTPUT = REPOSITORY_ROOT / 'firmware/student_inference'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def float_literal(value):
    # Nine significant decimal digits round-trip every finite IEEE float32.
    value = np.float32(value)
    if not np.isfinite(value):
        raise ValueError('Non-finite model value')
    result = format(float(value), '.9g')
    if '.' not in result and 'e' not in result.lower():
        result += '.0'
    return result + 'f'


def array_declaration(name, array, ctype='float'):
    array = np.asarray(array)
    dimensions = ''.join(f'[{size}]' for size in array.shape)
    literal = float_literal if ctype == 'float' else lambda value: str(int(value))
    if array.ndim == 1:
        content = '  ' + ', '.join(literal(value) for value in array)
    elif array.ndim == 2:
        content = ',\n'.join('  {' + ', '.join(literal(value) for value in row) + '}' for row in array)
    else:
        raise ValueError('Only vectors and matrices are supported')
    return f'static const {ctype} {name}{dimensions} = {{\n{content}\n}};\n'


def export(checkpoint=DEFAULT_CHECKPOINT, output_dir=DEFAULT_OUTPUT, expected_sha=None):
    checkpoint, output = Path(checkpoint).resolve(), Path(output_dir).resolve()
    digest = sha256(checkpoint)
    if expected_sha and digest != expected_sha:
        raise ValueError('Checkpoint differs from the frozen student selection')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved.get('hidden') != [32, 16] or saved.get('feature_version') != 'scratch_lane_v1':
        raise ValueError('Expected scratch_lane_v1 student with hidden layers [32, 16]')
    if any(value.dtype != torch.float32 for value in saved['model'].values()):
        raise ValueError('Source tensors must already be float32; implicit conversion is forbidden')
    model = load_student(checkpoint)
    if sum(value.numel() for value in model.parameters()) != 1522:
        raise ValueError('Unexpected parameter count')
    tensors = [('kW1', 'network.0.weight'), ('kB1', 'network.0.bias'),
               ('kW2', 'network.2.weight'), ('kB2', 'network.2.bias'),
               ('kW3', 'network.4.weight'), ('kB3', 'network.4.bias')]
    golden_inputs = np.stack([np.zeros(29, dtype=np.float32), np.linspace(0, 1, 29, dtype=np.float32),
                              np.array([0.] * 24 + [1., 0., 0., 0.4, 0.], dtype=np.float32)])
    with torch.inference_mode():
        golden_outputs = model(torch.from_numpy(golden_inputs)).numpy()
    lines = ['// Generated from best.pt; do not edit the arrays manually.',
             '// Float32, row-major [out_features][in_features], no quantization.',
             '#pragma once', '#include <cstddef>', 'namespace traffic_student {',
             'static_assert(sizeof(float) == 4, "Model requires 32-bit float");',
             'constexpr std::size_t kInputSize = 29;', 'constexpr std::size_t kHidden1Size = 32;',
             'constexpr std::size_t kHidden2Size = 16;', 'constexpr std::size_t kOutputSize = 2;',
             'constexpr std::size_t kParameterCount = 1522;',
             f'static const char kCheckpointSha256[] = "{digest}";']
    state = model.state_dict()
    lines += [array_declaration(name, state[key].numpy()) for name, key in tensors]
    lines += ['constexpr std::size_t kSelfTestCount = 3;', array_declaration('kSelfTestInputs', golden_inputs),
              array_declaration('kSelfTestOutputs', golden_outputs),
              array_declaration('kSelfTestActions', golden_outputs.argmax(axis=-1), 'int'), '}  // namespace traffic_student', '']
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'student_weights.h'
    temporary = output / 'student_weights.h.tmp'
    temporary.write_text('\n'.join(lines))
    temporary.replace(destination)
    manifest = dict(checkpoint=checkpoint.name, checkpoint_sha256=digest, epoch=saved.get('epoch'),
                    teacher_sha256=saved.get('teacher_sha256'), feature_version='scratch_lane_v1',
                    architecture=[29, 32, 16, 2], activations=['ReLU', 'ReLU', 'linear'], dtype='float32',
                    parameters=1522, parameter_bytes=6088, layout='out_features,in_features',
                    action='index of largest output; ties select 0', header_sha256=sha256(destination),
                    source_tensor_order=[key for _, key in tensors], golden_cases=3)
    (output / 'model_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Weights:', destination)
    print('Checkpoint SHA-256:', digest)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--expected-sha')
    args = parser.parse_args()
    expected = args.expected_sha
    selection = REPOSITORY_ROOT / 'results/distillation/runs/student-mlp/selection_frozen.json'
    if expected is None and args.checkpoint.resolve() == DEFAULT_CHECKPOINT and selection.exists():
        expected = json.loads(selection.read_text())['student_sha256']
    export(args.checkpoint, args.output_dir, expected)
