"""Compare actual ESP32 outputs with best.pt on recorded held-out observations."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch

from traffic_distillation.config import REPOSITORY_ROOT
from traffic_distillation.deployment.export_cpp import DEFAULT_CHECKPOINT, sha256
from traffic_distillation.deployment.serial_student import SerialStudent, open_serial
from traffic_distillation.student.model import load_student
from traffic_distillation.teacher.study import atomic_json


DEFAULT_DATA = REPOSITORY_ROOT / 'results/distillation/runs/student-mlp/samples'
DEFAULT_RESULTS = REPOSITORY_ROOT / 'results/hardware/runs'


def load_observations(data_dir, count=500):
    records = []
    for path in sorted(Path(data_dir).glob('test-r0-teacher-*.npz')):
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive['metadata']))['case']
            for i, observation in enumerate(archive['observations']):
                records.append(dict(observation=observation.copy(), source=path.name, profile=metadata['profile'],
                                    scenario_seed=metadata['seed'], tls_id=('A0', 'B0')[int(archive['tls'][i])],
                                    time_s=int(archive['time'][i])))
    if not records:
        raise ValueError('Нет сохранённых test-наблюдений. Сначала заверши scripts/train_student.py')
    # Round-robin across scenario files and junctions avoids testing only the
    # beginning of the first episode when --samples is small.
    groups = {}
    for record in records:
        groups.setdefault((record['source'], record['tls_id']), []).append(record)
    rng = np.random.default_rng(2028)
    for group in groups.values():
        rng.shuffle(group)
    ordered = [group[i] for i in range(max(map(len, groups.values()))) for group in groups.values() if i < len(group)]
    selected = ordered if count == 0 else ordered[:count]
    x = np.asarray([r.pop('observation') for r in selected], dtype=np.float32)
    if x.shape[1:] != (29,) or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError('Некорректные test-наблюдения')
    return x, selected


def timing(values):
    values = np.asarray(values, dtype=float)
    return dict(mean=float(values.mean()), median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                minimum=float(values.min()), maximum=float(values.max()))


def check(connection, observations, metadata, checkpoint, output, timeout=3, atol=3e-5, rtol=2e-5, hardware_tested=True):
    if observations.ndim != 2 or observations.shape[1:] != (29,) or not len(observations) or len(metadata) != len(observations):
        raise ValueError('Ожидаются непустые N×29 наблюдения и N записей происхождения')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status='running', checkpoint_sha256=sha256(checkpoint), requested=len(observations), checked=0,
                  atol=atol, rtol=rtol, hardware_tested=hardware_tested,
                  port=getattr(connection, 'port', None), baudrate=115200)
    atomic_json(output / 'report.json', report)
    client = SerialStudent(connection, timeout)
    rows = []
    try:
        report['device'] = client.handshake(report['checkpoint_sha256'])
        model = load_student(checkpoint)
        torch.set_num_threads(1)
        with torch.inference_mode():
            expected = model(torch.from_numpy(observations)).numpy()
        fields = ['request_id', 'source', 'profile', 'scenario_seed', 'tls_id', 'time_s', 'python_logit0', 'python_logit1',
                  'esp_logit0', 'esp_logit1', 'python_action', 'esp_action', 'max_abs_error',
                  'logits_close', 'action_match', 'python_logit_margin', 'near_tie', 'inference_us', 'round_trip_ms']
        with (output / 'predictions.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for index, (observation, provenance) in enumerate(zip(observations, metadata)):
                result = client.infer(observation, index + 1)
                reference = expected[index]
                error = float(np.abs(result['logits'] - reference).max())
                action = int(reference.argmax())
                margin = float(abs(reference[0] - reference[1]))
                row = dict(request_id=index + 1, **provenance,
                           python_logit0=float(reference[0]), python_logit1=float(reference[1]),
                           esp_logit0=float(result['logits'][0]), esp_logit1=float(result['logits'][1]),
                           python_action=action, esp_action=result['action'], max_abs_error=error,
                           logits_close=bool(np.allclose(result['logits'], reference, atol=atol, rtol=rtol)),
                           action_match=action == result['action'], python_logit_margin=margin,
                           near_tie=margin <= 2 * (atol + rtol * float(np.abs(reference).max())),
                           inference_us=result['inference_us'], round_trip_ms=result['round_trip_ms'])
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                report['checked'] = len(rows)
                if len(rows) % 50 == 0 or len(rows) == len(observations):
                    atomic_json(output / 'report.json', report)
                    print(f"Checked {len(rows)}/{len(observations)}; action mismatches={sum(not r['action_match'] for r in rows)}", flush=True)
        mismatches = [row for row in rows if not row['action_match'] or not row['logits_close']]
        with (output / 'mismatches.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(mismatches)
        np.savez_compressed(output / 'vectors.npz', observations=observations, python_logits=expected,
                            esp_logits=np.array([[r['esp_logit0'], r['esp_logit1']] for r in rows]))
        report.update(status='PASS' if not mismatches else 'FAIL',
                      action_mismatches=sum(not r['action_match'] for r in rows),
                      logit_mismatches=sum(not r['logits_close'] for r in rows),
                      action_agreement=sum(r['action_match'] for r in rows) / len(rows),
                      max_abs_logit_error=max(r['max_abs_error'] for r in rows),
                      inference_us=timing([r['inference_us'] for r in rows]),
                      round_trip_ms=timing([r['round_trip_ms'] for r in rows]),
                      note='inference_us is measured on ESP; round_trip_ms includes USB/UART and host waiting')
        atomic_json(output / 'report.json', report)
        (output / 'report.md').write_text(
            f"# ESP32 ↔ PyTorch: {report['status']}\n\n"
            f"Checked: {len(rows)}. Action mismatches: {report['action_mismatches']}. "
            f"Logit mismatches: {report['logit_mismatches']}.\n\n"
            f"Maximum absolute logit error: {report['max_abs_logit_error']:.9g}. "
            f"Tolerance: atol={atol}, rtol={rtol}.\n\n"
            f"ESP inference median: {report['inference_us']['median']:.1f} µs; "
            f"p95: {report['inference_us']['p95']:.1f} µs. "
            f"USB round-trip median: {report['round_trip_ms']['median']:.2f} ms.\n\n"
            'Every action mismatch is a failure, including near ties; see mismatches.csv. '
            'This verifies inference, not closed-loop traffic control.\n')
        print(f"{report['status']}: {len(rows)} observations; action agreement {report['action_agreement']:.2%}; max error {report['max_abs_logit_error']:.9g}")
        print('Report:', output / 'report.json')
        return report
    except BaseException as exc:
        report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'ERROR', error=str(exc))
        atomic_json(output / 'report.json', report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--samples', type=int, default=500, help='0 = all recorded test observations')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--boot-wait', type=float, default=2)
    parser.add_argument('--timeout', type=float, default=3)
    args = parser.parse_args()
    if args.samples < 0 or args.boot_wait < 0 or args.timeout <= 0:
        parser.error('samples/boot-wait must be nonnegative and timeout positive')
    x, metadata = load_observations(args.data_dir, args.samples)
    if args.output_dir:
        output = args.output_dir.resolve()
        if output.exists() and any(output.iterdir()):
            parser.error('--output-dir must be new or empty to preserve previous reports')
    else:
        DEFAULT_RESULTS.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix='esp-parity-', dir=DEFAULT_RESULTS))
    print(f'{len(x)} test observations. Close Arduino Serial Monitor before continuing.', flush=True)
    try:
        with open_serial(args.port, args.boot_wait) as connection:
            report = check(connection, x, metadata, args.checkpoint, output, args.timeout)
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        parser.exit(1, f'Проверка прервана: {exc}\n')
    if report['status'] != 'PASS':
        parser.exit(2, 'Есть несовпадения; смотри mismatches.csv.\n')
