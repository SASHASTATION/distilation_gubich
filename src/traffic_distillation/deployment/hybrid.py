"""Paired hardware-in-the-loop experiment: Mac/Mac versus ESP(A0)/Mac(B0)."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import mkdtemp
import time

import numpy as np
import torch

from traffic_distillation.config import REPOSITORY_ROOT, load_experiment, resolve_saved_path
from traffic_distillation.deployment.export_cpp import DEFAULT_CHECKPOINT, sha256
from traffic_distillation.deployment.serial_student import SerialStudent, open_serial
from traffic_distillation.deployment.verify_esp import timing
from traffic_distillation.student.model import load_student
from traffic_distillation.teacher.scratch_env import ScratchWorld
from traffic_distillation.teacher.study import atomic_json, read, run_lock, write_csv


DEFAULT_SPLITS = REPOSITORY_ROOT / 'results/distillation/runs/student-mlp/splits.json'
DEFAULT_RUN = REPOSITORY_ROOT / 'results/hardware/runs/hybrid-study'
MODES = ('mac_mac', 'esp_mac')
DECISION_FIELDS = ['time_s', 'tls_id', 'source', 'request_id', 'action', 'shadow_mac_action',
                   'action_match', 'logit0', 'logit1', 'shadow_logit0', 'shadow_logit1',
                   'logits_close', 'max_abs_error', 'inference_us', 'round_trip_ms',
                   'signal_before', 'signal_after']


def input_signature(case):
    settings = load_experiment(case['experiment'])
    if settings['simulation']['seed'] != case['seed']:
        raise ValueError('Scenario seed differs from the test manifest')
    paths = [Path(case['experiment']), settings['network'], settings['routes'], settings['sumocfg'], *settings['additional']]
    return dict(seed=settings['simulation']['seed'], seconds=settings['simulation']['steps'],
                input_sha256={path.name: sha256(path) for path in paths})


def selected_cases(manifest, limit=0):
    cases = [dict(case, experiment=str(resolve_saved_path(case['experiment'])))
             for case in read(manifest)['test']]
    if not cases or len({(r['profile'], r['seed']) for r in cases}) != len(cases):
        raise ValueError('Expected nonempty, unique test scenarios')
    # A two-case smoke run includes one balanced and one tidal scenario.
    cases = sorted(cases, key=lambda r: (r['seed'], r['profile']))
    return cases[:limit] if limit else cases


def local_logits(model, observation):
    start = time.perf_counter()
    with torch.inference_mode():
        values = model(torch.from_numpy(observation[None, :])).numpy()[0]
    return values, (time.perf_counter() - start) * 1e6


def update_trace(digest, world):
    vehicles = []
    for vehicle in sorted(world.sumo.vehicle.getIDList()):
        vehicles.append((vehicle, world.sumo.vehicle.getLaneID(vehicle),
                         round(world.sumo.vehicle.getLanePosition(vehicle), 8),
                         round(world.sumo.vehicle.getSpeed(vehicle), 8)))
    signals = [world.sumo.trafficlight.getRedYellowGreenState(tls) for tls in world.tls_ids]
    digest.update(json.dumps([world.time, signals, vehicles], separators=(',', ':')).encode())
    digest.update(b'\n')


def run_case(case, mode, model, parent, client=None, request_counter=None, hardware_tested=True):
    if mode not in MODES or (mode == 'esp_mac' and client is None):
        raise ValueError('ESP mode requires a connected SerialStudent')
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    attempt = Path(mkdtemp(prefix='attempt-', dir=parent))
    world = ScratchWorld([case['experiment']], attempt / 'world')
    trace = hashlib.sha256()
    decisions, inputs = [], []
    request_counter = request_counter if request_counter is not None else [0]
    started = time.perf_counter()
    try:
        observations = world.reset()
        if world.tls_ids != ['A0', 'B0']:
            raise ValueError('Expected A0 then B0: only A0 is assigned to ESP')
        sumo_version = list(world.sumo.getVersion())
        with (attempt / 'decisions.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=DECISION_FIELDS)
            writer.writeheader()
            while world.time < world.seconds:
                before = world.time
                actions, current = [], []
                for index, tls in enumerate(world.tls_ids):
                    reference, host_time = local_logits(model, observations[index])
                    shadow = int(reference.argmax())
                    row = dict(time_s=before, tls_id=tls, source='Mac', request_id='', action=shadow,
                               shadow_mac_action=shadow, action_match=True,
                               logit0=float(reference[0]), logit1=float(reference[1]),
                               shadow_logit0=float(reference[0]), shadow_logit1=float(reference[1]),
                               logits_close=True, max_abs_error=0, inference_us=host_time, round_trip_ms='',
                               signal_before=world.sumo.trafficlight.getRedYellowGreenState(tls))
                    if mode == 'esp_mac' and tls == 'A0':
                        request_counter[0] += 1
                        response = client.infer(observations[index], request_counter[0])
                        row.update(source='ESP32', request_id=request_counter[0], action=response['action'],
                                   action_match=response['action'] == shadow,
                                   logit0=float(response['logits'][0]), logit1=float(response['logits'][1]),
                                   logits_close=bool(np.allclose(response['logits'], reference, atol=3e-5, rtol=2e-5)),
                                   max_abs_error=float(np.abs(response['logits'] - reference).max()),
                                   inference_us=response['inference_us'], round_trip_ms=response['round_trip_ms'])
                    actions.append(row['action'])
                    inputs.append(observations[index].copy())
                    current.append(row)
                # Both requests are ready before the one shared five-second advance.
                observations, _, _, _ = world.advance(actions)
                if world.time - before != world.interval:
                    raise RuntimeError('SUMO clock advanced by an unexpected interval')
                for row in current:
                    row['signal_after'] = world.sumo.trafficlight.getRedYellowGreenState(row['tls_id'])
                    writer.writerow(row)
                    decisions.append(row)
                stream.flush()
                update_trace(trace, world)
                if world.time % 100 == 0:
                    print(f"{case['profile']} {case['seed']} {mode}: t={world.time}/{world.seconds}s", flush=True)
        record = {**case, **world.summary(), **input_signature(case), 'mode': mode,
                  'sumo_version': sumo_version, 'hardware_tested': bool(hardware_tested and mode == 'esp_mac'),
                  'wall_seconds': time.perf_counter() - started, 'attempt': str(attempt),
                  'trace_sha256': trace.hexdigest(),
                  'control': dict(interval=world.interval, min_green=world.min_green, max_green=world.max_green, yellow=world.yellow)}
        if record['unaccounted_vehicles'] or record['collisions'] or record['teleports']:
            raise RuntimeError('Invalid traffic accounting, collisions or teleports')
        remote = [r for r in decisions if r['source'] == 'ESP32']
        record['esp_requests'] = len(remote)
        record['action_mismatches'] = sum(not r['action_match'] for r in remote)
        record['logit_mismatches'] = sum(not r['logits_close'] for r in remote)
        record['max_abs_logit_error'] = max((r['max_abs_error'] for r in remote), default=0)
        if remote:
            record['esp_inference_us'] = timing([r['inference_us'] for r in remote])
            record['usb_round_trip_ms'] = timing([r['round_trip_ms'] for r in remote])
        record['mac_inference_us'] = timing([r['inference_us'] for r in decisions if r['source'] == 'Mac'])
        np.savez_compressed(attempt / 'observations.npz', observations=np.asarray(inputs, dtype=np.float32),
                            actions=np.asarray([r['action'] for r in decisions], dtype=np.int8))
        atomic_json(attempt / 'metrics.json', record)
        return record
    except BaseException as exc:
        atomic_json(attempt / 'error.json', dict(error=str(exc), mode=mode, case=case, completed_decisions=len(decisions)))
        raise
    finally:
        world.close()


def transport_statistics(records):
    remote = []
    for record in records:
        if record['mode'] == 'esp_mac':
            with (Path(record['attempt']) / 'decisions.csv').open() as stream:
                remote.extend(row for row in csv.DictReader(stream) if row['source'] == 'ESP32')
    if not remote:
        return {}
    return dict(inference_us=timing([float(r['inference_us']) for r in remote]),
                round_trip_ms=timing([float(r['round_trip_ms']) for r in remote]))


def build_report(output, records, cases, hardware_tested):
    pairs = []
    for case in cases:
        local = [r for r in records if r['profile'] == case['profile'] and r['seed'] == case['seed']]
        if len(local) != 2 or {r['mode'] for r in local} != set(MODES):
            raise ValueError('Incomplete paired comparison')
        baseline = next(r for r in local if r['mode'] == 'mac_mac')
        mixed = next(r for r in local if r['mode'] == 'esp_mac')
        for key in ('input_sha256', 'seed', 'seconds', 'sumo_version', 'control'):
            if baseline[key] != mixed[key]:
                raise ValueError(f'Unpaired run settings: {key}')
        pairs.append(dict(profile=case['profile'], seed=case['seed'],
                          delta_cost=mixed['cost_per_second'] - baseline['cost_per_second'],
                          delta_arrived=mixed['arrived'] - baseline['arrived'],
                          delta_pending=mixed['waiting_for_insertion'] - baseline['waiting_for_insertion'],
                          sampled_traces_match=mixed['trace_sha256'] == baseline['trace_sha256'],
                          action_mismatches=mixed['action_mismatches'], logit_mismatches=mixed['logit_mismatches']))
    agreement = (all(p['sampled_traces_match'] and p['action_mismatches'] == 0 and p['logit_mismatches'] == 0
                     and abs(p['delta_cost']) <= 1e-9 and p['delta_arrived'] == 0 and p['delta_pending'] == 0 for p in pairs)
                 and all(r['all_axes_served'] for r in records))
    times = transport_statistics(records)
    summary = dict(status='PASS' if agreement else 'DIFFERENCES', hardware_tested=hardware_tested,
                   cases=len(cases), runs=len(records), esp_requests=sum(r['esp_requests'] for r in records),
                   all_axes_served=all(r['all_axes_served'] for r in records), pairs=pairs, timing=times)
    atomic_json(output / 'summary.json', summary)
    atomic_json(output / 'test_results.json', records)
    fields = ['profile', 'seed', 'mode', 'arrived', 'remaining', 'waiting_for_insertion', 'cost_per_second',
              'all_axes_served', 'esp_requests', 'action_mismatches', 'logit_mismatches', 'wall_seconds', 'hardware_tested']
    write_csv(output / 'comparison.csv', records, fields)
    write_csv(output / 'paired_deltas.csv', pairs, list(pairs[0]))
    lines = ['# Student: оба узла на Mac / A0 на ESP32, B0 на Mac', '',
             f"Результат: {summary['status']}; физических тестов ESP: {hardware_tested}; сценариев: {len(cases)}; прогонов: {len(records)}.",
             f"Запросов inference на ESP: {summary['esp_requests']}.", '',
             'В режиме esp_mac запрос фазы A0 берётся только из ответа ESP. Дополнительный расчёт A0 на Mac '
             'используется для диагностики, но не заменяет решение ESP. Сбой связи останавливает прогон.', '',
             'SUMO выполняется в виртуальном времени: во время USB-обмена мир ждёт. Это hardware-in-the-loop '
             'проверка корректности переноса, не испытание управления с жёсткими real-time ограничениями. '
             'Минимальный/максимальный зелёный и жёлтый выполняет тот же Python-контроллер.', '']
    profiles = list(dict.fromkeys(r['profile'] for r in records))
    for profile in profiles:
        lines += [f'## {profile}', '', '| Режим | Cost/с ↓ | Прибыли ↑ | Ждут вставки в конце ↓ | Обе оси во всех случаях |',
                  '|---|---:|---:|---:|---|']
        for mode in MODES:
            local = [r for r in records if r['profile'] == profile and r['mode'] == mode]
            lines.append(f"| {mode} | {mean(r['cost_per_second'] for r in local):.4f} | {mean(r['arrived'] for r in local):.1f} | "
                         f"{mean(r['waiting_for_insertion'] for r in local):.1f} | {'да' if all(r['all_axes_served'] for r in local) else 'нет'} |")
        lines += ['']
    if times:
        lines += [f"ESP inference: median {times['inference_us']['median']:.1f} µs, p95 {times['inference_us']['p95']:.1f} µs.",
                  f"USB round-trip: median {times['round_trip_ms']['median']:.2f} ms, p95 {times['round_trip_ms']['p95']:.2f} ms.", '']
    lines += ['Trace SHA сравнивает машины (полоса, позиция, скорость) и сигналы после каждого 5-секундного шага. '
              'Это выборочный trace, не посекундная траектория. CSV решений содержит источники A0/B0, времена '
              'и расхождения с Mac-shadow. Нулевые различия означают сохранение поведения в проверенных сценариях. '
              'PASS не означает универсальную устойчивость к другим сетям или реальным задержкам.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(profiles), figsize=(6 * len(profiles), 8), squeeze=False)
    for column, profile in enumerate(profiles):
        for row, metric in enumerate(('cost_per_second', 'arrived')):
            values = [[r[metric] for r in records if r['profile'] == profile and r['mode'] == mode] for mode in MODES]
            axes[row, column].bar(['Mac / Mac', 'ESP A0 / Mac B0'], [mean(v) for v in values],
                                 yerr=[stdev(v) if len(v) > 1 else 0 for v in values], capsize=4,
                                 color=['#2563eb', '#16a34a'])
            for i, group in enumerate(values):
                axes[row, column].annotate(f'{mean(group):.3f}', (i, mean(group)), xytext=(0, 5), textcoords='offset points', ha='center')
            axes[row, column].set(title=profile, ylabel=metric, ylim=(0, None))
    fig.suptitle('Paired student comparison; error bars = traffic-seed sample SD')
    fig.tight_layout()
    fig.savefig(output / 'comparison.png', dpi=160)
    fig.savefig(output / 'comparison.svg')
    plt.close(fig)
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>ESP/Mac comparison</title>'
        '<style>body{font:16px system-ui;max-width:1100px;margin:2em auto}img{width:100%}pre{white-space:pre-wrap}</style>'
        '<h1>Student: Mac/Mac vs ESP/Mac</h1><p><a href="report.md">Report</a> · '
        '<a href="comparison.csv">CSV</a> · <a href="paired_deltas.csv">Paired deltas</a></p>'
        f'<p>Status: {summary["status"]}. Hardware tested: {hardware_tested}.</p><img src="comparison.png">')
    return summary


def initialize_run(cases, checkpoint, output, hardware_tested=True):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    checkpoint = Path(checkpoint).resolve()
    digest = sha256(checkpoint)
    contract = dict(checkpoint_sha256=digest, hardware_transport='physical_serial' if hardware_tested else 'mock',
                    source_sha256={p.name: sha256(p) for p in [Path(__file__), Path(__file__).with_name('serial_student.py'),
                                   REPOSITORY_ROOT / 'src/traffic_distillation/teacher/scratch_env.py',
                                   REPOSITORY_ROOT / 'src/traffic_distillation/student/model.py']},
                    cases=[dict(profile=c['profile'], **input_signature(c)) for c in cases])
    if (output / 'config.json').exists() and read(output / 'config.json') != contract:
        raise ValueError('Checkpoint, cases or source changed; use a new --run-dir')
    atomic_json(output / 'config.json', contract)
    model = load_student(checkpoint)
    if model.hidden != [32, 16]:
        raise ValueError('Expected the exported 29/32/16/2 student')
    return model, digest


def prepare_mac(cases, checkpoint, output, hardware_tested=True):
    output = Path(output).resolve()
    model, digest = initialize_run(cases, checkpoint, output, hardware_tested)
    for case in cases:
        folder = output / 'cases' / f"{case['profile']}-{case['seed']}" / 'mac_mac'
        marker = folder / 'complete.json'
        if marker.exists():
            record = read(marker)
            if record['checkpoint_sha256'] != digest or record['input_sha256'] != input_signature(case)['input_sha256']:
                raise ValueError('Prepared baseline changed')
            continue
        record = run_case(case, 'mac_mac', model, folder)
        record['checkpoint_sha256'] = digest
        atomic_json(marker, record)
    atomic_json(output / 'status.json', dict(phase='mac_baselines_prepared', cases=len(cases), hardware_tested=False))
    print(f'Prepared {len(cases)} Mac/Mac baselines. No serial port was opened.', flush=True)
    return output


def execute(cases, checkpoint, output, client, hardware_tested=True):
    output = Path(output).resolve()
    model, digest = initialize_run(cases, checkpoint, output, hardware_tested)
    records, request_counter = [], [0]
    try:
        device = client.handshake(digest)
        atomic_json(output / 'device.json', dict(hardware_tested=hardware_tested,
                    port=getattr(getattr(client, 'connection', None), 'port', None), **device))
        for case in cases:
            for mode in MODES:
                folder = output / 'cases' / f"{case['profile']}-{case['seed']}" / mode
                marker = folder / 'complete.json'
                if marker.exists():
                    record = read(marker)
                    if record['checkpoint_sha256'] != digest or record['input_sha256'] != input_signature(case)['input_sha256']:
                        raise ValueError('Completed case changed')
                else:
                    atomic_json(output / 'status.json', dict(phase='running', mode=mode, case=case))
                    record = run_case(case, mode, model, folder, client, request_counter, hardware_tested)
                    record['checkpoint_sha256'] = digest
                    atomic_json(marker, record)
                records.append(record)
        if sha256(checkpoint) != digest:
            raise ValueError('Student weights changed during the experiment')
        summary = build_report(output, records, cases, hardware_tested)
        atomic_json(output / 'status.json', dict(phase='complete', result=summary['status'], hardware_tested=hardware_tested))
        print(f"{summary['status']}: {len(cases)} paired scenarios, {summary['esp_requests']} ESP requests", flush=True)
        print('Report:', output / 'report.md', flush=True)
        return summary
    except BaseException as exc:
        atomic_json(output / 'status.json', dict(phase='interrupted' if isinstance(exc, KeyboardInterrupt) else 'ERROR', error=str(exc)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--splits', type=Path, default=DEFAULT_SPLITS)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--cases', type=int, default=0, help='0 = all 20 test cases; 2 = balanced + tidal smoke test')
    parser.add_argument('--boot-wait', type=float, default=2)
    parser.add_argument('--timeout', type=float, default=3)
    parser.add_argument('--open', action='store_true')
    parser.add_argument('--prepare-only', action='store_true', help='Run/cache only Mac/Mac baselines without opening serial')
    args = parser.parse_args()
    if args.cases < 0 or args.boot_wait < 0 or args.timeout <= 0:
        parser.error('Invalid cases/boot-wait/timeout')
    cases = selected_cases(args.splits, args.cases)
    if args.prepare_only:
        with run_lock(args.run_dir.resolve()):
            prepare_mac(cases, args.checkpoint, args.run_dir)
        return
    if not args.port:
        parser.error('--port is required for the physical mixed experiment')
    try:
        with run_lock(args.run_dir.resolve()), open_serial(args.port, args.boot_wait) as connection:
            result = execute(cases, args.checkpoint, args.run_dir, SerialStudent(connection, args.timeout))
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        parser.exit(1, f'Эксперимент остановлен: {exc}\n')
    if args.open:
        import webbrowser
        webbrowser.open((args.run_dir.resolve() / 'index.html').as_uri())
    if result['status'] != 'PASS':
        parser.exit(2, 'Обнаружены различия; смотри report.md и CSV решений.\n')
