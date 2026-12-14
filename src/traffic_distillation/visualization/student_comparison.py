"""Compare student, frozen teacher and baselines on their shared held-out cases."""

import argparse
import csv
import html
import json
from pathlib import Path
from statistics import mean, stdev

from traffic_distillation.config import REPOSITORY_ROOT


DEFAULT_RUN = REPOSITORY_ROOT / 'results/distillation/runs/student-mlp'
VARIANTS = ['teacher', 'student', 'initial_student', 'last_student',
            'constant_phase_0', 'random', 'always_switch', 'queue_greedy']
LABELS = {'teacher': 'Teacher PPO', 'student': 'Student best', 'initial_student': 'Student initial',
          'last_student': 'Student last', 'constant_phase_0': 'Constant phase 0',
          'random': 'Random', 'always_switch': 'Always SWITCH', 'queue_greedy': 'Queue greedy'}
COLORS = {'teacher': '#2563eb', 'student': '#16a34a', 'initial_student': '#94a3b8',
          'last_student': '#86b98e', 'constant_phase_0': '#64748b', 'random': '#a1a1aa',
          'always_switch': '#f59e0b', 'queue_greedy': '#8b5cf6'}
METRICS = {'cost_per_second': 'Congestion cost / second (lower is better)',
           'arrived': 'Completed trips (higher is better)',
           'mean_queue': 'Stopped vehicles on incoming lanes (lower is better)',
           'waiting_for_insertion': 'Waiting for insertion at end (lower is better)'}


def load_results(run_dir):
    source = run_dir / 'test_results.json'
    if not source.exists():
        raise ValueError(f'No completed distillation test results at {source}. Run scripts/train_student.py first.')
    rows = json.loads(source.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected a nonempty list of distillation test results')
    groups, reference = {}, {}
    for row in rows:
        key = row['profile'], row['seed']
        group = groups.setdefault(row['variant'], {})
        if key in group:
            raise ValueError(f'Duplicate test case: {row["variant"]}, {key}')
        signature = {name: row[name] for name in ('seconds', 'scheduled_due', 'input_sha256')}
        if key in reference and signature != reference[key]:
            raise ValueError(f'Controllers used different inputs or horizons: {key}')
        reference[key] = signature
        if row['arrived'] + row['remaining'] + row['waiting_for_insertion'] != row['scheduled_due']:
            raise ValueError(f'Vehicle accounting mismatch: {row["variant"]}, {key}')
        group[key] = row
        row['mean_queue'] = sum(light['mean_queue'] for light in row['lights'].values())
    if not {'teacher', 'student'} <= groups.keys():
        raise ValueError('Both teacher and student results are required')
    manifest = run_dir / 'splits.json'
    expected = ({(r['profile'], r['seed']) for r in json.loads(manifest.read_text())['test']}
                if manifest.exists() else set(groups['teacher']))
    if any(set(group) != expected for group in groups.values()):
        raise ValueError('Incomplete comparison: controllers must have the same test cases')
    variants = [v for v in VARIANTS if v in groups] + sorted(set(groups) - set(VARIANTS))
    profiles = [p for p in ('balanced', 'tidal_peak') if any(key[0] == p for key in expected)]
    profiles += sorted({key[0] for key in expected} - set(profiles))
    statistics = []
    for profile in profiles:
        for variant in variants:
            local = [r for (p, _), r in groups[variant].items() if p == profile]
            for metric in METRICS:
                values = [r[metric] for r in local]
                statistics.append(dict(profile=profile, variant=variant, metric=metric, n=len(values),
                                       mean=mean(values), sd=stdev(values) if len(values) > 1 else 0))
    return statistics, profiles, variants


def render(run_dir=DEFAULT_RUN, output_dir=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run_dir = Path(run_dir).resolve()
    output = Path(output_dir).resolve() if output_dir else run_dir / 'figures'
    stats, profiles, variants = load_results(run_dir)
    output.mkdir(parents=True, exist_ok=True)
    indexed = {(r['profile'], r['variant'], r['metric']): r for r in stats}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

    def bars(axis, profile, metric, selected):
        local = [indexed[profile, variant, metric] for variant in selected]
        axis.bar(range(len(local)), [r['mean'] for r in local], yerr=[r['sd'] for r in local],
                 capsize=3, color=[COLORS.get(v, '#64748b') for v in selected], alpha=0.95)
        maximum = max(r['mean'] + r['sd'] for r in local)
        for i, row in enumerate(local):
            axis.annotate(f"{row['mean']:.2f}", (i, row['mean'] + row['sd']),
                          xytext=(0, 4), textcoords='offset points', ha='center', fontsize=9)
        axis.set_xticks(range(len(selected)), [LABELS.get(v, v) for v in selected], rotation=30, ha='right')
        axis.set(title=f'{profile} · {local[0]["n"]} matched traffic seeds', ylabel=METRICS[metric])
        axis.set_ylim(0, maximum * 1.18 if maximum else 1)
        axis.grid(axis='y', alpha=0.2)
        axis.set_axisbelow(True)

    def save(fig, name):
        fig.text(0.5, 0.015, 'Bars: means. Whiskers: sample SD across traffic seeds, not confidence intervals.', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        fig.savefig(output / f'{name}.png', dpi=180)
        fig.savefig(output / f'{name}.svg')
        plt.close(fig)

    fig, axes = plt.subplots(1, len(profiles), figsize=(8 * len(profiles), 5.5), squeeze=False)
    for axis, profile in zip(axes.flat, profiles):
        bars(axis, profile, 'cost_per_second', variants)
    fig.suptitle('Teacher, student and baselines — same held-out scenarios')
    save(fig, 'comparison')
    fig, axes = plt.subplots(3, len(profiles), figsize=(8 * len(profiles), 14), squeeze=False)
    for i, metric in enumerate(('arrived', 'mean_queue', 'waiting_for_insertion')):
        for j, profile in enumerate(profiles):
            bars(axes[i, j], profile, metric, variants)
    save(fig, 'traffic_metrics')
    focus = [v for v in ('teacher', 'student', 'queue_greedy') if v in variants]
    fig, axes = plt.subplots(1, len(profiles), figsize=(6 * len(profiles), 5), squeeze=False)
    for axis, profile in zip(axes.flat, profiles):
        bars(axis, profile, 'cost_per_second', focus)
    fig.suptitle('Teacher / compact student / adaptive baseline')
    save(fig, 'teacher_student')
    with (output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['profile', 'variant', 'metric', 'n', 'mean', 'sd'])
        writer.writeheader()
        writer.writerows(stats)
    (output / 'summary.json').write_text(json.dumps(stats, indent=2) + '\n')
    parts = ['<!doctype html><meta charset="utf-8"><title>Teacher и student</title>',
             '<style>body{font:16px system-ui;max-width:1450px;margin:2em auto;padding:0 1em}img{width:100%}table{border-collapse:collapse}td,th{padding:.5em;border:1px solid #ddd;text-align:right}th:first-child,td:first-child{text-align:left}</style>',
             '<h1>Teacher, student и базовые контроллеры</h1>',
             '<p>Все варианты проверены на одних test-сценариях дистилляции. Полосы ошибок — выборочное стандартное отклонение '
             'между потоками машин; это не доверительный интервал и не разброс между обучениями student.</p>',
             '<p>Старые результаты UniTSA и большой серии teacher сюда не смешиваются: там другие test-сценарии.</p>',
             '<p><a href="comparison.svg">Основная диаграмма SVG</a> · <a href="summary.csv">Таблица CSV</a></p>',
             '<img src="comparison.png"><img src="teacher_student.png"><img src="traffic_metrics.png">']
    for profile in profiles:
        parts += [f'<h2>{html.escape(profile)}</h2>', '<table><tr><th>Вариант</th><th>Cost/с ↓</th><th>Завершили ↑</th><th>Стоят в среднем ↓</th><th>Ждут вставки в конце ↓</th></tr>']
        for variant in variants:
            cells = [f'{indexed[profile, variant, metric]["mean"]:.3f} ± {indexed[profile, variant, metric]["sd"]:.3f}' for metric in METRICS]
            parts.append('<tr><td>' + html.escape(LABELS.get(variant, variant)) + '</td>' + ''.join(f'<td>{cell}</td>' for cell in cells) + '</tr>')
        parts.append('</table>')
    compression = run_dir / 'compression.json'
    if compression.exists():
        data = json.loads(compression.read_text())
        parts.append(f'<p>Teacher actor: {data["teacher_actor_parameters"]:,} параметров; student: {data["student_parameters"]:,}; сжатие {data["parameter_reduction"]:.1f}×. Размеры не являются временем inference на ESP.</p>')
    (output / 'comparison.html').write_text('\n'.join(parts))
    return output / 'comparison.html'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--open', action='store_true', help='Open the HTML comparison in a browser')
    args = parser.parse_args()
    try:
        page = render(args.run_dir, args.output_dir)
    except ValueError as exc:
        parser.error(str(exc))
    print('Comparison:', page)
    print('Main chart:', page.parent / 'comparison.png')
    if args.open:
        import webbrowser
        webbrowser.open(page.as_uri())
