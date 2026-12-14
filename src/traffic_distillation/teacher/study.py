"""Resumable multi-seed scratch training, with frozen validation selection before test."""

from contextlib import contextmanager, redirect_stdout, redirect_stderr
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import html
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import signal
from statistics import mean, stdev
import sys
from tempfile import mkdtemp
import time
import tomllib
import traceback

import numpy as np

from traffic_distillation.config import REPOSITORY_ROOT, load_experiment
from traffic_distillation.teacher.scratch import evaluate, fingerprint, prepare_cases, selection_score
from traffic_distillation.teacher.scratch_env import ScratchWorld, SharedWorldVecEnv


DEFAULT_CONFIG = REPOSITORY_ROOT / 'experiments/teacher_scratch/large.toml'
DEFAULT_RUN = REPOSITORY_ROOT / 'results/teacher_scratch/runs/large-study'
LOSS_KEYS = ['train/loss', 'train/policy_gradient_loss', 'train/value_loss', 'train/entropy_loss',
             'train/approx_kl', 'train/clip_fraction', 'train/explained_variance', 'train/learning_rate']
BASELINES = ['constant_phase_0', 'random', 'always_switch', 'queue_greedy']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def atomic_copy(source, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def write_csv(path, rows, fields):
    path = Path(path)
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def csv_rows(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def config_from(path):
    config = tomllib.loads(Path(path).read_text())
    rollout = 2 * config['ppo']['n_steps']
    for key in ('total_timesteps', 'checkpoint_interval', 'save_interval'):
        if config[key] <= 0 or config[key] % rollout:
            raise ValueError(f'{key} must be a positive multiple of {rollout}')
    if not config['training_seeds'] or len(set(config['training_seeds'])) != len(config['training_seeds']):
        raise ValueError('Training seeds must be nonempty and unique')
    sets = [set(config[f'{key}_seeds']) for key in ('train', 'validation', 'test')]
    if not all(sets) or any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError('Scenario seed splits must be nonempty and disjoint')
    return config


def code_contract():
    return {path.name: sha(path) for path in [Path(__file__), Path(__file__).with_name('scratch_env.py'),
                                             Path(__file__).with_name('scratch.py')]}


def training_env(manifest, seed, workspace):
    cases = list(manifest['train'])
    np.random.default_rng(seed).shuffle(cases)
    return SharedWorldVecEnv(ScratchWorld([row['experiment'] for row in cases], workspace))


def save_recovery(model, env, folder, episodes):
    """Publish the pointer only after ZIP, optimizer, RNG and metadata are complete."""
    import torch
    snapshots = folder / 'recovery'
    snapshots.mkdir(exist_ok=True)
    temporary = Path(mkdtemp(prefix='.saving-', dir=snapshots))
    model.save(temporary / 'model.zip')
    state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                 next_episode=env.world.episode, episodes=episodes)
    with (temporary / 'rng.pkl').open('wb') as stream:
        pickle.dump(state, stream)
    metadata = dict(steps=model.num_timesteps, sha256=sha(temporary / 'model.zip'),
                    actor_sha256=fingerprint(model, actor_only=True), episodes=episodes)
    atomic_json(temporary / 'metadata.json', metadata)
    destination = snapshots / f'step-{model.num_timesteps:010d}-{temporary.name.removeprefix(".saving-")}'
    temporary.rename(destination)
    atomic_json(folder / 'resume.json', dict(checkpoint=str(destination), **metadata))
    # Keep two committed recovery points. All validation checkpoints are retained separately.
    committed = sorted(snapshots.glob('step-*'), key=lambda path: path.stat().st_mtime_ns)
    for obsolete in committed[:-2]:
        shutil.rmtree(obsolete)
    return destination


def restore(folder, env):
    import torch
    from stable_baselines3 import PPO
    pointer = read(folder / 'resume.json')
    checkpoint = Path(pointer['checkpoint'])
    if sha(checkpoint / 'model.zip') != pointer['sha256']:
        raise ValueError('Recovery checkpoint checksum mismatch')
    model = PPO.load(checkpoint / 'model.zip', env=env, device='cpu', force_reset=True)
    with (checkpoint / 'rng.pkl').open('rb') as stream:
        state = pickle.load(stream)
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    env.world.episode = state['next_episode']
    model._last_obs = None
    model._last_episode_starts = np.ones(2, dtype=bool)
    return model, pointer, state


def initialize(config, output, models):
    import torch
    from stable_baselines3 import PPO
    output.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    if (output / 'study.json').exists():
        saved = read(output / 'study.json')
        if saved['config'] != config or saved['models'] != str(models):
            raise ValueError('Configuration/model directory changed; use a new --run-dir')
        if saved['code_sha256'] != code_contract():
            raise ValueError('Training source changed after preparation; use a new --run-dir to preserve the protocol')
    else:
        atomic_json(output / 'study.json', dict(config=config, models=str(models), code_sha256=code_contract(),
                    python=sys.version, packages={name: version(name) for name in ['torch', 'stable_baselines3', 'eclipse-sumo']},
                    observation='scratch_lane_v1', created_utc=datetime.now(timezone.utc).isoformat()))
        atomic_json(output / 'config.json', config)
    if not (output / 'splits.json').exists():
        prepare_cases(output, config)
    manifest = read(output / 'splits.json')
    hashes = {}
    for split in ('train', 'validation', 'test'):
        for case in manifest[split]:
            settings = load_experiment(case['experiment'])
            for path in [Path(case['experiment']), settings['network'], settings['routes'], settings['sumocfg'], *settings['additional']]:
                hashes[str(path)] = sha(path)
    hash_file = output / 'input_sha256.json'
    if hash_file.exists() and read(hash_file) != hashes:
        raise ValueError('Prepared input files changed')
    atomic_json(hash_file, hashes)
    torch.set_num_threads(config.get('torch_threads', 2))
    for seed in config['training_seeds']:
        folder = models / f'seed-{seed}'
        folder.mkdir(exist_ok=True)
        logs = output / 'seeds' / f'seed-{seed}'
        logs.mkdir(parents=True, exist_ok=True)
        if (folder / 'resume.json').exists():
            continue
        env = training_env(manifest, seed, logs / 'training_work')
        try:
            model = PPO('MlpPolicy', env, seed=seed, device='cpu', verbose=0,
                        policy_kwargs=dict(net_arch=dict(pi=config['architecture']['actor'], vf=config['architecture']['critic'])),
                        **config['ppo'])
            model.save(folder / 'initial.zip')
            atomic_json(folder / 'initial.json', dict(from_scratch=True, training_seed=seed, trained_steps=0,
                        feature_version='scratch_lane_v1', actor_sha256=fingerprint(model, actor_only=True)))
            save_recovery(model, env, folder, episodes=0)
        finally:
            env.close()
    return manifest


def load_lines(path):
    if not path.exists():
        return []
    rows = []
    lines = path.read_text().splitlines()
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # A killed writer can leave one incomplete final line.
            if index != len(lines) - 1:
                raise
    return rows


def status(output, **values):
    atomic_json(output / 'status.json', dict(updated_utc=datetime.now(timezone.utc).isoformat(), **values))


def histories(logs):
    return sorted([read(path) for path in (logs / 'validation').glob('step-*.json')], key=lambda row: row['steps'])


def publish_best(folder, history):
    best = min(history, key=lambda row: (row['score'], row['steps']))
    source = folder / f"step-{best['steps']:010d}.zip"
    if sha(source) != best['checkpoint_sha256']:
        raise ValueError('Validation candidate changed')
    atomic_copy(source, folder / 'best.zip')
    atomic_json(folder / 'best.json', dict(feature_version='scratch_lane_v1', from_scratch=True,
                trained_steps=best['steps'], validation_score=best['score'], checkpoint_sha256=best['checkpoint_sha256']))
    return best


def plot_seed(logs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics_file = logs / 'metrics.csv'
    metrics = csv_rows(metrics_file)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    keys = ['train/policy_gradient_loss', 'train/value_loss', 'train/entropy_loss', 'train/loss']
    for axis, key in zip(axes.flat, keys):
        rows = [r for r in metrics if r.get(key) not in ('', None)]
        axis.plot([int(r['step']) for r in rows], [float(r[key]) for r in rows], linewidth=0.8)
        axis.set(title=key, xlabel='Agent transitions')
        axis.grid(alpha=0.2)
    fig.tight_layout()
    temporary = logs / 'loss_curves.tmp.png'
    fig.savefig(temporary, dpi=140)
    plt.close(fig)
    temporary.replace(logs / 'loss_curves.png')
    history = histories(logs)
    episodes = load_lines(logs / 'episodes.jsonl')
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].plot([r['steps'] for r in history], [r['score'] for r in history], 'o-')
    axes[0, 0].set(title='Validation cost / second (lower is better)')
    for axis, key, label in [(axes[0, 1], 'cost_per_second', 'Training episode cost / second'),
                             (axes[1, 0], 'episode_returns', 'Training mean agent return')]:
        values = [mean(r[key].values()) if isinstance(r[key], dict) else r[key] for r in episodes]
        if values:
            window = min(20, len(values))
            smooth = np.convolve(values, np.ones(window) / window, mode='valid')
            axis.plot([r['step'] for r in episodes][window - 1:], smooth)
        axis.set(title=label + ' (20-episode moving mean)')
    rows = [r for r in metrics if r.get('train/explained_variance') not in ('', None)]
    axes[1, 1].plot([int(r['step']) for r in rows], [float(r['train/explained_variance']) for r in rows])
    axes[1, 1].set(title='Critic explained variance')
    for axis in axes.flat:
        axis.set_xlabel('Agent transitions')
        axis.grid(alpha=0.2)
    fig.tight_layout()
    temporary = logs / 'learning_curves.tmp.png'
    fig.savefig(temporary, dpi=140)
    plt.close(fig)
    temporary.replace(logs / 'learning_curves.png')


def dashboard(output, config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(8, 4))
    for seed in config['training_seeds']:
        history = histories(output / 'seeds' / f'seed-{seed}')
        axis.plot([r['steps'] for r in history], [r['score'] for r in history], label=f'seed {seed}')
    axis.set(xlabel='Agent transitions', ylabel='Validation cost / second', title='Independent initializations')
    axis.legend()
    axis.grid(alpha=0.2)
    fig.tight_layout()
    temporary = output / 'validation_curves.tmp.png'
    fig.savefig(temporary, dpi=150)
    plt.close(fig)
    temporary.replace(output / 'validation_curves.png')
    current = read(output / 'status.json') if (output / 'status.json').exists() else dict(phase='prepared')
    parts = ['<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="30">',
             '<title>Scratch PPO study</title><style>body{font:16px system-ui;max-width:1100px;margin:2em auto}img{max-width:100%}pre{white-space:pre-wrap}</style>',
             '<h1>PPO + MLP: training study</h1>', '<p>Auto-refresh: 30 seconds. Updated plots are written after validation.</p>',
             '<pre>' + html.escape(json.dumps(current, indent=2, ensure_ascii=False)) + '</pre>',
             '<p><a href="report.md">Final report</a> · <a href="console.log">Console log</a> · <a href="test_per_seed.csv">Test CSV</a></p>',
             '<img src="validation_curves.png">']
    for seed in config['training_seeds']:
        parts += [f'<h2>Training seed {seed}</h2>',
                  f'<img src="seeds/seed-{seed}/learning_curves.png">',
                  f'<img src="seeds/seed-{seed}/loss_curves.png">']
    temporary = output / 'index.html.tmp'
    temporary.write_text('\n'.join(parts))
    temporary.replace(output / 'index.html')


class StopRequest:
    requested = False

    def handle(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        print('\nStop requested: finish the current checkpoint block, save, then exit. A second Ctrl+C exits immediately.', flush=True)


def train_seed(config, manifest, output, models, seed, stop):
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    logs = output / 'seeds' / f'seed-{seed}'
    folder = models / f'seed-{seed}'
    if (logs / 'complete.json').exists():
        complete = read(logs / 'complete.json')
        if sha(folder / 'best.zip') != complete['best_sha256'] or sha(folder / 'last.zip') != complete['last_sha256']:
            raise ValueError('Completed weights changed')
        return True
    env = training_env(manifest, seed, logs / 'training_work')
    model, pointer, state = restore(folder, env)
    episodes = state['episodes']
    # Remove uncommitted telemetry after a hard interruption. Raw SB3 segments remain.
    metrics_path = logs / 'metrics.csv'
    rows = csv_rows(metrics_path)
    rows = [r for r in rows if int(r['step']) <= pointer['steps']]
    write_csv(metrics_path, rows, ['step', *LOSS_KEYS])
    episode_rows = [r for r in load_lines(logs / 'episodes.jsonl') if r['step'] <= pointer['steps']]
    (logs / 'episodes.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in episode_rows))
    segment_root = logs / 'sb3'
    segment_root.mkdir(exist_ok=True)
    segment = Path(mkdtemp(prefix='segment-', dir=segment_root))
    model.set_logger(configure(str(segment), ['csv']))
    last_metric = int(rows[-1]['step']) if rows else -1

    class Recorder(BaseCallback):
        def capture(self):
            nonlocal last_metric
            data = self.model.logger.name_to_value
            if self.num_timesteps <= last_metric or 'train/value_loss' not in data:
                return
            row = dict(step=self.num_timesteps, **{key: float(data[key]) if key in data else '' for key in LOSS_KEYS})
            with metrics_path.open('a', newline='') as stream:
                csv.DictWriter(stream, fieldnames=['step', *LOSS_KEYS]).writerow(row)
            last_metric = self.num_timesteps

        def _on_rollout_start(self):
            self.capture()

        def _on_training_end(self):
            self.capture()

        def _on_step(self):
            nonlocal episodes
            if env.world.completed:
                with (logs / 'episodes.jsonl').open('a') as stream:
                    for record in env.world.completed:
                        episodes += 1
                        stream.write(json.dumps(dict(step=self.num_timesteps, episode=episodes, **record)) + '\n')
                env.world.completed.clear()
            return True

    boundaries = sorted({0, config['total_timesteps'],
                         *range(config['save_interval'], config['total_timesteps'] + 1, config['save_interval']),
                         *range(config['checkpoint_interval'], config['total_timesteps'] + 1, config['checkpoint_interval'])})
    try:
        for target in [n for n in boundaries if n >= pointer['steps']]:
            if stop.requested:
                return False
            if target > model.num_timesteps:
                start = time.monotonic()
                status(output, phase='training', training_seed=seed, steps=model.num_timesteps, target=config['total_timesteps'])
                model.learn(total_timesteps=target - model.num_timesteps, reset_num_timesteps=False, callback=Recorder())
                checkpoint = save_recovery(model, env, folder, episodes)
                print(f'Seed {seed}: {target}/{config["total_timesteps"]}; {target - pointer["steps"]} new transitions; block {time.monotonic() - start:.1f}s', flush=True)
                pointer = read(folder / 'resume.json')
                status(output, phase='training', training_seed=seed, steps=target, target=config['total_timesteps'])
                if stop.requested:
                    return False
            else:
                checkpoint = Path(pointer['checkpoint'])
            if target % config['checkpoint_interval'] == 0 or target == config['total_timesteps']:
                candidate = folder / f'step-{target:010d}.zip'
                cached = logs / 'validation' / f'step-{target:010d}.json'
                if not candidate.exists():
                    atomic_copy(checkpoint / 'model.zip', candidate)
                if not cached.exists():
                    env.close()
                    status(output, phase='validation', training_seed=seed, steps=target)
                    records = evaluate(manifest['validation'], logs / 'validation_work', model=model)
                    atomic_json(cached, dict(steps=target, score=selection_score(records),
                                checkpoint_sha256=sha(candidate), cases=records))
                    model._last_obs = None
                    model._last_episode_starts = np.ones(2, dtype=bool)
                history = [r for r in histories(logs) if r['steps'] <= target]
                best = publish_best(folder, history)
                write_csv(logs / 'validation_curve.csv', history, ['steps', 'score', 'checkpoint_sha256'])
                plot_seed(logs)
                dashboard(output, config)
                print(f"Seed {seed}: validation={history[-1]['score']:.3f}; best step={best['steps']}", flush=True)
        atomic_copy(Path(read(folder / 'resume.json')['checkpoint']) / 'model.zip', folder / 'last.zip')
        initial = read(folder / 'initial.json')['actor_sha256']
        if fingerprint(model, actor_only=True) == initial:
            raise RuntimeError('Actor did not change')
        best = publish_best(folder, histories(logs))
        complete = dict(training_seed=seed, steps=model.num_timesteps, episodes=episodes,
                        actor_changed=True, actor_sha256=fingerprint(model, actor_only=True),
                        best_steps=best['steps'], validation_score=best['score'],
                        best_sha256=sha(folder / 'best.zip'), last_sha256=sha(folder / 'last.zip'))
        atomic_json(folder / 'last.json', dict(feature_version='scratch_lane_v1', from_scratch=True,
                                             trained_steps=model.num_timesteps, training_seed=seed))
        atomic_json(logs / 'complete.json', complete)
        return not stop.requested
    finally:
        env.close()
        model.logger.close()


def freeze_selection(output, models, config):
    completed = [read(output / 'seeds' / f'seed-{seed}' / 'complete.json') for seed in config['training_seeds']]
    winner = min(completed, key=lambda r: (r['validation_score'], r['training_seed']))
    selected = dict(training_seed=winner['training_seed'], steps=winner['best_steps'],
                    validation_score=winner['validation_score'], sha256=winner['best_sha256'],
                    checkpoint=str(models / 'selected_teacher.zip'), test_used_for_selection=False,
                    per_seed=completed)
    path = output / 'selection_frozen.json'
    if path.exists() and read(path) != selected:
        raise ValueError('Selection changed after test barrier')
    atomic_copy(models / f"seed-{winner['training_seed']}" / 'best.zip', models / 'selected_teacher.zip')
    atomic_json(models / 'selected_teacher.json', dict(feature_version='scratch_lane_v1', from_scratch=True, **selected))
    atomic_json(path, selected)
    return selected


def test_study(output, models, manifest, config, stop):
    from stable_baselines3 import PPO
    selected = read(output / 'selection_frozen.json')
    variants = [(variant, None, None) for variant in BASELINES]
    for seed in config['training_seeds']:
        variants += [(label, seed, models / f'seed-{seed}' / f'{name}.zip')
                     for label, name in [('initial', 'initial'), ('selected', 'best'), ('last_trained', 'last')]]
    for variant, seed, checkpoint in variants:
        policy = None
        checksum = sha(checkpoint) if checkpoint else None
        for case in manifest['test']:
            if stop.requested:
                return False
            name = f'{variant}-seed-{seed}-{case["profile"]}-{case["seed"]}'
            destination = output / 'test_cases' / f'{name}.json'
            if destination.exists():
                if read(destination)['checkpoint_sha256'] != checksum:
                    raise ValueError('Cached test weights changed')
                continue
            if checkpoint and policy is None:
                policy = PPO.load(checkpoint, device='cpu')
            status(output, phase='test', variant=variant, training_seed=seed, scenario_seed=case['seed'], profile=case['profile'])
            records = evaluate([case], output / 'test_work' / f"{case['profile']}-{case['seed']}", model=policy, variant=variant)
            atomic_json(destination, dict(training_seed=seed, checkpoint_sha256=checksum, **records[0]))
            print(f'TEST {name}: cost={records[0]["cost_per_second"]:.3f}', flush=True)
    if sha(models / 'selected_teacher.zip') != selected['sha256']:
        raise ValueError('Selected teacher changed during test')
    return True


def final_report(output, config):
    records = [read(path) for path in sorted((output / 'test_cases').glob('*.json'))]
    for profile in ('balanced', 'tidal_peak'):
        for seed in config['test_seeds']:
            rows = [r for r in records if r['profile'] == profile and r['seed'] == seed]
            if len(rows) != 4 + 3 * len(config['training_seeds']):
                raise ValueError('Incomplete test comparison')
            if any(r['input_sha256'] != rows[0]['input_sha256'] for r in rows):
                raise ValueError('Unpaired test inputs')
    fields = ['variant', 'training_seed', 'profile', 'seed', 'arrived', 'remaining',
              'waiting_for_insertion', 'cost_per_second', 'all_axes_served', 'collisions', 'teleports']
    write_csv(output / 'test_per_seed.csv', records, fields)
    atomic_json(output / 'test_results.json', records)
    selected = read(output / 'selection_frozen.json')
    lines = ['# Большой эксперимент PPO + MLP с нуля', '',
             f"Training seed: {config['training_seeds']}; по {config['total_timesteps']} переходов на seed.",
             f"Всего test-прогонов: {len(records)}; test не использовался при выборе весов.",
             f"Выбранный teacher: seed {selected['training_seed']}, step {selected['steps']}, validation cost {selected['validation_score']:.3f}.", '',
             'Для нейросетей сначала усредняем по test-маршрутам внутри каждого training seed, '
             'затем считаем среднее и выборочное SD между training seed. Для baseline показываем '
             'среднее по маршрутам; SD между training seed неприменимо. Одна геометрия, два профиля '
             'по 600 секунд; вывод о переносе на другие сети не проверялся.', '']
    aggregate = []
    for profile in ('balanced', 'tidal_peak'):
        lines += [f'## {profile}', '', '| Вариант | Cost/с ↓ | SD между training seed | Прибыли ↑ | Оба направления обслужены во всех случаях |',
                  '|---|---:|---:|---:|---|']
        for variant in ['initial', 'selected', 'last_trained', *BASELINES]:
            rows = [r for r in records if r['profile'] == profile and r['variant'] == variant]
            costs = [mean(r['cost_per_second'] for r in rows if r['training_seed'] == seed)
                     for seed in config['training_seeds']] if variant not in BASELINES else [mean(r['cost_per_second'] for r in rows)]
            dispersion = stdev(costs) if len(costs) > 1 else None
            arrived = mean(r['arrived'] for r in rows)
            served = all(r['all_axes_served'] for r in rows)
            sd_text = f'{dispersion:.3f}' if dispersion is not None else '—'
            lines.append(f"| {variant} | {mean(costs):.3f} | {sd_text} | {arrived:.1f} | {'да' if served else 'нет'} |")
            aggregate.append(dict(profile=profile, variant=variant, cost=mean(costs), training_seed_sd=dispersion,
                                  arrived=arrived, all_axes_served=served))
        lines += ['']
    lines += ['## Интерпретация', '',
              'Изменение весов проверено для каждого обучения. Обслуживание направлений частично '
              'обеспечивается max_green, поэтому само по себе не доказывает полезное обучение. '
              'Сравнивайте selected с initial, random, constant_phase_0 и queue_greedy. '
              'SD между пятью запусками не является доверительным интервалом. Все методы имеют одинаковые '
              'границы зелёного и жёлтого. Старый UniTSA runner использует другую постановку.', '',
              'Loss и обучение: seeds/seed-*/metrics.csv, episodes.jsonl, loss_curves.png, learning_curves.png. '
              'Validation: validation_curves.png и seeds/seed-*/validation/. '
              'Детальные метрики и EW/NS crossings: test_results.json. Все веса выбраны до test.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    atomic_json(output / 'aggregate.json', aggregate)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, profile in zip(axes, ('balanced', 'tidal_peak')):
        local = [r for r in aggregate if r['profile'] == profile]
        axis.bar(range(len(local)), [r['cost'] for r in local])
        axis.set_xticks(range(len(local)), [r['variant'] for r in local], rotation=35, ha='right', fontsize=8)
        axis.set(title=profile, ylabel='Held-out cost / second (lower is better)')
    fig.tight_layout()
    fig.savefig(output / 'test_comparison.png', dpi=160)
    plt.close(fig)


class Tee:
    def __init__(self, terminal, logfile):
        self.terminal, self.logfile = terminal, logfile

    def write(self, text):
        self.terminal.write(text)
        self.logfile.write(text)
        self.logfile.flush()

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()


@contextmanager
def run_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another process is using this --run-dir') from exc
        yield


def run(config_path=DEFAULT_CONFIG, run_dir=DEFAULT_RUN, models_dir=None, prepare_only=False, stop=None):
    import torch
    output = Path(run_dir).resolve()
    config = config_from(config_path)
    existing = read(output / 'study.json') if (output / 'study.json').exists() else None
    models = Path(models_dir).resolve() if models_dir else (Path(existing['models']) if existing else REPOSITORY_ROOT / 'checkpoints/teacher_scratch' / output.name)
    stop = stop or StopRequest()
    with run_lock(output), (output / 'console.log').open('a', buffering=1) as console:
        with redirect_stdout(Tee(sys.stdout, console)), redirect_stderr(Tee(sys.stderr, console)):
            manifest = initialize(config, output, models)
            torch.set_num_threads(config.get('torch_threads', 2))
            if prepare_only:
                if not (output / 'status.json').exists():
                    status(output, phase='prepared', training_started=False, training_seeds=config['training_seeds'],
                           target_per_seed=config['total_timesteps'])
                for seed in config['training_seeds']:
                    plot_seed(output / 'seeds' / f'seed-{seed}')
                dashboard(output, config)
                print('Prepared only; no training or test evaluation performed.', flush=True)
                print('Run directory:', output, flush=True)
                return output
            try:
                if (output / 'selection_frozen.json').exists():
                    if not all((output / 'seeds' / f'seed-{seed}' / 'complete.json').exists() for seed in config['training_seeds']):
                        raise ValueError('Test barrier exists but training completion records are missing')
                for seed in config['training_seeds']:
                    if not train_seed(config, manifest, output, models, seed, stop):
                        status(output, phase='paused', training_seed=seed, resume='Run the same command again')
                        dashboard(output, config)
                        return output
                freeze_selection(output, models, config)
                if not test_study(output, models, manifest, config, stop):
                    status(output, phase='paused_during_test', resume='Run the same command again')
                    dashboard(output, config)
                    return output
                final_report(output, config)
                status(output, phase='complete', selected_checkpoint=str(models / 'selected_teacher.zip'))
                dashboard(output, config)
                print('Complete. Report:', output / 'report.md', flush=True)
            except BaseException as exc:
                status(output, phase='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc),
                       resume='Run the same command again; use the last committed checkpoint')
                traceback.print_exc()
                raise
    return output


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--models-dir', type=Path)
    parser.add_argument('--prepare-only', action='store_true', help='Generate datasets and initial checkpoints; do not train')
    args = parser.parse_args()
    stop = StopRequest()
    signal.signal(signal.SIGINT, stop.handle)
    signal.signal(signal.SIGTERM, stop.handle)
    run(args.config, args.run_dir, args.models_dir, args.prepare_only, stop)
